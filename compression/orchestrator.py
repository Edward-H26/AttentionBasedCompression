"""End-to-end pipeline orchestrator: scoring -> compression -> generation -> eval."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional

import torch

from compression.attention_scorer import AttentionScorer, detect_qwen, load_model_and_tokenizer
from compression.baselines import first_n_baseline
from compression.budget_allocator import allocate_and_select
from compression.config import CompressionConfig
from compression.data_types import (
    CompressedContext,
    CompressionResult,
    Context,
    PromptSegment,
    RAGExample,
    SelectionResult,
    TokenizedPrompt,
    TokenRecord,
    WordUnit,
)
from compression.evaluation import best_em_f1
from compression.failure_policy import FailureRateExceeded, FailureTracker
from compression.generation import run_generation, strip_think_tags
from compression.latency import timed_run
from compression.logging_utils import (
    JsonlWriter,
    open_writers,
    write_deletion_audit_csv,
    write_failure_record,
    write_native_result_row,
    write_sidecar_record,
)
from compression.prompt_segments import build_generation_prompt, build_scoring_segments
from compression.reconstruction import measure_full_prompt_tokens, reconstruct_context
from compression.token_mapping import tokenize_segments, validate_causal_order
from compression.visualization import (
    save_attention_heatmap,
    save_chunk_allocation_chart,
    save_text,
    save_word_overlay_html,
    save_zoom_heatmap,
)
from compression.word_units import group_word_units


def _set_determinism(config: CompressionConfig) -> None:
    if config.determinism.cublas_workspace_config:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = config.determinism.cublas_workspace_config
    if config.determinism.cudnn_deterministic and torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if config.determinism.use_deterministic_algorithms:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def _qwen_chat_template_kwargs(model_id: str, config: CompressionConfig) -> dict[str, Any]:
    if detect_qwen(model_id) and config.scoring.qwen_disable_thinking:
        return {"enable_thinking": False}
    return {}


def _process_example_for_budget(
    example: RAGExample,
    contexts: list[Context],
    tokenized: TokenizedPrompt,
    word_units: list[WordUnit],
    chunk_ranks: dict[str, int],
    budget: int,
    method: str,
    tokenizer,
    model: torch.nn.Module,
    config: CompressionConfig,
    model_id: str,
    dataset: str,
    scoring_latency_s: float,
    usable_layer_fraction: float,
) -> tuple[CompressionResult, SelectionResult, CompressedContext]:
    compress_start = time.perf_counter()
    if method == "attention_token_compression":
        selection = allocate_and_select(
            token_records=tokenized.token_records,
            word_units=word_units,
            chunk_ranks=chunk_ranks,
            budget=budget,
            config=config.compression,
        )
        compressed = reconstruct_context(
            tokenizer=tokenizer,
            contexts=contexts,
            token_records=tokenized.token_records,
            selection=selection,
        )
    elif method.startswith("first_n_top_"):
        compressed, selection = first_n_baseline(
            tokenizer=tokenizer,
            contexts=contexts,
            token_records=tokenized.token_records,
            word_units=word_units,
            budget=budget,
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    compression_latency_s = time.perf_counter() - compress_start

    chat_kwargs = _qwen_chat_template_kwargs(model_id, config)

    def gen_fn() -> tuple[str, str, int]:
        return run_generation(
            model=model,
            tokenizer=tokenizer,
            question=example.question,
            compressed_context=compressed.text,
            config=config.generation,
            use_chat_template=config.scoring.use_chat_template,
            chat_template_kwargs=chat_kwargs,
        )

    (prediction, raw_prompt, full_prompt_tokens), gen_latency_s, _ = timed_run(
        fn=gen_fn,
        warmup_runs=0,
        timed_runs=max(1, config.latency.timed_runs),
        cuda_synchronize=config.latency.cuda_synchronize,
        reduction=config.latency.reduction,
    )
    compressed.full_prompt_token_count = full_prompt_tokens

    em, f1 = best_em_f1(prediction, example.answers)

    total_latency_s = scoring_latency_s + compression_latency_s + gen_latency_s

    result = CompressionResult(
        example_id=example.example_id,
        model_id=model_id,
        dataset=dataset,
        method=method,
        budget=budget,
        question=example.question,
        answers=example.answers,
        compressed_context=compressed,
        compressed_prompt=raw_prompt,
        prediction=prediction,
        em=em,
        f1=f1,
        token_records=tokenized.token_records,
        chunk_allocations=dict(selection.chunk_allocations),
        chunk_quota_slack=dict(selection.chunk_quota_slack),
        dropped_chunks=list(selection.dropped_chunks),
        scoring_latency_s=scoring_latency_s,
        compression_latency_s=compression_latency_s,
        generation_latency_s=gen_latency_s,
        total_latency_s=total_latency_s,
        usable_layer_fraction=usable_layer_fraction,
        diagnostics={"selection_method": selection.method},
    )
    return result, selection, compressed


def process_example(
    example: RAGExample,
    model: torch.nn.Module,
    tokenizer,
    scorer: AttentionScorer,
    model_id: str,
    dataset: str,
    config: CompressionConfig,
    writers: dict[str, Any],
    failure_tracker: FailureTracker,
    visualize: bool,
) -> Optional[list[CompressionResult]]:
    failure_tracker.record_attempt(model_id, dataset)
    contexts = example.contexts[:config.raw_top_k]
    if not contexts:
        info = {"example_id": example.example_id, "reason": "no_contexts", "model_id": model_id, "dataset": dataset}
        write_failure_record(writers["failures"], info)
        try:
            failure_tracker.record_failure(model_id, dataset, info)
        except FailureRateExceeded:
            raise
        return None

    chat_kwargs = _qwen_chat_template_kwargs(model_id, config)

    try:
        segments = build_scoring_segments(example, contexts)
        tokenized = tokenize_segments(
            tokenizer=tokenizer,
            segments=segments,
            sink_cfg=config.scoring.sink_exclusion,
            use_chat_template=config.scoring.use_chat_template,
            chat_template_kwargs=chat_kwargs,
        )
        validate_causal_order(tokenized)

        score_start = time.perf_counter()
        score_result = scorer.score(tokenized)
        scoring_latency_s = time.perf_counter() - score_start
        usable_fraction = score_result.diagnostics.get("usable_layer_fraction", 1.0)

        scores_by_doc_position: dict[int, float] = {}
        for pos, score in zip(tokenized.document_positions, score_result.doc_scores.tolist()):
            scores_by_doc_position[pos] = float(score)
        for pos, rec_idx in zip(tokenized.document_positions, range(len(tokenized.document_positions))):
            tokenized.token_records[pos].attention_score = float(score_result.doc_scores[rec_idx].item())

        word_units = group_word_units(
            token_records=tokenized.token_records,
            scores_by_doc_position=scores_by_doc_position,
            aggregation=config.compression.word_unit_score_aggregation,
        )
        chunk_ranks = {c.context_id: c.rank or 0 for c in contexts}
    except FailureRateExceeded:
        raise
    except Exception as exc:
        info = {
            "example_id": example.example_id,
            "stage": "scoring",
            "error": str(exc),
            "type": type(exc).__name__,
            "model_id": model_id,
            "dataset": dataset,
        }
        write_failure_record(writers["failures"], info)
        try:
            failure_tracker.record_failure(model_id, dataset, info)
        except FailureRateExceeded:
            raise
        return None

    budgets = sorted(config.budgets, reverse=(config.evaluate_budgets_order == "largest_first"))
    raw_label = config.label_raw_baseline()
    fn_label = config.label_first_n_baseline()

    methods: list[str] = ["attention_token_compression"]
    if config.baselines.first_n:
        methods.append(fn_label)

    results: list[CompressionResult] = []
    allocations_by_budget_attn: dict[int, dict[str, int]] = {}

    for budget in budgets:
        for method in methods:
            try:
                result, selection, compressed = _process_example_for_budget(
                    example=example,
                    contexts=contexts,
                    tokenized=tokenized,
                    word_units=word_units,
                    chunk_ranks=chunk_ranks,
                    budget=budget,
                    method=method,
                    tokenizer=tokenizer,
                    model=model,
                    config=config,
                    model_id=model_id,
                    dataset=dataset,
                    scoring_latency_s=scoring_latency_s,
                    usable_layer_fraction=usable_fraction,
                )
                results.append(result)
                if method == "attention_token_compression":
                    allocations_by_budget_attn[budget] = dict(selection.chunk_allocations)

                if config.logging.save_native_schema:
                    write_native_result_row(writers["native"], result, config_label=method)
                if config.logging.save_sidecar_jsonl:
                    write_sidecar_record(writers["sidecar"], result, selection, word_units)
                if config.logging.save_deletion_audit_csv:
                    write_deletion_audit_csv(writers["audit_csv_path"], result, selection, word_units)
                if visualize and config.visualization.enable:
                    viz_dir = writers["viz_root"] / example.example_id / f"{method}_B{budget}"
                    viz_dir.mkdir(parents=True, exist_ok=True)
                    if method == "attention_token_compression":
                        save_attention_heatmap(score_result, tokenized, viz_dir / "attention_heatmap.png")
                    save_word_overlay_html(
                        token_records=tokenized.token_records,
                        word_units=word_units,
                        selection=selection,
                        output_path=viz_dir / "token_overlay.html",
                        title=f"{example.example_id} | {method} | B={budget}",
                    )
                    save_text(viz_dir / "compressed_prompt.txt", result.compressed_prompt)
            except Exception as exc:
                info = {
                    "example_id": example.example_id,
                    "stage": "generation",
                    "method": method,
                    "budget": budget,
                    "error": str(exc),
                    "type": type(exc).__name__,
                    "model_id": model_id,
                    "dataset": dataset,
                }
                write_failure_record(writers["failures"], info)

    raw_compressed = CompressedContext(
        text="\n\n".join(
            f"[DOC {c.rank} | id={c.context_id} | title={c.title or '?'}]\n{c.text}"
            for c in contexts
        ),
        chunks=[],
        original_doc_token_count=sum(len(tokenizer.encode(c.text, add_special_tokens=False)) for c in contexts),
        compressed_doc_token_count=sum(len(tokenizer.encode(c.text, add_special_tokens=False)) for c in contexts),
        full_prompt_token_count=0,
        dropped_chunks=[],
    )
    raw_prompt = build_generation_prompt(example.question, raw_compressed.text)
    raw_compressed.full_prompt_token_count = measure_full_prompt_tokens(tokenizer, raw_prompt)

    chat_kwargs = _qwen_chat_template_kwargs(model_id, config)
    try:
        def raw_gen() -> tuple[str, str, int]:
            return run_generation(
                model=model,
                tokenizer=tokenizer,
                question=example.question,
                compressed_context=raw_compressed.text,
                config=config.generation,
                use_chat_template=config.scoring.use_chat_template,
                chat_template_kwargs=chat_kwargs,
            )

        (prediction, raw_prompt, full_prompt_tokens), raw_gen_latency_s, _ = timed_run(
            fn=raw_gen,
            warmup_runs=0,
            timed_runs=max(1, config.latency.timed_runs),
            cuda_synchronize=config.latency.cuda_synchronize,
            reduction=config.latency.reduction,
        )
        raw_compressed.full_prompt_token_count = full_prompt_tokens
        em, f1 = best_em_f1(prediction, example.answers)
        raw_result = CompressionResult(
            example_id=example.example_id,
            model_id=model_id,
            dataset=dataset,
            method=raw_label,
            budget=raw_compressed.compressed_doc_token_count,
            question=example.question,
            answers=example.answers,
            compressed_context=raw_compressed,
            compressed_prompt=raw_prompt,
            prediction=prediction,
            em=em,
            f1=f1,
            token_records=tokenized.token_records,
            chunk_allocations={},
            chunk_quota_slack={},
            dropped_chunks=[],
            scoring_latency_s=0.0,
            compression_latency_s=0.0,
            generation_latency_s=raw_gen_latency_s,
            total_latency_s=raw_gen_latency_s,
            usable_layer_fraction=usable_fraction,
            diagnostics={"selection_method": "raw_top_k"},
        )
        if config.logging.save_native_schema:
            write_native_result_row(writers["native"], raw_result, config_label=raw_label)
        results.append(raw_result)
    except Exception as exc:
        info = {
            "example_id": example.example_id,
            "stage": "raw_generation",
            "error": str(exc),
            "type": type(exc).__name__,
            "model_id": model_id,
            "dataset": dataset,
        }
        write_failure_record(writers["failures"], info)

    if visualize and config.visualization.enable and allocations_by_budget_attn:
        viz_dir = writers["viz_root"] / example.example_id
        save_chunk_allocation_chart(
            allocations_by_budget=allocations_by_budget_attn,
            output_path=viz_dir / "chunk_allocation.png",
        )
        save_text(viz_dir / "raw_prompt.txt", raw_prompt)

    return results


def run_pipeline(
    config: CompressionConfig,
    examples_by_dataset: dict[str, list[RAGExample]],
    output_root: Path,
) -> dict[str, Any]:
    _set_determinism(config)
    failure_tracker = FailureTracker(
        threshold_fraction=config.failure_policy.abort_threshold_fraction,
        attempted_floor=config.failure_policy.attempted_floor_for_threshold,
    )
    summary: dict[str, Any] = {"models": {}}

    for model_id in config.models:
        model, tokenizer = load_model_and_tokenizer(model_id, config.scoring)
        scorer = AttentionScorer(model=model, tokenizer=tokenizer, config=config.scoring, model_id=model_id)
        summary["models"][model_id] = {}
        for dataset, examples in examples_by_dataset.items():
            writers = open_writers(output_root, model_id, dataset)
            n_completed = 0
            n_failed = 0
            try:
                for i, example in enumerate(examples):
                    visualize = i < 10
                    try:
                        results = process_example(
                            example=example,
                            model=model,
                            tokenizer=tokenizer,
                            scorer=scorer,
                            model_id=model_id,
                            dataset=dataset,
                            config=config,
                            writers=writers,
                            failure_tracker=failure_tracker,
                            visualize=visualize,
                        )
                        if results is None:
                            n_failed += 1
                        else:
                            n_completed += 1
                    except FailureRateExceeded as exc:
                        summary["models"][model_id][dataset] = {
                            "aborted": True,
                            "reason": str(exc),
                            "completed": n_completed,
                            "failed": n_failed,
                        }
                        raise
            finally:
                for w in writers.values():
                    if isinstance(w, JsonlWriter):
                        w.close()
            summary["models"][model_id][dataset] = {
                "completed": n_completed,
                "failed": n_failed,
            }

        del model, tokenizer, scorer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary["failure_tracker"] = failure_tracker.summary()
    return summary
