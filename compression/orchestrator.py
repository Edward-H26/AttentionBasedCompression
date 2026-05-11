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
from compression.inference_api import HFInferenceGenerator, load_hf_token_from_env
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
from compression.generation import run_generation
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
    save_word_overlay_png,
    save_word_overlay_text,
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
    generate_fn=None,
    llmlingua_compressor=None,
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
    elif method == "llmlingua2":
        from compression.llmlingua_baseline import llmlingua2_compress
        if llmlingua_compressor is None:
            raise RuntimeError("method='llmlingua2' requires baselines.llmlingua2=true and a loaded compressor.")
        compressed, selection = llmlingua2_compress(
            compressor=llmlingua_compressor,
            contexts=contexts,
            question=example.question,
            budget_tokens=budget,
            tokenizer=tokenizer,
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    compression_latency_s = time.perf_counter() - compress_start

    chat_kwargs = _qwen_chat_template_kwargs(model_id, config)

    if generate_fn is None:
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
    else:
        def gen_fn() -> tuple[str, str, int]:
            return generate_fn(example.question, compressed.text)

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
    generate_fn=None,
    llmlingua_compressor=None,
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

        if len(score_result.doc_scores) != len(tokenized.document_positions):
            raise RuntimeError(
                f"doc_scores length ({len(score_result.doc_scores)}) does not match "
                f"document_positions length ({len(tokenized.document_positions)}); "
                "scoring/tokenization desynced."
            )
        scores_by_doc_position: dict[int, float] = {}
        doc_scores_list = score_result.doc_scores.tolist()
        for pos, score in zip(tokenized.document_positions, doc_scores_list):
            scores_by_doc_position[pos] = float(score)
            tokenized.token_records[pos].attention_score = float(score)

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
    if config.baselines.llmlingua2 and llmlingua_compressor is not None:
        methods.append("llmlingua2")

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
                    generate_fn=generate_fn,
                    llmlingua_compressor=llmlingua_compressor,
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
                    save_word_overlay_text(
                        token_records=tokenized.token_records,
                        word_units=word_units,
                        selection=selection,
                        output_path=viz_dir / "token_overlay.md",
                        title=f"{example.example_id} | {method} | B={budget}",
                        question=example.question,
                        gold_answers=list(example.answers),
                        prediction=result.prediction,
                        em=result.em,
                        f1=result.f1,
                        model_id=model_id,
                        dataset=dataset,
                    )
                    save_word_overlay_png(
                        token_records=tokenized.token_records,
                        word_units=word_units,
                        selection=selection,
                        output_path=viz_dir / "token_overlay.png",
                        title=f"{example.example_id} | {method} | B={budget}",
                    )
                    save_text(viz_dir / "compressed_prompt.txt", result.compressed_prompt)
            except FailureRateExceeded:
                raise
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
                try:
                    failure_tracker.record_failure(model_id, dataset, info)
                except FailureRateExceeded:
                    raise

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
        if generate_fn is None:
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
        else:
            def raw_gen() -> tuple[str, str, int]:
                return generate_fn(example.question, raw_compressed.text)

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
            # Sentinel: -1 means "no compression budget applied" (raw top-K).
            # Per-example original-doc-token count is in compressed_context.
            budget=-1,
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


def _build_hf_api_generate_fn(model_id: str, tokenizer, config: CompressionConfig):
    token = load_hf_token_from_env()
    if not token:
        raise RuntimeError(
            "Generation backend is 'hf_inference_api' but no HUGGINGFACE_TOKEN found "
            "in the environment or .env file."
        )
    generator = HFInferenceGenerator(model_id=model_id, api_key=token)

    def _fn(question: str, compressed_context: str):
        return generator.generate(
            question=question,
            compressed_context=compressed_context,
            config=config.generation,
            tokenizer=tokenizer,
        )

    return _fn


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

    backend = (config.generation.backend or "local").lower()
    use_api = backend == "hf_inference_api"

    # Optionally construct the LLMLingua-2 baseline compressor once. It is
    # shared across all (model, dataset, example) iterations.
    llmlingua_compressor = None
    if getattr(config.baselines, "llmlingua2", False):
        try:
            from compression.llmlingua_baseline import build_llmlingua_compressor
            llmlingua_compressor = build_llmlingua_compressor(
                model_id=getattr(config.baselines, "llmlingua2_model_id",
                                 "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"),
            )
            print(f"[orchestrator] LLMLingua-2 baseline loaded: "
                  f"{config.baselines.llmlingua2_model_id}", flush=True)
        except Exception as exc:
            print(f"[orchestrator] LLMLingua-2 load failed; baseline disabled: {exc!s}",
                  flush=True)
            llmlingua_compressor = None

    shared_scoring_model = None
    shared_scoring_tokenizer = None
    shared_scorer = None
    shared_scoring_model_id = config.scoring_model_id

    if use_api or shared_scoring_model_id:
        scoring_id = shared_scoring_model_id or config.models[0]
        shared_scoring_model, shared_scoring_tokenizer = load_model_and_tokenizer(
            scoring_id, config.scoring
        )
        shared_scorer = AttentionScorer(
            model=shared_scoring_model,
            tokenizer=shared_scoring_tokenizer,
            config=config.scoring,
            model_id=scoring_id,
        )
        summary["scoring_model_id"] = scoring_id

    summary["generation_backend"] = backend

    for model_id in config.models:
        if use_api:
            model = shared_scoring_model
            tokenizer = shared_scoring_tokenizer
            scorer = shared_scorer
            generate_fn = _build_hf_api_generate_fn(model_id, tokenizer, config)
        elif shared_scoring_model_id:
            model = shared_scoring_model
            tokenizer = shared_scoring_tokenizer
            scorer = shared_scorer
            generate_fn = None  # local generation uses the same shared model
        else:
            model, tokenizer = load_model_and_tokenizer(model_id, config.scoring)
            scorer = AttentionScorer(
                model=model, tokenizer=tokenizer, config=config.scoring, model_id=model_id
            )
            generate_fn = None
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
                            generate_fn=generate_fn,
                            llmlingua_compressor=llmlingua_compressor,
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

        if not (use_api or shared_scoring_model_id):
            del model, tokenizer, scorer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if (use_api or shared_scoring_model_id) and shared_scoring_model is not None:
        del shared_scoring_model, shared_scoring_tokenizer, shared_scorer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary["failure_tracker"] = failure_tracker.summary()
    return summary
