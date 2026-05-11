"""JSONL sidecar writer, deletion-audit CSV, failure log."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from compression.data_types import (
    CompressionResult,
    SelectionResult,
    TokenRecord,
    WordUnit,
)


class JsonlWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fh = open(path, "a", encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=False, default=_json_default))
        self._fh.write("\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, set):
        return sorted(obj)
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def write_native_result_row(
    writer: JsonlWriter,
    result: CompressionResult,
    config_label: str,
) -> None:
    row = {
        "model_id": result.model_id,
        "dataset": result.dataset,
        "method": result.method,
        "budget": result.budget,
        "config_label": config_label,
        "example_id": result.example_id,
        "question": result.question,
        "answers": result.answers,
        "prediction": result.prediction,
        "em": result.em,
        "f1": result.f1,
        "original_doc_token_count": result.compressed_context.original_doc_token_count,
        "compressed_doc_token_count": result.compressed_context.compressed_doc_token_count,
        "full_prompt_token_count": result.compressed_context.full_prompt_token_count,
        "compression_ratio_doc_tokens": (
            result.compressed_context.compressed_doc_token_count
            / max(1, result.compressed_context.original_doc_token_count)
        ),
        "scoring_latency_s": result.scoring_latency_s,
        "compression_latency_s": result.compression_latency_s,
        "generation_latency_s": result.generation_latency_s,
        "total_latency_s": result.total_latency_s,
        "chunks_dropped": len(result.dropped_chunks),
        "usable_layer_fraction": result.usable_layer_fraction,
    }
    writer.write(row)


def write_sidecar_record(
    writer: JsonlWriter,
    result: CompressionResult,
    selection: SelectionResult,
    word_units: list[WordUnit],
) -> None:
    units_summary = [
        {
            "unit_id": u.unit_id,
            "chunk_id": u.chunk_id,
            "chunk_rank": u.chunk_rank,
            "token_indices": u.token_indices,
            "unit_text": u.text,
            "score": u.score,
            "kept": u.unit_id in selection.kept_word_unit_ids,
        }
        for u in word_units
    ]
    tokens_summary = [
        {
            "global_token_index": r.global_token_index,
            "chunk_id": r.chunk_id,
            "chunk_local_token_index": r.chunk_local_token_index,
            "token_text": r.token_text,
            "role": r.role,
            "sink_excluded": r.sink_excluded,
            "word_unit_id": r.word_unit_id,
            "attention_score": r.attention_score,
            "kept": r.kept,
            "removal_reason": r.removal_reason,
        }
        for r in result.token_records if r.role == "document"
    ]
    record = {
        "example_id": result.example_id,
        "model_id": result.model_id,
        "dataset": result.dataset,
        "method": result.method,
        "budget": result.budget,
        "question": result.question,
        "answers": result.answers,
        "prediction": result.prediction,
        "em": result.em,
        "f1": result.f1,
        "original_doc_token_count": result.compressed_context.original_doc_token_count,
        "compressed_doc_token_count": result.compressed_context.compressed_doc_token_count,
        "full_prompt_token_count": result.compressed_context.full_prompt_token_count,
        "chunk_allocations": result.chunk_allocations,
        "chunk_realized_token_counts": selection.chunk_realized_token_counts,
        "chunk_quota_slack": result.chunk_quota_slack,
        "chunk_scores": selection.chunk_scores,
        "dropped_chunks": result.dropped_chunks,
        "diagnostics": result.diagnostics,
        "word_units": units_summary,
        "document_tokens": tokens_summary,
    }
    writer.write(record)


def write_deletion_audit_csv(
    path: Path,
    result: CompressionResult,
    selection: SelectionResult,
    word_units: list[WordUnit],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if not file_exists:
            writer.writerow([
                "example_id",
                "budget",
                "method",
                "chunk_id",
                "chunk_rank",
                "word_unit_id",
                "token_indices",
                "unit_text",
                "unit_score",
                "kept",
                "removal_reason",
            ])
        # Per-method removal-reason labels.  When a new method is added (e.g.
        # llmlingua2) it should claim its own label here rather than fall
        # through to the generic baseline tag.
        _removal_reason_by_method: dict[str, str] = {
            "attention_token_compression": "low_attention_under_budget",
            "llmlingua2": "llmlingua2_classifier_drop",
        }
        for u in word_units:
            kept = u.unit_id in selection.kept_word_unit_ids
            method = selection.method or ""
            if kept:
                removal = None
            elif method in _removal_reason_by_method:
                removal = _removal_reason_by_method[method]
            elif method.startswith("first_n_top_"):
                removal = "first_n_truncation"
            else:
                removal = f"{method}_drop"
            writer.writerow([
                result.example_id,
                result.budget,
                result.method,
                u.chunk_id,
                u.chunk_rank,
                u.unit_id,
                "|".join(str(i) for i in u.token_indices),
                u.text.replace("\n", " ").strip(),
                f"{u.score:.6f}",
                int(kept),
                removal or "",
            ])


def write_failure_record(writer: JsonlWriter, record: dict[str, Any]) -> None:
    writer.write(record)


def open_writers(output_root: Path, model_id: str, dataset: str) -> dict[str, Any]:
    from compression.utils import safe_model_dir
    base = output_root / safe_model_dir(model_id) / dataset
    return {
        "native": JsonlWriter(base / "results.jsonl"),
        "sidecar": JsonlWriter(base / "attention_compression.jsonl"),
        "failures": JsonlWriter(base / "failures.jsonl"),
        "audit_csv_path": base / "deletion_audit.csv",
        "viz_root": base / "visualizations",
    }
