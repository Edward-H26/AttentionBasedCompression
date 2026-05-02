"""Non-attention baselines: First-N tokens of concatenated context."""

from __future__ import annotations

from compression.data_types import (
    CompressedChunk,
    CompressedContext,
    Context,
    SelectionResult,
    TokenRecord,
    WordUnit,
)
from compression.prompt_segments import format_chunk_metadata


def first_n_baseline(
    tokenizer,
    contexts: list[Context],
    token_records: list[TokenRecord],
    word_units: list[WordUnit],
    budget: int,
) -> tuple[CompressedContext, SelectionResult]:
    """Take the first B scoreable document tokens (segment-aware, word-atomic).

    Equivalent to "select word units in their natural order until total kept tokens >= B".
    """
    by_chunk_units: dict[str, list[WordUnit]] = {}
    for u in word_units:
        by_chunk_units.setdefault(u.chunk_id, []).append(u)
    for chunk_units in by_chunk_units.values():
        chunk_units.sort(key=lambda u: min(u.token_indices))

    chunk_order = list(by_chunk_units.keys())
    contexts_by_id = {c.context_id: c for c in contexts}
    chunk_order.sort(
        key=lambda cid: contexts_by_id[cid].rank if cid in contexts_by_id and contexts_by_id[cid].rank is not None else 0,
    )

    kept_token_indices: set[int] = set()
    dropped_token_indices: set[int] = set()
    kept_unit_ids: set[int] = set()
    dropped_unit_ids: set[int] = set()
    chunk_allocations: dict[str, int] = {}
    chunk_realized: dict[str, int] = {}
    chunk_slack: dict[str, int] = {}
    dropped_chunks: list[str] = []
    retained_chunks: list[str] = []

    remaining = budget
    for chunk_id in chunk_order:
        units = by_chunk_units[chunk_id]
        chunk_alloc = 0
        for u in units:
            cost = len(u.token_indices)
            if remaining <= 0:
                break
            if cost > remaining:
                break
            kept_unit_ids.add(u.unit_id)
            for idx in u.token_indices:
                kept_token_indices.add(idx)
            remaining -= cost
            chunk_alloc += cost
        chunk_allocations[chunk_id] = chunk_alloc
        chunk_realized[chunk_id] = chunk_alloc
        chunk_slack[chunk_id] = 0
        if chunk_alloc == 0:
            dropped_chunks.append(chunk_id)
        else:
            retained_chunks.append(chunk_id)
        for u in units:
            if u.unit_id not in kept_unit_ids:
                dropped_unit_ids.add(u.unit_id)
                for idx in u.token_indices:
                    dropped_token_indices.add(idx)

    for rec in token_records:
        if rec.role != "document" or rec.sink_excluded:
            continue
        if rec.global_token_index in kept_token_indices:
            rec.kept = True
            rec.removal_reason = None
        else:
            rec.kept = False
            rec.removal_reason = "first_n_truncation"

    by_chunk_records: dict[str, list[TokenRecord]] = {}
    for rec in token_records:
        if rec.role == "document" and rec.chunk_id is not None:
            by_chunk_records.setdefault(rec.chunk_id, []).append(rec)

    compressed_chunks: list[CompressedChunk] = []
    chunks_text_parts: list[str] = []
    original_doc_token_count = sum(len(v) for v in by_chunk_records.values())
    compressed_doc_token_count = 0

    for chunk_id in chunk_order:
        if chunk_id in dropped_chunks:
            continue
        chunk = contexts_by_id.get(chunk_id)
        if chunk is None:
            continue
        chunk_records = by_chunk_records[chunk_id]
        kept_records = [
            r for r in chunk_records
            if (not r.sink_excluded and r.global_token_index in kept_token_indices)
            or r.sink_excluded
        ]
        kept_token_ids = [r.token_id for r in kept_records]
        if not kept_token_ids:
            continue
        try:
            decoded = tokenizer.decode(
                kept_token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        except Exception:
            decoded = " ".join(r.token_text for r in kept_records)
        decoded = decoded.lstrip()

        header = format_chunk_metadata(chunk)
        kept_count_real = len([
            r for r in chunk_records
            if not r.sink_excluded and r.global_token_index in kept_token_indices
        ])
        compressed_chunks.append(CompressedChunk(
            chunk_id=chunk_id,
            chunk_rank=chunk.rank or 0,
            metadata_header=header,
            compressed_text=decoded,
            original_token_count=len(chunk_records),
            compressed_token_count=kept_count_real,
        ))
        compressed_doc_token_count += kept_count_real
        chunks_text_parts.append(f"{header}\n{decoded}")

    compressed_text = "\n\n".join(chunks_text_parts)

    compressed = CompressedContext(
        text=compressed_text,
        chunks=compressed_chunks,
        original_doc_token_count=original_doc_token_count,
        compressed_doc_token_count=compressed_doc_token_count,
        full_prompt_token_count=0,
        dropped_chunks=list(dropped_chunks),
    )

    selection = SelectionResult(
        budget=budget,
        method="first_n_baseline",
        kept_token_indices=kept_token_indices,
        dropped_token_indices=dropped_token_indices,
        kept_word_unit_ids=kept_unit_ids,
        dropped_word_unit_ids=dropped_unit_ids,
        chunk_allocations=chunk_allocations,
        chunk_realized_token_counts=chunk_realized,
        chunk_quota_slack=chunk_slack,
        chunk_scores={},
        dropped_chunks=dropped_chunks,
        retained_chunks=retained_chunks,
        diagnostics={"baseline": "first_n"},
    )

    return compressed, selection
