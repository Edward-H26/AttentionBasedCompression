"""Group BPE subwords into word units; aggregate per-unit attention scores."""

from __future__ import annotations

from typing import Iterable

from compression.data_types import TokenRecord, WordUnit


def group_word_units(
    token_records: list[TokenRecord],
    scores_by_doc_position: dict[int, float],
    aggregation: str = "max",
) -> list[WordUnit]:
    """Group consecutive scoreable document tokens within each chunk into word units.

    A new unit starts when the current token is a word-start token (leading space
    in BPE) OR when the chunk_id transitions OR at the start of any chunk.
    """
    units: list[WordUnit] = []
    current: list[TokenRecord] = []
    current_chunk_id: str | None = None
    next_unit_id = 0

    def flush() -> None:
        nonlocal next_unit_id, current, current_chunk_id
        if not current:
            return
        token_indices = [t.global_token_index for t in current]
        scores = [scores_by_doc_position.get(idx, 0.0) for idx in token_indices]
        if aggregation == "max":
            unit_score = max(scores) if scores else 0.0
        elif aggregation == "mean":
            unit_score = sum(scores) / len(scores) if scores else 0.0
        elif aggregation == "sum":
            unit_score = sum(scores)
        else:
            raise ValueError(f"Unknown word-unit aggregation: {aggregation}")
        text = "".join(t.token_text for t in current)
        units.append(WordUnit(
            unit_id=next_unit_id,
            chunk_id=current_chunk_id or "",
            chunk_rank=current[0].chunk_rank or 0,
            token_indices=token_indices,
            text=text,
            score=unit_score,
            is_first_in_chunk=False,
        ))
        for tok in current:
            tok.word_unit_id = next_unit_id
        next_unit_id += 1
        current = []

    for rec in token_records:
        if rec.role != "document" or rec.sink_excluded:
            continue
        if rec.global_token_index not in scores_by_doc_position:
            continue
        if rec.chunk_id != current_chunk_id:
            flush()
            current_chunk_id = rec.chunk_id
            current.append(rec)
            continue
        if rec.is_word_start and current:
            flush()
            current_chunk_id = rec.chunk_id
            current.append(rec)
        else:
            current.append(rec)
    flush()

    by_chunk: dict[str, list[WordUnit]] = {}
    for u in units:
        by_chunk.setdefault(u.chunk_id, []).append(u)
    for chunk_units in by_chunk.values():
        if chunk_units:
            chunk_units[0].is_first_in_chunk = True

    return units


def units_for_chunk(units: Iterable[WordUnit], chunk_id: str) -> list[WordUnit]:
    return [u for u in units if u.chunk_id == chunk_id]
