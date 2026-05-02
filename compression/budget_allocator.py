"""Allocate token budget across chunks; select word units within each chunk."""

from __future__ import annotations

import math
from typing import Optional

from compression.config import CompressionStageConfig
from compression.data_types import SelectionResult, TokenRecord, WordUnit


def chunk_score_normalized(
    chunk_top_k_scores: list[float],
    num_doc_tokens: int,
    normalization: str,
) -> float:
    if not chunk_top_k_scores:
        return 0.0
    base = sum(chunk_top_k_scores) / len(chunk_top_k_scores)
    if num_doc_tokens <= 0:
        return base
    if normalization == "sqrt_length":
        return base / math.sqrt(num_doc_tokens)
    if normalization == "linear_length":
        return base / num_doc_tokens
    if normalization == "none":
        return base
    raise ValueError(f"Unknown cross_chunk_normalization: {normalization}")


def compute_chunk_scores(
    units_by_chunk: dict[str, list[WordUnit]],
    doc_token_count_by_chunk: dict[str, int],
    config: CompressionStageConfig,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for chunk_id, units in units_by_chunk.items():
        if not units:
            scores[chunk_id] = 0.0
            continue
        n_scoreable = doc_token_count_by_chunk.get(chunk_id, len(units))
        k_i = max(
            config.chunk_top_k_min,
            min(
                config.chunk_top_k_max,
                math.ceil(config.chunk_top_k_fraction * n_scoreable),
            ),
        )
        k_i = min(k_i, len(units))
        sorted_unit_scores = sorted((u.score for u in units), reverse=True)[:k_i]
        scores[chunk_id] = chunk_score_normalized(
            chunk_top_k_scores=sorted_unit_scores,
            num_doc_tokens=n_scoreable,
            normalization=config.cross_chunk_normalization,
        )
    return scores


def _select_units_for_quota(
    units: list[WordUnit],
    quota_tokens: int,
) -> tuple[list[WordUnit], int, int]:
    """Greedily select word units in score-descending order until quota is reached.

    Returns (selected_units, realized_token_count, slack).
    Slack = quota - realized (always >= 0; word atomicity may underfill).
    """
    if quota_tokens <= 0 or not units:
        return [], 0, max(0, quota_tokens)
    sorted_units = sorted(
        units,
        key=lambda u: (-u.score, min(u.token_indices), u.chunk_rank),
    )
    selected: list[WordUnit] = []
    realized = 0
    for u in sorted_units:
        cost = len(u.token_indices)
        if realized + cost > quota_tokens:
            continue
        selected.append(u)
        realized += cost
        if realized >= quota_tokens:
            break
    slack = max(0, quota_tokens - realized)
    return selected, realized, slack


def allocate_and_select(
    token_records: list[TokenRecord],
    word_units: list[WordUnit],
    chunk_ranks: dict[str, int],
    budget: int,
    config: CompressionStageConfig,
) -> SelectionResult:
    units_by_chunk: dict[str, list[WordUnit]] = {}
    for u in word_units:
        units_by_chunk.setdefault(u.chunk_id, []).append(u)

    doc_token_count_by_chunk: dict[str, int] = {}
    for u in word_units:
        doc_token_count_by_chunk[u.chunk_id] = (
            doc_token_count_by_chunk.get(u.chunk_id, 0) + len(u.token_indices)
        )

    chunk_scores = compute_chunk_scores(
        units_by_chunk=units_by_chunk,
        doc_token_count_by_chunk=doc_token_count_by_chunk,
        config=config,
    )

    score_total = sum(s for s in chunk_scores.values() if s > 0)
    if score_total <= 0 or not math.isfinite(score_total):
        raise RuntimeError(
            "All chunk scores are zero or non-finite; cannot allocate budget."
        )

    chunk_cap = math.ceil(config.chunk_max_fraction_of_budget * budget)

    raw_quotas: dict[str, float] = {}
    quotas: dict[str, int] = {}
    fractional_remainders: dict[str, float] = {}
    for chunk_id, score in chunk_scores.items():
        if score <= 0:
            raw_quotas[chunk_id] = 0.0
            quotas[chunk_id] = 0
            fractional_remainders[chunk_id] = 0.0
            continue
        raw = budget * score / score_total
        raw_quotas[chunk_id] = raw
        floor_q = math.floor(raw)
        cap_q = min(floor_q, chunk_cap, doc_token_count_by_chunk.get(chunk_id, floor_q))
        quotas[chunk_id] = max(0, cap_q)
        fractional_remainders[chunk_id] = raw - floor_q

    allocated_total = sum(quotas.values())
    remaining = budget - allocated_total

    sorted_for_fill = sorted(
        chunk_scores.keys(),
        key=lambda c: (
            -fractional_remainders[c],
            -chunk_scores[c],
            chunk_ranks.get(c, 0),
        ),
    )

    while remaining > 0:
        progressed = False
        for chunk_id in sorted_for_fill:
            if remaining <= 0:
                break
            if chunk_scores[chunk_id] <= 0:
                continue
            ceiling = min(
                chunk_cap,
                doc_token_count_by_chunk.get(chunk_id, quotas[chunk_id]),
            )
            if quotas[chunk_id] < ceiling:
                quotas[chunk_id] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    kept_token_indices: set[int] = set()
    dropped_token_indices: set[int] = set()
    kept_unit_ids: set[int] = set()
    dropped_unit_ids: set[int] = set()
    chunk_realized: dict[str, int] = {}
    chunk_slack: dict[str, int] = {}
    dropped_chunks: list[str] = []
    retained_chunks: list[str] = []

    for chunk_id, units in units_by_chunk.items():
        quota = quotas.get(chunk_id, 0)
        if quota == 0:
            dropped_chunks.append(chunk_id)
            for u in units:
                dropped_unit_ids.add(u.unit_id)
                for idx in u.token_indices:
                    dropped_token_indices.add(idx)
            chunk_realized[chunk_id] = 0
            chunk_slack[chunk_id] = 0
            continue

        selected, realized, slack = _select_units_for_quota(units, quota)
        chunk_realized[chunk_id] = realized
        chunk_slack[chunk_id] = slack

        if realized == 0:
            dropped_chunks.append(chunk_id)
            for u in units:
                dropped_unit_ids.add(u.unit_id)
                for idx in u.token_indices:
                    dropped_token_indices.add(idx)
            continue

        retained_chunks.append(chunk_id)
        selected_unit_ids = {u.unit_id for u in selected}
        for u in units:
            if u.unit_id in selected_unit_ids:
                kept_unit_ids.add(u.unit_id)
                for idx in u.token_indices:
                    kept_token_indices.add(idx)
            else:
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
            rec.removal_reason = "low_attention_under_budget"

    return SelectionResult(
        budget=budget,
        method="attention_token_compression",
        kept_token_indices=kept_token_indices,
        dropped_token_indices=dropped_token_indices,
        kept_word_unit_ids=kept_unit_ids,
        dropped_word_unit_ids=dropped_unit_ids,
        chunk_allocations=quotas,
        chunk_realized_token_counts=chunk_realized,
        chunk_quota_slack=chunk_slack,
        chunk_scores=chunk_scores,
        dropped_chunks=dropped_chunks,
        retained_chunks=retained_chunks,
        diagnostics={
            "total_score": score_total,
            "fill_remainder_after_floor": budget - sum(math.floor(raw_quotas[c]) for c in raw_quotas),
        },
    )
