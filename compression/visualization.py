"""Visualizations: token-level heatmaps, word-level overlays, chunk allocation charts."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

import torch

from compression.data_types import (
    AttentionScoreResult,
    CompressedContext,
    SelectionResult,
    TokenizedPrompt,
    TokenRecord,
    WordUnit,
)


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_attention_heatmap(
    score_result: AttentionScoreResult,
    prompt: TokenizedPrompt,
    output_path: Path,
    max_doc_tokens: int = 256,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    per_layer = score_result.per_layer_doc_scores
    if per_layer.numel() == 0:
        return
    n_doc = per_layer.shape[-1]
    if n_doc > max_doc_tokens:
        step = max(1, n_doc // max_doc_tokens)
        idx = list(range(0, n_doc, step))[:max_doc_tokens]
        per_layer = per_layer[:, idx]

    fig, ax = plt.subplots(figsize=(min(20, max(6, per_layer.shape[1] / 8)), 6))
    im = ax.imshow(per_layer.numpy(), aspect="auto", cmap="viridis")
    ax.set_xlabel(f"Document token (downsampled if > {max_doc_tokens})")
    ax.set_ylabel("Usable layer index")
    ax.set_title("Per-layer query-summed attention to document tokens")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    _ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def save_zoom_heatmap(
    a_qd_mean: torch.Tensor,
    query_tokens: list[str],
    document_tokens: list[str],
    top_k_doc: int,
    output_path: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    if a_qd_mean.numel() == 0:
        return
    doc_means = a_qd_mean.mean(dim=0)
    top_idx = torch.topk(doc_means, k=min(top_k_doc, doc_means.shape[0])).indices.tolist()
    sliced = a_qd_mean[:, top_idx]
    labels_doc = [document_tokens[i] for i in top_idx]

    fig, ax = plt.subplots(figsize=(min(18, max(6, len(labels_doc) / 4)), max(4, len(query_tokens) / 4)))
    im = ax.imshow(sliced.numpy(), aspect="auto", cmap="magma")
    ax.set_xticks(range(len(labels_doc)))
    ax.set_xticklabels(labels_doc, rotation=70, fontsize=7)
    ax.set_yticks(range(len(query_tokens)))
    ax.set_yticklabels(query_tokens, fontsize=8)
    ax.set_title(f"Question x top-{len(labels_doc)} doc tokens (head-mean per layer-mean)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    _ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def save_word_overlay_html(
    token_records: list[TokenRecord],
    word_units: list[WordUnit],
    selection: SelectionResult,
    output_path: Path,
    title: str = "Compressed context overlay",
) -> None:
    units_by_id = {u.unit_id: u for u in word_units}
    chunks: dict[str, list[WordUnit]] = {}
    for u in word_units:
        chunks.setdefault(u.chunk_id, []).append(u)
    for cid in chunks:
        chunks[cid].sort(key=lambda u: min(u.token_indices))

    parts: list[str] = []
    parts.append("<!doctype html>")
    parts.append("<html><head><meta charset='utf-8'>")
    parts.append(f"<title>{html.escape(title)}</title>")
    parts.append("<style>")
    parts.append("body{font-family:ui-monospace,Menlo,monospace;line-height:1.5;padding:1.5rem;max-width:1100px;margin:auto;}")
    parts.append(".kept{background:#d6f5d6;color:#0a3d0a;padding:0 1px;}")
    parts.append(".dropped{color:#aaa;text-decoration:line-through;padding:0 1px;}")
    parts.append(".meta{font-weight:600;color:#444;background:#f2f2f2;padding:.25rem .5rem;border-radius:4px;margin:.5rem 0 .25rem 0;display:inline-block;}")
    parts.append(".dropped-chunk{opacity:.4;border:1px dashed #999;padding:.5rem;margin:.5rem 0;}")
    parts.append(".chunk{margin:.75rem 0;padding:.5rem;border-left:3px solid #88a;}")
    parts.append("h1{font-size:1.1rem;}")
    parts.append("</style></head><body>")
    parts.append(f"<h1>{html.escape(title)} — budget B={selection.budget}, method={html.escape(selection.method)}</h1>")
    parts.append(f"<p>Dropped chunks: {len(selection.dropped_chunks)}; retained chunks: {len(selection.retained_chunks)}.</p>")

    for chunk_id, units in chunks.items():
        is_dropped = chunk_id in selection.dropped_chunks
        cls = "dropped-chunk" if is_dropped else "chunk"
        parts.append(f"<div class='{cls}'>")
        rank = units[0].chunk_rank if units else "?"
        parts.append(f"<div class='meta'>[DOC {html.escape(str(rank))} | id={html.escape(chunk_id)}]</div><br>")
        for u in units:
            kept = u.unit_id in selection.kept_word_unit_ids and not is_dropped
            cls_unit = "kept" if kept else "dropped"
            parts.append(f"<span class='{cls_unit}' title='score={u.score:.4f}'>{html.escape(u.text)}</span>")
        parts.append("</div>")

    parts.append("</body></html>")
    _ensure_dir(output_path.parent)
    output_path.write_text("\n".join(parts), encoding="utf-8")


def save_chunk_allocation_chart(
    allocations_by_budget: dict[int, dict[str, int]],
    output_path: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if not allocations_by_budget:
        return
    budgets = sorted(allocations_by_budget.keys())
    chunk_ids: list[str] = []
    seen: set[str] = set()
    for b in budgets:
        for cid in allocations_by_budget[b].keys():
            if cid not in seen:
                seen.add(cid)
                chunk_ids.append(cid)

    bottom = [0.0] * len(budgets)
    fig, ax = plt.subplots(figsize=(8, 5))
    for cid in chunk_ids:
        heights = [allocations_by_budget[b].get(cid, 0) for b in budgets]
        ax.bar([str(b) for b in budgets], heights, bottom=bottom, label=cid)
        bottom = [bot + h for bot, h in zip(bottom, heights)]
    ax.set_xlabel("Budget B")
    ax.set_ylabel("Allocated tokens")
    ax.set_title("Chunk allocation across budgets")
    if len(chunk_ids) <= 10:
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    _ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def save_text(path: Path, content: str) -> None:
    _ensure_dir(path.parent)
    path.write_text(content, encoding="utf-8")
