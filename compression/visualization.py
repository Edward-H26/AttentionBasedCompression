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


def save_word_overlay_text(
    token_records: list[TokenRecord],
    word_units: list[WordUnit],
    selection: SelectionResult,
    output_path: Path,
    title: str = "Compressed context overlay",
    *,
    question: Optional[str] = None,
    gold_answers: Optional[list[str]] = None,
    prediction: Optional[str] = None,
    em: Optional[float] = None,
    f1: Optional[float] = None,
    model_id: Optional[str] = None,
    dataset: Optional[str] = None,
) -> None:
    """Plain-text deletion overlay (no HTML).

    Top of the file includes a verifiable header:
      - Question
      - Gold answer(s)
      - Prediction (what the generator output)
      - EM / F1 score
      - Model id, dataset, method, budget
    Then per-chunk word-by-word kept (plain) vs dropped (markdown `~~strike~~`)
    rendering. Drops are also valid markdown so the file renders cleanly in
    any markdown viewer.
    """
    chunks: dict[str, list[WordUnit]] = {}
    for u in word_units:
        chunks.setdefault(u.chunk_id, []).append(u)
    for cid in chunks:
        chunks[cid].sort(key=lambda u: min(u.token_indices))

    lines: list[str] = []
    lines.append(f"# {title}")
    lines.append("")
    # Verification header — lets a reader cross-check the compression
    # decisions against the question and the generated answer.
    if question is not None or gold_answers is not None or prediction is not None:
        lines.append("## Verification")
        if question is not None:
            lines.append(f"- **Question:** {question}")
        if gold_answers:
            gold_str = ", ".join(repr(a) for a in gold_answers)
            lines.append(f"- **Gold answer(s):** {gold_str}")
        if prediction is not None:
            lines.append(f"- **Prediction:** {prediction!r}")
        if em is not None or f1 is not None:
            em_str = f"{em*100:.0f}%" if em is not None else "—"
            f1_str = f"{f1*100:.0f}%" if f1 is not None else "—"
            lines.append(f"- **EM / F1:** {em_str} / {f1_str}")
        if model_id or dataset:
            lines.append(f"- **Model / dataset:** {model_id or '—'} / {dataset or '—'}")
        lines.append("")
    lines.append(f"_method=`{selection.method}`, budget B={selection.budget}, "
                 f"dropped_chunks={len(selection.dropped_chunks)}, "
                 f"retained_chunks={len(selection.retained_chunks)}_  ")
    lines.append("")
    lines.append("## Compressed context (kept words plain, dropped words `~~struck~~`)")
    lines.append("")

    for chunk_id, units in chunks.items():
        is_dropped = chunk_id in selection.dropped_chunks
        rank = units[0].chunk_rank if units else "?"
        marker = " (CHUNK DROPPED)" if is_dropped else ""
        lines.append(f"### [DOC {rank} | id={chunk_id}]{marker}")
        rendered: list[str] = []
        for u in units:
            kept = u.unit_id in selection.kept_word_unit_ids and not is_dropped
            text = u.text.strip()
            if not text:
                continue
            if kept:
                rendered.append(text)
            else:
                rendered.append(f"~~{text}~~")
        lines.append(" ".join(rendered))
        lines.append("")

    _ensure_dir(output_path.parent)
    output_path.write_text("\n".join(lines), encoding="utf-8")




def save_word_overlay_png(
    token_records: list[TokenRecord],
    word_units: list[WordUnit],
    selection: SelectionResult,
    output_path: Path,
    title: str = "Compressed context overlay",
    max_chunks: int = 5,
    max_words_per_chunk: int = 80,
) -> None:
    """PNG overlay: kept words colored by attention score, dropped words faded.

    Useful for inline display in notebooks. Uses matplotlib only; never emits HTML.
    Layout: one row per chunk, words flowed left-to-right with wrapping.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    chunks: dict[str, list[WordUnit]] = {}
    for u in word_units:
        chunks.setdefault(u.chunk_id, []).append(u)
    for cid in chunks:
        chunks[cid].sort(key=lambda u: min(u.token_indices))
    chunk_ids = list(chunks.keys())[:max_chunks]
    if not chunk_ids:
        return

    # color scale: per-chunk min-max of unit scores (kept words). Dropped words greyed out.
    fig_height = 0.6 + 1.4 * len(chunk_ids)
    fig, ax = plt.subplots(figsize=(11, fig_height))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(chunk_ids))
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title(title, fontsize=10, loc="left")

    for row, cid in enumerate(chunk_ids):
        units = chunks[cid][:max_words_per_chunk]
        is_chunk_dropped = cid in selection.dropped_chunks
        rank = units[0].chunk_rank if units else "?"
        header = f"[DOC {rank} | id={cid}]" + (" (DROPPED)" if is_chunk_dropped else "")
        ax.text(0, row + 0.05, header, fontsize=8, fontweight="bold", color="#555")
        scores = [u.score for u in units]
        if scores:
            lo, hi = min(scores), max(scores)
            rng = (hi - lo) or 1.0
        x = 0.0
        y = row + 0.45
        line_h = 0.28
        for u in units:
            text = u.text.strip()
            if not text:
                continue
            kept = (u.unit_id in selection.kept_word_unit_ids) and (not is_chunk_dropped)
            # rough word width estimate (axes coords)
            w = max(0.012, 0.011 * len(text) + 0.005)
            if x + w > 1.0:
                x = 0.0
                y += line_h
                if y > row + 1.0:
                    break
            if kept:
                norm = (u.score - lo) / rng
                color = (0.05, 0.5 + 0.4 * norm, 0.05, 1.0)
                ax.text(x, y, text, fontsize=8, color=color, family="monospace")
            else:
                ax.text(x, y, text, fontsize=8, color="#bbbbbb",
                        family="monospace", alpha=0.9,
                        path_effects=[])  # no strike on PNG; gray indicates drop
            x += w

    fig.tight_layout()
    _ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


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
