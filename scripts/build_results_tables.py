"""Render image-style tables (Method / Budget / EM / F1 / ΔF1 / Ctx toks /
Prompt toks / Comp ms / Total ms) from a run-output directory.

Used to populate docs/RESULTS.md with consistent per-(generator, dataset)
tables for R1 and R2.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Short display labels for each underlying method
_METHOD_LABEL = {
    "attention_token_compression": "Attn",
    "first_n_top_5": "Trunc",
    "llmlingua2": "LLM-L2",
    "raw_top_5": "Raw",
}
# Display order (paper-style: Raw first, then baselines, then our method)
_METHOD_ORDER = ["Raw", "Trunc", "LLM-L2", "Attn"]
_BUDGETS = [128, 256, 384, 512]

# Display order for (model, dataset)
_MODEL_ORDER = [
    ("meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct"),
    ("Qwen/Qwen3.5-9B", "Qwen3.5-9B"),
    ("google/gemma-4-E4B-it", "gemma-4-E4B-it"),
]
_DATASET_LABEL = {"natural_questions": "Natural Questions", "hotpotqa": "HotpotQA"}


def _iter_results(root: Path) -> Iterable[dict]:
    for p in root.glob("*/*/results.jsonl"):
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)


def _aggregate(root: Path) -> dict:
    """Build a dict keyed by (model_short, dataset, display_label, budget_or_None) →
    metrics dict.
    """
    agg: dict = defaultdict(lambda: defaultdict(list))
    for r in _iter_results(root):
        model_short = r["model_id"].split("/")[-1]
        method = r["method"]
        label = _METHOD_LABEL.get(method)
        if label is None:
            continue
        # Raw rows collapse to a single bucket (no real budget)
        budget_key = "top-5" if method == "raw_top_5" else r["budget"]
        key = (model_short, r["dataset"], label, budget_key)
        agg[key]["em"].append(r["em"])
        agg[key]["f1"].append(r["f1"])
        agg[key]["kept"].append(r.get("compressed_doc_token_count", 0))
        agg[key]["prompt"].append(r.get("full_prompt_token_count", 0))
        agg[key]["comp_lat"].append(r.get("compression_latency_s", 0.0))
        agg[key]["total_lat"].append(r.get("total_latency_s", 0.0))
    return agg


def _fmt_row(label: str, budget: str, em: float, f1: float, df1: str,
             ctx: float, prompt: float, comp_ms: float, total_ms: float) -> str:
    return (
        f"{label:<7s}  {budget:>6s}  "
        f"{em*100:>5.1f}  {f1*100:>5.1f}  {df1:>5s}  "
        f"{ctx:>9.0f}  {prompt:>11.0f}  "
        f"{comp_ms:>7.0f}  {total_ms:>7.0f}"
    )


def _build_table(agg: dict, model_short: str, dataset: str) -> str:
    """Build one image-style table for a (model, dataset) cell."""
    lines = []
    header = f"{'Method':<7s}  {'Budget':>6s}  {'EM':>5s}  {'F1':>5s}  {'ΔF1':>5s}  {'Ctx toks':>9s}  {'Prompt toks':>11s}  {'Comp ms':>7s}  {'Total ms':>7s}"
    sep = "-" * len(header)
    lines.append(header)
    lines.append(sep)

    # Find raw F1 for this (model, dataset) to compute ΔF1
    raw_key = (model_short, dataset, "Raw", "top-5")
    raw_f1 = None
    if raw_key in agg:
        raw_f1 = statistics.mean(agg[raw_key]["f1"])

    # Emit rows in the chosen order
    for label in _METHOD_ORDER:
        if label == "Raw":
            key = (model_short, dataset, "Raw", "top-5")
            v = agg.get(key)
            if not v:
                continue
            em = statistics.mean(v["em"])
            f1 = statistics.mean(v["f1"])
            ctx = statistics.mean(v["kept"])
            prompt = statistics.mean(v["prompt"])
            comp_ms = statistics.mean(v["comp_lat"]) * 1000.0
            total_ms = statistics.mean(v["total_lat"]) * 1000.0
            lines.append(_fmt_row(label, "top-5", em, f1, "–",
                                  ctx, prompt, comp_ms, total_ms))
        else:
            for B in _BUDGETS:
                key = (model_short, dataset, label, B)
                v = agg.get(key)
                if not v:
                    continue
                em = statistics.mean(v["em"])
                f1 = statistics.mean(v["f1"])
                ctx = statistics.mean(v["kept"])
                prompt = statistics.mean(v["prompt"])
                comp_ms = statistics.mean(v["comp_lat"]) * 1000.0
                total_ms = statistics.mean(v["total_lat"]) * 1000.0
                if raw_f1 is None:
                    df1_str = "–"
                else:
                    d = (f1 - raw_f1) * 100.0
                    sign = "+" if d >= 0 else ""
                    df1_str = f"{sign}{d:.1f}"
                lines.append(_fmt_row(label, str(B), em, f1, df1_str,
                                      ctx, prompt, comp_ms, total_ms))
    return "\n".join(lines)


def _build_aggregate_table(agg: dict) -> str:
    """Single table averaging EM/F1/etc. across all (generator, dataset) combos.

    Useful as the top-of-section overview.
    """
    lines = []
    header = f"{'Method':<7s}  {'Budget':>6s}  {'EM':>5s}  {'F1':>5s}  {'ΔF1':>5s}  {'Ctx toks':>9s}  {'Prompt toks':>11s}  {'Comp ms':>7s}  {'Total ms':>7s}"
    lines.append(header)
    lines.append("-" * len(header))

    # Aggregate raw F1 across all (model, dataset)
    raw_f1s = []
    for (model, dataset, label, budget), v in agg.items():
        if label == "Raw":
            raw_f1s.extend(v["f1"])
    raw_f1 = statistics.mean(raw_f1s) if raw_f1s else None

    for label in _METHOD_ORDER:
        if label == "Raw":
            ems, f1s, ctxs, prompts, comps, totals = [], [], [], [], [], []
            for (model, dataset, lbl, budget), v in agg.items():
                if lbl != "Raw":
                    continue
                ems.extend(v["em"]); f1s.extend(v["f1"])
                ctxs.extend(v["kept"]); prompts.extend(v["prompt"])
                comps.extend(v["comp_lat"]); totals.extend(v["total_lat"])
            if not ems:
                continue
            lines.append(_fmt_row(
                label, "top-5",
                statistics.mean(ems), statistics.mean(f1s), "–",
                statistics.mean(ctxs), statistics.mean(prompts),
                statistics.mean(comps) * 1000.0, statistics.mean(totals) * 1000.0,
            ))
        else:
            for B in _BUDGETS:
                ems, f1s, ctxs, prompts, comps, totals = [], [], [], [], [], []
                for (model, dataset, lbl, budget), v in agg.items():
                    if lbl == label and budget == B:
                        ems.extend(v["em"]); f1s.extend(v["f1"])
                        ctxs.extend(v["kept"]); prompts.extend(v["prompt"])
                        comps.extend(v["comp_lat"]); totals.extend(v["total_lat"])
                if not ems:
                    continue
                em = statistics.mean(ems); f1 = statistics.mean(f1s)
                df1 = (f1 - raw_f1) * 100.0 if raw_f1 else None
                df1_str = "–" if df1 is None else (("+" if df1 >= 0 else "") + f"{df1:.1f}")
                lines.append(_fmt_row(
                    label, str(B), em, f1, df1_str,
                    statistics.mean(ctxs), statistics.mean(prompts),
                    statistics.mean(comps) * 1000.0, statistics.mean(totals) * 1000.0,
                ))
    return "\n".join(lines)


def build_report(root: Path, section_title: str) -> str:
    """Produce a markdown snippet with one aggregate + 6 per-cell tables."""
    agg = _aggregate(root)
    out = []
    out.append(f"### Aggregate across all generators × datasets")
    out.append("")
    out.append("```")
    out.append(_build_aggregate_table(agg))
    out.append("```")
    out.append("")
    for full, short in _MODEL_ORDER:
        for ds, ds_label in _DATASET_LABEL.items():
            out.append(f"### {full} / {ds_label}")
            out.append("")
            out.append("```")
            out.append(_build_table(agg, short, ds))
            out.append("```")
            out.append("")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, help="Run output directory")
    parser.add_argument("--section-title", default="Results", help="Markdown section title")
    args = parser.parse_args()
    root = Path(args.output_dir)
    if not root.exists():
        print(f"missing: {root}", file=sys.stderr)
        return 2
    print(build_report(root, args.section_title))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
