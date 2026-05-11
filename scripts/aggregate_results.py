"""Aggregate per-example results.jsonl into a per-(model, dataset, method, budget) summary."""

from __future__ import annotations

import argparse
import csv
import glob
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from compression.utils import iter_jsonl  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate compression-pipeline results.")
    parser.add_argument("--output-dir", required=True, help="Run output directory (contains <model>/<dataset>/results.jsonl).")
    parser.add_argument("--out-csv", default="aggregate.csv", help="Filename to write under --output-dir.")
    args = parser.parse_args()

    root = Path(args.output_dir)
    if not root.exists():
        raise SystemExit(f"output dir not found: {root}")

    agg = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(str(root / "*/*/results.jsonl"))):
        for r in iter_jsonl(path):
            key = (r["model_id"], r["dataset"], r["method"], r["budget"])
            agg[key]["em"].append(r["em"])
            agg[key]["f1"].append(r["f1"])
            agg[key]["orig"].append(r["original_doc_token_count"])
            agg[key]["kept"].append(r["compressed_doc_token_count"])
            agg[key]["full_prompt"].append(r["full_prompt_token_count"])
            agg[key]["scoring_lat"].append(r["scoring_latency_s"])
            agg[key]["compression_lat"].append(r["compression_latency_s"])
            agg[key]["generation_lat"].append(r["generation_latency_s"])
            agg[key]["total_lat"].append(r["total_latency_s"])

    out_path = root / args.out_csv
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "model", "dataset", "method", "budget",
            "n", "EM_mean", "F1_mean",
            "orig_doc_tokens_mean", "kept_doc_tokens_mean", "full_prompt_tokens_mean",
            "scoring_lat_mean_s", "compression_lat_mean_s", "generation_lat_mean_s", "total_lat_mean_s",
        ])
        rows: list[list] = []
        for key in sorted(agg.keys()):
            model, dataset, method, budget = key
            a = agg[key]
            n = len(a["em"])
            rows.append([
                model, dataset, method, budget, n,
                round(statistics.mean(a["em"]) * 100, 2),
                round(statistics.mean(a["f1"]) * 100, 2),
                round(statistics.mean(a["orig"]), 1),
                round(statistics.mean(a["kept"]), 1),
                round(statistics.mean(a["full_prompt"]), 1),
                round(statistics.mean(a["scoring_lat"]), 4),
                round(statistics.mean(a["compression_lat"]), 4),
                round(statistics.mean(a["generation_lat"]), 4),
                round(statistics.mean(a["total_lat"]), 4),
            ])
        for row in rows:
            w.writerow(row)

    print(f"wrote {len(rows)} rows -> {out_path}")
    print()
    cols = ["method", "B", "n", "EM%", "F1%", "kept", "prompt", "gen_s"]
    print(" | ".join(f"{c:>12}" if c == "method" else f"{c:>6}" for c in cols))
    print("-" * 80)
    for row in rows:
        model, dataset, method, budget, n, em, f1, orig, kept, full, slat, clat, glat, tlat = row
        if not (method == "attention_token_compression" or method.startswith("first_n_top_") or method.startswith("raw_top_")):
            continue
        short_model = model.split("/")[-1][:18]
        short_method = method[:12]
        print(f"{short_model:>12} {dataset:>14} | {short_method:>12} | {budget:>6} | {n:>6} | {em:>5.1f} | {f1:>5.1f} | {kept:>5.0f} | {full:>5.0f} | {glat:>5.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
