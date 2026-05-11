"""Diagnose where the attention compression method helped, hurt, or was neutral.

Reads `results.jsonl` from a run dir + the source dataset JSONL, then reports:

1. Per (model, dataset, budget): attention vs raw_top_k EM/F1 deltas, and a
   per-example "verdict" (helpful / harmful / neutral) you can drill into.
2. For each HARMFUL example, whether the gold answer span was actually present
   in the compressed prompt — distinguishing "scorer dropped the answer" (a
   real method failure) from "model can't read it even with the answer there"
   (a generator failure).

Use this after each experiment to pick the next refinement: if "harmful by
dropped answer" dominates, tune the scoring policy; if "harmful with answer
preserved" dominates, the issue is the prompt or generator, not the method.

Run:
    python scripts/diagnose_attention.py --output-dir outputs/v50_self_attention --data-dir data/v20_topk5
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from compression.utils import read_jsonl as _load_jsonl  # noqa: E402


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.strip()


def _answer_present_in_text(answer: str, text: str) -> bool:
    if not answer:
        return False
    a = _normalize(answer)
    t = _normalize(text)
    if not a:
        return False
    # short answer: token-boundary; longer: substring
    if len(a) <= 4:
        return bool(re.search(r"\b" + re.escape(a) + r"\b", t))
    return a in t


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("--data-dir", required=True, help="Where source JSONL with .contexts lives")
    p.add_argument("--budget", type=int, default=256)
    args = p.parse_args()

    out_root = Path(args.output_dir)
    data_root = Path(args.data_dir)

    # Index source examples by (dataset, example_id) for "answer present" checks
    src: dict[tuple[str, str], dict[str, Any]] = {}
    for jp in data_root.glob("*.jsonl"):
        ds = jp.stem
        for r in _load_jsonl(jp):
            src[(ds, r["id"])] = r

    # Aggregate per (model, dataset)
    counts: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    print(f"Diagnosis at budget={args.budget}\n")
    for results_path in sorted(out_root.glob("*/*/results.jsonl")):
        rows = _load_jsonl(results_path)
        # group by example_id
        by_ex: dict[str, dict[str, dict]] = defaultdict(dict)
        for r in rows:
            method = r["method"]
            if method == "attention_token_compression" and r["budget"] == args.budget:
                by_ex[r["example_id"]]["attn"] = r
            elif method.startswith("raw_top_"):
                by_ex[r["example_id"]]["raw"] = r
            elif method.startswith("first_n_top_") and r["budget"] == args.budget:
                by_ex[r["example_id"]]["first_n"] = r

        if not by_ex:
            continue

        model = results_path.parent.parent.name.replace("__", "/")
        dataset = results_path.parent.name
        key = (model, dataset)

        print(f"=== {model} / {dataset} ===")
        helpful = harmful = neutral = drop_ans = kept_ans_still_wrong = 0
        helpful_examples: list[str] = []
        harmful_examples: list[str] = []
        for ex_id, methods in by_ex.items():
            a = methods.get("attn")
            r = methods.get("raw")
            if not (a and r):
                continue
            a_em = float(a["em"])
            r_em = float(r["em"])
            if a_em > r_em:
                helpful += 1
                helpful_examples.append(ex_id)
            elif a_em < r_em:
                harmful += 1
                harmful_examples.append(ex_id)
                # check if compressed prompt still contains the gold span
                src_row = src.get((dataset, ex_id), {})
                gold_answers = src_row.get("answers", []) or []
                comp_text = a.get("compressed_prompt") or ""
                if any(_answer_present_in_text(ans, comp_text) for ans in gold_answers):
                    kept_ans_still_wrong += 1
                else:
                    drop_ans += 1
            else:
                neutral += 1
        n = helpful + harmful + neutral
        counts[key]["helpful"] = helpful
        counts[key]["harmful"] = harmful
        counts[key]["neutral"] = neutral
        counts[key]["harmful_dropped_gold"] = drop_ans
        counts[key]["harmful_kept_gold_still_wrong"] = kept_ans_still_wrong
        counts[key]["n"] = n
        if n:
            print(f"  n={n:>3} | helpful={helpful:>2} ({helpful/n:.0%}) | "
                  f"harmful={harmful:>2} ({harmful/n:.0%}) | neutral={neutral:>2}")
            if harmful:
                print(f"  └ harmful breakdown: dropped_gold={drop_ans}, "
                      f"kept_gold_still_wrong={kept_ans_still_wrong}")
            if helpful_examples:
                print(f"  helpful examples: {helpful_examples[:5]}")
            if harmful_examples:
                print(f"  harmful examples: {harmful_examples[:5]}")
        print()

    # Recommend next refinement based on the dominant failure mode
    total = defaultdict(int)
    for k, v in counts.items():
        for kk, vv in v.items():
            total[kk] += vv
    if total["n"]:
        print(f"\nGLOBAL: helpful={total['helpful']}/{total['n']} "
              f"({total['helpful']/total['n']:.0%}), "
              f"harmful={total['harmful']}/{total['n']} "
              f"({total['harmful']/total['n']:.0%})")
        if total["harmful"]:
            d = total["harmful_dropped_gold"]
            k = total["harmful_kept_gold_still_wrong"]
            if d > k:
                print(f"\nRECOMMEND: scorer is dropping the gold span in {d}/{total['harmful']} "
                      f"of harmful cases. Consider: lower chunk_max_fraction_of_budget, "
                      f"higher chunk_top_k_fraction, or weaker sink-exclusion.")
            else:
                print(f"\nRECOMMEND: scorer keeps the gold span in {k}/{total['harmful']} "
                      f"of harmful cases — generator misreads even with answer present. "
                      f"Consider: tighter prompt, max_new_tokens floor, or a different generator.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
