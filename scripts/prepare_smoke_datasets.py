"""Build small JSONL dataset files for smoke-testing the compression pipeline.

For each of (natural_questions, triviaqa, hotpotqa) we pull a handful of QA
examples from public HF datasets, then synthesize a top-K context list per
example by combining the gold passage with hard distractors drawn from other
examples in the same split. The output JSONL conforms to compression.benchmark_adapter.

This is for SMOKE TESTS / pipeline validation, not benchmark publication.
Real numbers require contexts produced by an actual retrieval+rerank pipeline.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def _truncate(text: str, max_chars: int = 1200) -> str:
    text = (text or "").strip().replace("\n\n", "\n")
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + " ..."
    return text


def _make_contexts(
    gold_title: str,
    gold_text: str,
    pool: list[tuple[str, str]],
    top_k: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """One gold context at a random rank + (top_k-1) distractors from pool."""
    distractors = rng.sample(pool, k=min(top_k - 1, len(pool)))
    insert_at = rng.randrange(top_k) if top_k > 1 else 0
    contexts: list[dict[str, Any]] = []
    di = 0
    for r in range(top_k):
        if r == insert_at:
            contexts.append({"id": f"doc_gold", "title": gold_title, "text": _truncate(gold_text), "rank": r + 1})
        else:
            t, x = distractors[di]
            di += 1
            contexts.append({"id": f"doc_{r}", "title": t, "text": _truncate(x), "rank": r + 1})
    return contexts


def build_natural_questions(out_path: Path, n: int, top_k: int, seed: int) -> int:
    """Build smoke NQ examples by RETRIEVING a real passage from the text-corpus
    that contains the gold answer string. Falls back to random pool sample only
    when no passage in the corpus contains the answer (rare; logged).

    The previous implementation set gold_text = answer, which made the gold
    "context" literally equal to the answer string ("yes", "1832", "Hardin
    County") — invalidating every measurement, since a model with world
    knowledge could answer without using the context at all.
    """
    from datasets import load_dataset
    rng = random.Random(seed)
    ds = load_dataset("rag-datasets/rag-mini-wikipedia", "question-answer", split="test")
    docs = load_dataset("rag-datasets/rag-mini-wikipedia", "text-corpus", split="passages")
    # full corpus, not just first 2000 — we need answer-containing passages
    pool: list[tuple[str, str]] = []
    for r in docs:
        title = str(r.get("source", "Wikipedia"))
        text = str(r["passage"])
        if text:
            pool.append((title, text))
    # build a lowercase reverse-index for fast answer→passage lookup
    pool_lc = [(t, x, x.lower()) for t, x in pool]

    rows: list[dict[str, Any]] = []
    chosen = ds.select(range(min(n * 3, len(ds))))  # oversample, skip examples we can't ground
    fallback_count = 0
    skipped = 0
    for i, ex in enumerate(chosen):
        if len(rows) >= n:
            break
        question = ex["question"]
        answer = str(ex["answer"]) if ex.get("answer") is not None else ""
        if not answer:
            skipped += 1
            continue
        ans_lc = answer.lower().strip()
        # find a passage that contains the answer literally; for short yes/no answers
        # require token-boundary match to avoid spurious hits like "yes" inside "yesterday"
        if len(ans_lc) <= 4:
            import re as _re
            pat = _re.compile(r"\b" + _re.escape(ans_lc) + r"\b", _re.IGNORECASE)
            cands = [(t, x) for (t, x, _) in pool_lc if pat.search(x)]
        else:
            cands = [(t, x) for (t, x, xlc) in pool_lc if ans_lc in xlc]
        if cands:
            gold_title, gold_text = rng.choice(cands)
        else:
            # Rare: no corpus passage contains the gold answer — skip this example
            # rather than fall back to the buggy "gold_text=answer" behavior.
            skipped += 1
            continue
        # distractors: random pool entries that do NOT contain the gold answer
        if len(ans_lc) <= 4:
            import re as _re
            pat = _re.compile(r"\b" + _re.escape(ans_lc) + r"\b", _re.IGNORECASE)
            non_gold = [(t, x) for (t, x) in pool if not pat.search(x)]
        else:
            non_gold = [(t, x) for (t, x) in pool if ans_lc not in x.lower()]
        contexts = _make_contexts(gold_title, gold_text, non_gold, top_k, rng)
        rows.append({
            "id": f"nq_{len(rows)}",
            "question": question,
            "answers": [answer],
            "contexts": contexts,
        })
    if skipped:
        print(f"  [NQ] skipped {skipped} examples lacking an answer-containing corpus passage", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def build_triviaqa(out_path: Path, n: int, top_k: int, seed: int) -> int:
    from datasets import load_dataset
    rng = random.Random(seed)
    ds = load_dataset("trivia_qa", "rc.web.nocontext", split="validation")
    pool: list[tuple[str, str]] = []
    chosen = ds.shuffle(seed=seed).select(range(min(n * 5, len(ds))))
    rows: list[dict[str, Any]] = []
    for i, ex in enumerate(chosen):
        title = (ex.get("entity_pages", {}).get("title") or ["?"])[0] if isinstance(ex.get("entity_pages"), dict) else "?"
        wiki_text = ""
        if isinstance(ex.get("entity_pages"), dict):
            wpages = ex["entity_pages"].get("wiki_context") or []
            if wpages:
                wiki_text = wpages[0]
        if not wiki_text:
            web = ex.get("search_results", {})
            if isinstance(web, dict):
                texts = web.get("search_context") or web.get("description") or []
                if texts:
                    wiki_text = texts[0]
        if not wiki_text:
            continue
        pool.append((title, wiki_text))
        if len([r for r in rows]) >= n:
            continue
    rng.shuffle(pool)
    rows = []
    for i, ex in enumerate(chosen):
        if len(rows) >= n:
            break
        question = ex["question"]
        answers_field = ex.get("answer", {}) or {}
        answers = list(answers_field.get("aliases") or []) or [str(answers_field.get("value") or "")]
        title = (ex.get("entity_pages", {}).get("title") or ["?"])[0] if isinstance(ex.get("entity_pages"), dict) else "?"
        gold_text = ""
        if isinstance(ex.get("entity_pages"), dict):
            wpages = ex["entity_pages"].get("wiki_context") or []
            if wpages:
                gold_text = wpages[0]
        if not gold_text:
            web = ex.get("search_results", {})
            if isinstance(web, dict):
                texts = web.get("search_context") or web.get("description") or []
                if texts:
                    gold_text = texts[0]
        if not gold_text:
            continue
        contexts = _make_contexts(title or "?", gold_text, pool, top_k, rng)
        rows.append({
            "id": f"tqa_{i}",
            "question": question,
            "answers": [a for a in answers if a],
            "contexts": contexts,
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def build_hotpotqa(out_path: Path, n: int, top_k: int, seed: int) -> int:
    from datasets import load_dataset
    rng = random.Random(seed)
    ds = load_dataset("hotpot_qa", "distractor", split="validation", trust_remote_code=True)
    chosen = ds.select(range(min(n * 3, len(ds))))
    pool: list[tuple[str, str]] = []
    for ex in chosen:
        ctx = ex.get("context", {}) or {}
        titles = ctx.get("title") or []
        sentences = ctx.get("sentences") or []
        for t, s in zip(titles, sentences):
            txt = " ".join(s) if isinstance(s, list) else str(s)
            if txt:
                pool.append((str(t), txt))
    rng.shuffle(pool)
    rows: list[dict[str, Any]] = []
    for i, ex in enumerate(chosen):
        if len(rows) >= n:
            break
        question = ex["question"]
        ans = ex.get("answer", "")
        ctx = ex.get("context", {}) or {}
        titles = ctx.get("title") or []
        sentences = ctx.get("sentences") or []
        sup_titles = set((ex.get("supporting_facts", {}) or {}).get("title") or [])
        gold_paragraphs = []
        for t, s in zip(titles, sentences):
            if t in sup_titles:
                txt = " ".join(s) if isinstance(s, list) else str(s)
                if txt:
                    gold_paragraphs.append((t, txt))
        if not gold_paragraphs:
            continue
        contexts: list[dict[str, Any]] = []
        for r, (t, txt) in enumerate(gold_paragraphs[:2]):
            contexts.append({"id": f"doc_gold_{r}", "title": t, "text": _truncate(txt), "rank": r + 1})
        for r in range(len(contexts), top_k):
            t, txt = pool[(i * 7 + r) % len(pool)]
            contexts.append({"id": f"doc_{r}", "title": t, "text": _truncate(txt), "rank": r + 1})
        rows.append({
            "id": f"hpqa_{i}",
            "question": question,
            "answers": [ans] if ans else [],
            "contexts": contexts,
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build smoke-test JSONL datasets.")
    parser.add_argument("--out-dir", default="data/smoke", help="Output directory.")
    parser.add_argument("--n", type=int, default=10, help="Examples per dataset.")
    parser.add_argument("--top-k", type=int, default=5, help="Contexts per example.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--datasets", nargs="+", default=["natural_questions", "triviaqa", "hotpotqa"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, int] = {}
    for ds in args.datasets:
        out_path = out_dir / f"{ds}.jsonl"
        if ds == "natural_questions":
            n = build_natural_questions(out_path, args.n, args.top_k, args.seed)
        elif ds == "triviaqa":
            n = build_triviaqa(out_path, args.n, args.top_k, args.seed)
        elif ds == "hotpotqa":
            n = build_hotpotqa(out_path, args.n, args.top_k, args.seed)
        else:
            print(f"skip unknown dataset: {ds}")
            continue
        summary[ds] = n
        print(f"wrote {n} examples -> {out_path}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
