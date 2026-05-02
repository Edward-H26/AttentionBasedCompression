"""Adapter to convert benchmark-repo example schemas into our RAGExample type.

The upstream benchmark repo at https://github.com/mtuann/rag-compression-benchmark
has its own schema. Codex must inspect the local clone before edits and adapt this
adapter to the actual fields. This module provides a permissive default that handles
common shapes (dict-with-question/contexts, HF datasets row, JSONL row).
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from compression.data_types import Context, RAGExample


def _coerce_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value
    return str(value)


def _extract_contexts(raw: Any, top_k: int) -> list[Context]:
    contexts: list[Context] = []
    if raw is None:
        return contexts
    if isinstance(raw, dict) and "title" in raw and "text" in raw:
        titles = raw.get("title") or []
        texts = raw.get("text") or []
        for i, (t, x) in enumerate(zip(titles, texts)):
            contexts.append(Context(
                context_id=f"doc_{i}",
                title=_coerce_str(t),
                text=_coerce_str(x),
                rank=i + 1,
            ))
    elif isinstance(raw, list):
        for i, item in enumerate(raw):
            if isinstance(item, dict):
                contexts.append(Context(
                    context_id=str(item.get("id", item.get("context_id", f"doc_{i}"))),
                    title=_coerce_str(item.get("title")) or None,
                    text=_coerce_str(item.get("text") or item.get("passage") or item.get("context") or ""),
                    rank=int(item.get("rank", i + 1)),
                    rerank_score=float(item["rerank_score"]) if "rerank_score" in item else None,
                    metadata={k: v for k, v in item.items() if k not in {
                        "id", "context_id", "title", "text", "passage", "context", "rank", "rerank_score"
                    }},
                ))
            elif isinstance(item, str):
                contexts.append(Context(
                    context_id=f"doc_{i}",
                    title=None,
                    text=item,
                    rank=i + 1,
                ))
    return contexts[:top_k]


def adapt_example(raw: dict[str, Any], top_k: int = 10) -> RAGExample:
    example_id = _coerce_str(
        raw.get("id")
        or raw.get("example_id")
        or raw.get("question_id")
        or raw.get("qid"),
        default="",
    )
    if not example_id:
        example_id = _coerce_str(raw.get("question", ""))[:64]

    question = _coerce_str(raw.get("question") or raw.get("query") or "")

    answers_raw = raw.get("answers") or raw.get("answer") or raw.get("gold_answers") or []
    if isinstance(answers_raw, str):
        answers = [answers_raw]
    elif isinstance(answers_raw, dict):
        answers = list(answers_raw.get("text", []) or [])
    else:
        answers = [_coerce_str(a) for a in answers_raw]

    contexts_raw = (
        raw.get("contexts")
        or raw.get("documents")
        or raw.get("passages")
        or raw.get("retrieved")
        or raw.get("ctxs")
    )
    contexts = _extract_contexts(contexts_raw, top_k=top_k)

    metadata = {
        k: v for k, v in raw.items()
        if k not in {
            "id", "example_id", "question_id", "qid",
            "question", "query",
            "answers", "answer", "gold_answers",
            "contexts", "documents", "passages", "retrieved", "ctxs",
        }
    }

    return RAGExample(
        example_id=example_id,
        question=question,
        contexts=contexts,
        answers=answers,
        metadata=metadata,
    )


def adapt_iterable(rows: Iterable[dict[str, Any]], top_k: int = 10) -> list[RAGExample]:
    return [adapt_example(r, top_k=top_k) for r in rows]
