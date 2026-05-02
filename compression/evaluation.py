"""SQuAD-style EM/F1 normalization and aggregation."""

from __future__ import annotations

import re
import string
from collections import Counter

ARTICLES = {"a", "an", "the"}


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    tokens = text.split()
    tokens = [t for t in tokens if t not in ARTICLES]
    return " ".join(tokens).strip()


def exact_match_score(prediction: str, gold: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(gold) else 0.0


def f1_score(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def best_em_f1(prediction: str, golds: list[str]) -> tuple[float, float]:
    if not golds:
        return 0.0, 0.0
    best_em = max(exact_match_score(prediction, g) for g in golds)
    best_f1 = max(f1_score(prediction, g) for g in golds)
    return best_em, best_f1
