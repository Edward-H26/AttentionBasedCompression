"""Latency measurement utilities: warmup + median-of-N timed runs with CUDA sync."""

from __future__ import annotations

import statistics
import time
from contextlib import contextmanager
from typing import Callable, TypeVar

import torch

T = TypeVar("T")


@contextmanager
def cuda_sync_timer(enabled: bool = True):
    if enabled and torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    elapsed_holder: dict[str, float] = {}
    try:
        yield elapsed_holder
    finally:
        if enabled and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_holder["seconds"] = time.perf_counter() - start


def timed_run(
    fn: Callable[[], T],
    warmup_runs: int,
    timed_runs: int,
    cuda_synchronize: bool = True,
    reduction: str = "median",
) -> tuple[T, float, dict[str, float]]:
    """Run fn warmup_runs+timed_runs times. Return (last_result, reduced_seconds, stats)."""
    last_result: T | None = None
    for _ in range(max(0, warmup_runs)):
        last_result = fn()
        if cuda_synchronize and torch.cuda.is_available():
            torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(max(1, timed_runs)):
        if cuda_synchronize and torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        last_result = fn()
        if cuda_synchronize and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        samples.append(elapsed)

    if reduction == "median":
        reduced = statistics.median(samples)
    elif reduction == "mean":
        reduced = sum(samples) / len(samples)
    elif reduction == "min":
        reduced = min(samples)
    else:
        raise ValueError(f"Unknown latency reduction: {reduction}")

    stats: dict[str, float] = {
        "samples_count": float(len(samples)),
        "min": min(samples),
        "max": max(samples),
        "mean": sum(samples) / len(samples),
        "median": statistics.median(samples),
    }
    if len(samples) >= 2:
        stats["iqr"] = statistics.quantiles(samples, n=4)[2] - statistics.quantiles(samples, n=4)[0]
    else:
        stats["iqr"] = 0.0

    if last_result is None:
        raise RuntimeError("timed_run produced no result.")
    return last_result, reduced, stats
