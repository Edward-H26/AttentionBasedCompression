"""Per-example failure tracker with abort threshold."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class FailureRateExceeded(RuntimeError):
    pass


@dataclass
class FailureBucket:
    total_attempted: int = 0
    failures: list[dict[str, Any]] = field(default_factory=list)

    @property
    def rate(self) -> float:
        return len(self.failures) / max(1, self.total_attempted)


class FailureTracker:
    def __init__(self, threshold_fraction: float, attempted_floor: int) -> None:
        self.threshold_fraction = threshold_fraction
        self.attempted_floor = attempted_floor
        self.buckets: dict[tuple[str, str], FailureBucket] = {}

    def record_attempt(self, model_id: str, dataset: str) -> None:
        bucket = self.buckets.setdefault((model_id, dataset), FailureBucket())
        bucket.total_attempted += 1

    def record_failure(self, model_id: str, dataset: str, info: dict[str, Any]) -> None:
        bucket = self.buckets.setdefault((model_id, dataset), FailureBucket())
        bucket.failures.append(info)
        self._check(model_id, dataset, bucket)

    def _check(self, model_id: str, dataset: str, bucket: FailureBucket) -> None:
        if bucket.total_attempted < self.attempted_floor:
            return
        if bucket.rate > self.threshold_fraction:
            raise FailureRateExceeded(
                f"Failure rate {bucket.rate:.3f} exceeds threshold "
                f"{self.threshold_fraction:.3f} for ({model_id}, {dataset}). "
                f"Failures so far: {len(bucket.failures)} of {bucket.total_attempted}."
            )

    def summary(self) -> dict[str, dict[str, Any]]:
        return {
            f"{m}::{d}": {
                "total_attempted": b.total_attempted,
                "failures": len(b.failures),
                "rate": b.rate,
            }
            for (m, d), b in self.buckets.items()
        }
