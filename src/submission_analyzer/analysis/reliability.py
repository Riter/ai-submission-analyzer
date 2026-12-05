"""Retry policy and structured operational events."""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

TRANSIENT_ERRORS = frozenset({"model_unavailable", "model_timeout", "job_timeout", "interrupted"})
_LOG = logging.getLogger("submission_analyzer.jobs")


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    backoff_seconds: float = 0.25

    def __post_init__(self) -> None:
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 20:
            raise ValueError("max_attempts must be between 1 and 20")
        if not math.isfinite(self.backoff_seconds) or self.backoff_seconds < 0:
            raise ValueError("backoff_seconds must be finite and nonnegative")

    def next_run(
        self, execution_no: int, *, now: datetime, jitter: float,
    ) -> datetime:
        delay = self.backoff_seconds * 2 ** max(0, execution_no - 1)
        return now + timedelta(seconds=delay * (1 + 0.25 * jitter))


def utc_now() -> datetime:
    return datetime.now(UTC)


def random_jitter() -> float:
    return random.random()


def log_execution(
    *, correlation_id: str, job_id: str, attempt_no: int, status: str,
    started_at: datetime, now: datetime, error_code: str | None, analyzer_version: str,
) -> None:
    _LOG.info(json.dumps({
        "correlation_id": correlation_id, "job_id": job_id, "attempt_no": attempt_no,
        "status": status, "duration_ms": round(max(0, (now - started_at).total_seconds() * 1000), 3),
        "error_code": error_code, "analyzer_version": analyzer_version,
    }))
