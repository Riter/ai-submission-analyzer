"""Measure durable retry and fallback on the synthetic executor workload."""

from __future__ import annotations

import asyncio
import json
import platform
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmark_executor import make_corpus

from submission_analyzer.analysis.executor import AnalysisExecutor, JobStatus
from submission_analyzer.analysis.registry import AnalyzerRegistry
from submission_analyzer.analysis.reliability import RetryPolicy
from submission_analyzer.analysis.service import AnalysisService
from submission_analyzer.analyzers import build_report
from submission_analyzer.analyzers.pair_review import BASELINE_ID, MODEL_ID
from submission_analyzer.core.config import ProcessingConfig
from submission_analyzer.core.errors import ModelOutputError, ModelUnavailableError
from submission_analyzer.storage.sqlite import SQLiteStore


async def measure(path: Path, workload: str) -> tuple[float, int, int]:
    assignment, submissions = make_corpus(42)
    store = SQLiteStore(path)
    for submission in submissions:
        store.add(submission)
    seen = set()

    class Analyzer:
        analyzer_version = "benchmark-1"

        def __init__(self, analyzer_id):
            self.analyzer_id = analyzer_id

        def analyze(self, submission, context):
            if self.analyzer_id == MODEL_ID:
                if workload == "fallback":
                    raise ModelOutputError("simulated permanent failure")
                if submission.submission_id not in seen:
                    seen.add(submission.submission_id)
                    raise ModelUnavailableError("simulated transient failure")
            return build_report(self, submission, context, review_required=False)

    registry = AnalyzerRegistry()
    ids = (BASELINE_ID, MODEL_ID)
    for identifier in ids:
        registry.register(identifier, lambda _, identifier=identifier: Analyzer(identifier))
    service = AnalysisService(registry, ProcessingConfig(analyzers=ids), {assignment.assignment_id: assignment}, store)
    executor = AnalysisExecutor(service, store=store, retry_policy=RetryPolicy(), jitter=lambda: 0.5)
    try:
        started = perf_counter()
        jobs = [executor.submit(submission, MODEL_ID) for submission in submissions]
        outcomes = await asyncio.gather(*(executor.wait(job.job_id) for job in jobs))
        return (
            perf_counter() - started, sum(job.execution_attempt_no for job in outcomes),
            sum(job.status is not JobStatus.SUCCEEDED for job in outcomes),
        )
    finally:
        await executor.shutdown()


async def main() -> None:
    with TemporaryDirectory() as directory:
        results = {}
        for workload in ("retry", "fallback"):
            runs = [await measure(Path(directory) / f"{workload}-{i}.db", workload) for i in range(3)]
            results[workload] = {
                "median_seconds": round(median(seconds for seconds, _, _ in runs), 6),
                "executions": [executions for _, executions, _ in runs],
                "failed_jobs": [failures for _, _, failures in runs],
            }
        print(json.dumps({
            "python": platform.python_version(), "platform": platform.platform(),
            "seed": 42, "jobs_per_run": 20, "repeats": 3, "jitter_sample": 0.5,
            "results": results,
        }, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
