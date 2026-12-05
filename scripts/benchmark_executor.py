"""Compare one and three workers for local CPU analysis and a delayed model."""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import random
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from submission_analyzer.analysis.executor import AnalysisExecutor, ExecutionSettings, JobStatus
from submission_analyzer.analysis.registry import AnalyzerRegistry, default_registry
from submission_analyzer.analysis.service import AnalysisService
from submission_analyzer.analyzers.model_stub import ModelInput, ModelStubAnalyzer, StubModelClient
from submission_analyzer.core.config import ProcessingConfig
from submission_analyzer.core.models import Assignment, Submission
from submission_analyzer.ingestion.validation import validate_record
from submission_analyzer.storage.repository import InMemorySubmissionRepository
from submission_analyzer.storage.sqlite import SQLiteStore

JOB_COUNT = 20
LINES_PER_SUBMISSION = 40
MODEL_DELAY_SECONDS = 0.025


class DelayedModel(StubModelClient):
    def complete(self, model_input: ModelInput) -> str:
        sleep(MODEL_DELAY_SECONDS)
        return super().complete(model_input)


def make_corpus(seed: int) -> tuple[Assignment, tuple[Submission, ...]]:
    rng = random.Random(seed)
    assignment = Assignment("benchmark", "Synthetic workload", ("Use Python",), "")
    submissions = []
    for index in range(JOB_COUNT):
        lines = [f"value_{i} = {rng.choice(('sum', 'abs', 'max'))}(({i}, {index}))"
                 for i in range(LINES_PER_SUBMISSION)]
        submissions.append(validate_record({
            "submission_id": f"submission-{index}",
            "assignment_id": assignment.assignment_id,
            "student_id": f"student-{index}",
            "submitted_at": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
            "text": "Synthetic benchmark sample",
            "code": "\n".join(lines),
            "ai_declaration": {"used": False, "tools": [], "description": ""},
        }))
    return assignment, tuple(submissions)


async def run_batch(
    assignment: Assignment, submissions: tuple[Submission, ...], workload: str, limit: int, database: Path | None = None,
) -> tuple[float, int]:
    store = SQLiteStore(database) if database is not None else None
    repository = store if store is not None else InMemorySubmissionRepository()
    for submission in submissions:
        repository.add(submission)
    registry = default_registry()
    if workload == "delayed_model":
        registry = AnalyzerRegistry()
        registry.register("model_stub", lambda config: ModelStubAnalyzer(config, client=DelayedModel()))
        analyzer_id = "model_stub"
    else:
        analyzer_id = "token_similarity"
    service = AnalysisService(
        registry, ProcessingConfig(analyzers=(analyzer_id,)), {assignment.assignment_id: assignment}, repository
    )
    executor = AnalysisExecutor(service, ExecutionSettings(concurrency_limit=limit), store=store)
    try:
        start = perf_counter()
        jobs = [executor.submit(submission, analyzer_id) for submission in submissions]
        results = await asyncio.gather(*(executor.wait(job.job_id) for job in jobs))
        return perf_counter() - start, sum(job.status is not JobStatus.SUCCEEDED for job in results)
    finally:
        await executor.shutdown()


async def measure(seed: int, repeats: int, database_dir: Path | None = None) -> dict:
    assignment, submissions = make_corpus(seed)
    measurements = []
    for workload in ("delayed_model", "local_similarity"):
        for limit in (1, 3):
            runs = [
                await run_batch(
                    assignment, submissions, workload, limit,
                    database_dir / f"{workload}-{limit}-{i}.sqlite3" if database_dir else None,
                )
                for i in range(repeats)
            ]
            measurements.append({
                "workload": workload,
                "concurrency_limit": limit,
                "median_wall_seconds": round(median(seconds for seconds, _ in runs), 6),
                "median_jobs_per_second": round(median(JOB_COUNT / seconds for seconds, _ in runs), 3),
                "errors_per_run": [errors for _, errors in runs],
            })
    return {
        "storage": "sqlite" if database_dir else "memory",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed": seed,
        "repeats": repeats,
        "jobs": JOB_COUNT,
        "lines_per_submission": LINES_PER_SUBMISSION,
        "model_delay_seconds": MODEL_DELAY_SECONDS,
        "model_concurrency_limit": ExecutionSettings().model_concurrency_limit,
        "model_batch_size": ExecutionSettings().model_batch_size,
        "results": measurements,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sqlite", action="store_true", help="persist jobs and reports during the measurement")
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("--repeats must be at least 3")
    with TemporaryDirectory() as temporary:
        result = asyncio.run(measure(args.seed, args.repeats, Path(temporary) if args.sqlite else None))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
