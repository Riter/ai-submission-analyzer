"""Faults exercise the same durable executor used by the HTTP service."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import subprocess
import sys
from dataclasses import replace

import pytest

from submission_analyzer.analysis.executor import AnalysisExecutor, JobStatus
from submission_analyzer.analysis.registry import AnalyzerRegistry, default_registry
from submission_analyzer.analysis.reliability import RetryPolicy
from submission_analyzer.analysis.service import AnalysisService
from submission_analyzer.analyzers import build_report
from submission_analyzer.analyzers.pair_review import BASELINE_ID, MODEL_ID
from submission_analyzer.core.config import ProcessingConfig
from submission_analyzer.core.errors import ModelCompatibilityError, ModelUnavailableError
from submission_analyzer.core.reports import Evidence, EvidenceSource
from submission_analyzer.ingestion.validation import validate_record
from submission_analyzer.storage.sqlite import SQLiteStore


def service(store, assignment, failure=None):
    if failure is None:
        registry = default_registry()
        ids = ("length",)
    else:
        registry = AnalyzerRegistry()
        ids = (MODEL_ID, BASELINE_ID)

        class Analyzer:
            analyzer_version = "test-1"

            def __init__(self, analyzer_id):
                self.analyzer_id = analyzer_id

            def analyze(self, submission, context):
                if self.analyzer_id == MODEL_ID:
                    return failure(self, submission, context)
                return build_report(self, submission, context, review_required=False)

        for name in ids:
            registry.register(name, lambda _, name=name: Analyzer(name))
    return AnalysisService(registry, ProcessingConfig(analyzers=ids), {assignment.assignment_id: assignment}, store)


@pytest.mark.parametrize(("first_error", "failures", "expected", "calls"), [
    ("unavailable", 1, MODEL_ID, 2),
    ("unavailable", 4, BASELINE_ID, 3),
    ("bad_json", 1, BASELINE_ID, 1),
    ("evidence", 1, BASELINE_ID, 1),
    ("input_too_long", 1, "manual_review", 1),
    ("feature_schema_mismatch", 1, BASELINE_ID, 1),
    ("stale_artifact", 1, BASELINE_ID, 1),
])
def test_retry_and_fallback(tmp_path, assignment, make_record, caplog, first_error, failures, expected, calls):
    count = 0

    def failure(analyzer, submission, context):
        nonlocal count
        count += 1
        if count <= failures:
            if first_error == "unavailable":
                raise ModelUnavailableError("secret-from-exception")
            if first_error == "bad_json":
                from submission_analyzer.analyzers.model_stub import JsonFeedbackFormatter, RubricInputPreparer

                JsonFeedbackFormatter().format("{secret-from-exception", RubricInputPreparer().prepare(submission, context))
            if first_error == "evidence":
                return build_report(analyzer, submission, context, evidence=(
                    Evidence(EvidenceSource.CODE, 1, 9999, "secret-from-exception"),
                ))
            raise ModelCompatibilityError(first_error)
        return build_report(analyzer, submission, context, review_required=False)

    store = SQLiteStore(tmp_path / "api.db")
    submission = validate_record(make_record(text="private marker for source text"))
    store.add(submission)
    caplog.set_level(logging.INFO, logger="submission_analyzer.jobs")

    async def scenario():
        engine = AnalysisExecutor(service(store, assignment, failure), store=store, retry_policy=RetryPolicy(3, 0))
        try:
            first = engine.submit(submission, MODEL_ID, principal="student", request_key="secret-token-marker")
            finished = await asyncio.wait_for(engine.wait(first.job_id), 5)
            assert engine.submit(submission, MODEL_ID, principal="student", request_key="secret-token-marker") == finished
            assert finished.status is JobStatus.SUCCEEDED
            report = engine.report(first.job_id)
            assert report.analyzer_id == expected
            if expected != MODEL_ID:
                assert report.processing_error
                assert report.mlflow_run_url is None
            assert report.review_required == (expected == "manual_review")
        finally:
            await engine.shutdown()

    asyncio.run(scenario())
    assert count == calls
    events = [json.loads(record.message) for record in caplog.records if record.name == "submission_analyzer.jobs"]
    assert len({event["correlation_id"] for event in events}) == 1
    assert all(event["duration_ms"] >= 0 and event["analyzer_version"] == "test-1" for event in events)
    assert "private marker" not in caplog.text and "secret-" not in caplog.text
    assert store.diagnostics()["retries"] == calls - 1


def test_cancel_deferred_retry(tmp_path, assignment, make_record):
    from datetime import UTC, datetime, timedelta

    now = datetime(2026, 12, 5, tzinfo=UTC)
    assert RetryPolicy().next_run(2, now=now, jitter=1) == now + timedelta(seconds=0.625)
    store = SQLiteStore(tmp_path / "api.db")
    submission = validate_record(make_record())
    store.add(submission)
    deferred = asyncio.Event()

    class ObservedStore(SQLiteStore):
        def transition(self, before, after, *args, **kwargs):
            result = super().transition(before, after, *args, **kwargs)
            if after.available_at:
                deferred.set()
            return result

    store = ObservedStore(store.path)

    def unavailable(*_):
        raise ModelUnavailableError("unavailable")

    async def scenario():
        executor = AnalysisExecutor(service(store, assignment, unavailable), store=store,
                                    retry_policy=RetryPolicy(), clock=lambda: now, jitter=lambda: 1)
        try:
            job = executor.submit(submission, MODEL_ID)
            await asyncio.wait_for(deferred.wait(), 5)
            assert executor.get(job.job_id).available_at == now + timedelta(seconds=0.3125)
            assert executor.cancel(job.job_id).status is JobStatus.CANCELLED
            assert (await executor.wait(job.job_id)).execution_attempt_no == 1
            assert executor.report(job.job_id) is None
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


_CRASH = """
import asyncio, os, sys
from pathlib import Path
from submission_analyzer.analysis.executor import AnalysisExecutor
from submission_analyzer.analysis.registry import default_registry
from submission_analyzer.analysis.reliability import RetryPolicy
from submission_analyzer.analysis.service import AnalysisService
from submission_analyzer.core.config import ProcessingConfig
from submission_analyzer.core.models import Assignment
from submission_analyzer.storage.sqlite import SQLiteStore

class CrashStore(SQLiteStore):
    def transition(self, before, after, report=None, **kwargs):
        if report is not None and sys.argv[2] == 'before':
            os._exit(71)
        result = super().transition(before, after, report, **kwargs)
        if report is not None:
            os._exit(72)
        return result

async def main():
    store = CrashStore(Path(sys.argv[1]))
    (submission,) = store
    id = submission.assignment_id
    svc = AnalysisService(default_registry(), ProcessingConfig(analyzers=('length',)),
                          {id: Assignment(id, '', (), '')}, store)
    executor = AnalysisExecutor(svc, store=store, retry_policy=RetryPolicy(3, 0))
    job = executor.submit(submission, 'length', principal='student', request_key='same')
    await asyncio.wait_for(executor.wait(job.job_id), 8)

asyncio.run(main())
"""


@pytest.mark.parametrize(("window", "exitcode", "executions"), [("before", 71, 2), ("after", 72, 1)])
def test_process_crash_and_idempotent_commit(tmp_path, assignment, make_record, window, exitcode, executions):
    store = SQLiteStore(tmp_path / "api.db")
    submission = validate_record(make_record())
    store.add(submission)
    child = subprocess.run([sys.executable, "-c", _CRASH, str(store.path), window], timeout=12)
    assert child.returncode == exitcode
    with sqlite3.connect(store.path) as db:
        (job_id,) = db.execute("SELECT job_id FROM jobs").fetchone()
    reopened = SQLiteStore(store.path)

    async def scenario():
        executor = AnalysisExecutor(service(reopened, assignment), store=reopened, retry_policy=RetryPolicy(3, 0))
        try:
            same = executor.submit(submission, "length", principal="student", request_key="same")
            assert same.job_id == job_id
            finished = await asyncio.wait_for(executor.wait(job_id), 5)
            assert finished.status is JobStatus.SUCCEEDED
            assert finished.execution_attempt_no == executions
            report = reopened.report(job_id)
            assert reopened.transition(replace(finished, status=JobStatus.RUNNING), finished, report) == finished
            assert reopened.report(job_id) == report
        finally:
            await executor.shutdown()

    asyncio.run(scenario())
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM reports").fetchone()[0] == 1
        statuses = [row[0] for row in db.execute("SELECT status FROM executions ORDER BY execution_no")]
        assert statuses == (["failed", "succeeded"] if window == "before" else ["succeeded"])


def test_migrate_lab3_database(tmp_path, assignment, make_record):
    from submission_analyzer.storage.sqlite import _SCHEMA

    path = tmp_path / "legacy.db"
    submission = validate_record(make_record())
    with sqlite3.connect(path) as db:
        db.executescript(_SCHEMA)
        SQLiteStore._insert_submission(db, submission)
        db.execute("""INSERT INTO jobs VALUES
                   ('old', ?, ?, 'length', 'original', 2, 'running', ?, ?, NULL, NULL, 'student', 'legacy-key')""",
                   (submission.submission_id, submission.content_hash, submission.submitted_at.isoformat(),
                    submission.submitted_at.isoformat()))
    store = SQLiteStore(path)
    job = store.job("old")
    assert (job.attempt_no, job.execution_attempt_no, job.correlation_id) == (2, 1, "old")
    assert store.get(submission.submission_id) == submission
    assert SQLiteStore(path).job("old") == job
