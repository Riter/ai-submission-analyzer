"""HTTP and persistence acceptance tests for lab 3."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from threading import Event
from uuid import uuid4

from fastapi.testclient import TestClient

from submission_analyzer.analysis.executor import AnalysisExecutor, AnalysisJob, ExecutionSettings, JobStatus
from submission_analyzer.analysis.registry import AnalyzerRegistry, default_registry
from submission_analyzer.analysis.service import AnalysisService
from submission_analyzer.analyzers import build_report
from submission_analyzer.analyzers.pair_review import BASELINE_ID, MODEL_ID
from submission_analyzer.api import APISettings, create_app
from submission_analyzer.core.config import ProcessingConfig
from submission_analyzer.ingestion.validation import validate_record
from submission_analyzer.storage.repository import InMemorySubmissionRepository
from submission_analyzer.storage.sqlite import SQLiteStore

import pytest


@pytest.fixture
def settings(tmp_path, assignment, make_record):
    credentials = tmp_path / "auth.json"
    student = make_record()["student_id"]
    credentials.write_text(json.dumps({
        "student-token": {"role": "student", "id": student},
        "other-token": {"role": "student", "id": "second"},
        "teacher-token": {"role": "teacher", "id": "teacher", "assignment_ids": [assignment.assignment_id]},
        "wrong-teacher-token": {"role": "teacher", "id": "wrong", "assignment_ids": ["another"]},
    }))
    return APISettings(tmp_path / "api.sqlite3", credentials)


def headers(token="student-token", key=None):
    result = {"Authorization": f"Bearer {token}"}
    if key is not None:
        result["Idempotency-Key"] = key
    return result


def start(client, submission_id, key, analyzer=BASELINE_ID, token="student-token"):
    return client.post(
        f"/submissions/{submission_id}/analysis", json={"analyzer_id": analyzer}, headers=headers(token, key),
    )


def test_http_baseline_permissions_and_restart(settings, make_record):
    record = make_record()
    submission_id = record["submission_id"]
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.post("/submissions", json=record).status_code == 401
        assert client.post("/submissions", json=record, headers=headers("other-token")).status_code == 403
        assert client.post("/submissions", json=record, headers=headers()).status_code == 201
        assert client.post("/submissions", json=record, headers=headers()).status_code == 200
        assert client.post("/submissions", json=record | {"text": "changed"}, headers=headers()).status_code == 409
        candidate = record | {"submission_id": "candidate", "student_id": "second"}
        assert client.post("/submissions", json=candidate, headers=headers("other-token")).status_code == 201

        first = start(client, submission_id, "first")
        assert first.status_code == 202
        job_id = first.json()["job_id"]
        assert client.portal.call(app.state.executor.wait, job_id).status is JobStatus.SUCCEEDED
        assert start(client, submission_id, "first").json()["job_id"] == job_id
        assert start(client, submission_id, "first", MODEL_ID).status_code == 409

        report_path = f"/submissions/{submission_id}/reports"
        for token in ("other-token", "wrong-teacher-token"):
            assert client.get(report_path, headers=headers(token)).status_code == 404
            assert client.get(f"/jobs/{job_id}", headers=headers(token)).status_code == 404
            assert client.post(f"/jobs/{job_id}/cancel", headers=headers(token)).status_code == 404
            assert start(client, submission_id, "denied", token=token).status_code == 404
        report = client.get(report_path, headers=headers()).json()[0]
        assert report["job_id"] == job_id
        assert client.get(f"/reports/{job_id}/decisions", headers=headers("teacher-token")).json() == []
        assert report["feature_schema_version"] == "pair-1"
        assert report["index_version"].startswith("sha256:")
        assert client.get(report_path, headers=headers("teacher-token")).json() == [report]

        failed = start(client, submission_id, "missing-model", MODEL_ID).json()
        resolved = client.portal.call(app.state.executor.wait, failed["job_id"])
        assert resolved.status is JobStatus.SUCCEEDED
        assert resolved.execution_attempt_no == 4
        degraded = client.portal.call(app.state.executor.report, failed["job_id"])
        assert degraded.analyzer_id == BASELINE_ID
        assert degraded.processing_error == "model_unavailable"
        assert start(client, submission_id, "missing-model", MODEL_ID).json()["job_id"] == failed["job_id"]
        assert start(client, submission_id, "retry", MODEL_ID).json()["attempt_no"] == 2

    with TestClient(create_app(settings)) as client:
        assert client.get(f"/jobs/{job_id}", headers=headers()).json()["status"] == "succeeded"
        assert report in client.get(report_path, headers=headers()).json()


def test_http_cancel_full_queue_and_reuse_rejected_key(settings, assignment, make_record):
    entered, release = Event(), Event()

    class Controlled:
        analyzer_id = "controlled"
        analyzer_version = "1"

        def analyze(self, submission, context):
            entered.set()
            assert release.wait(5)
            return build_report(self, submission, context)

    def factory(store):
        registry = AnalyzerRegistry()
        registry.register("controlled", lambda _: Controlled())
        return AnalysisService(
            registry, ProcessingConfig(analyzers=("controlled",)), {assignment.assignment_id: assignment}, store,
        )

    single = replace(settings, execution=ExecutionSettings(concurrency_limit=1, queue_limit=1))
    app = create_app(single, analysis_factory=factory)
    record = make_record()
    submission_id = record["submission_id"]
    with TestClient(app) as client:
        try:
            assert client.post("/submissions", headers=headers(), json=record).status_code == 201
            active = start(client, submission_id, "active", "controlled").json()
            assert entered.wait(5)
            pending = start(client, submission_id, "pending", "controlled").json()
            assert start(client, submission_id, "active", "controlled").json()["job_id"] == active["job_id"]
            assert start(client, submission_id, "retry", "controlled").status_code == 503
            for job in (active, pending):
                cancelled = client.post(f"/jobs/{job['job_id']}/cancel", headers=headers())
                assert cancelled.json()["status"] == "cancelled"
            retried = start(client, submission_id, "retry", "controlled").json()
            assert retried["attempt_no"] == 3
        finally:
            release.set()
        assert client.portal.call(app.state.executor.wait, retried["job_id"]).status is JobStatus.SUCCEEDED
        reports = client.get(f"/submissions/{submission_id}/reports", headers=headers()).json()
        assert [row["job_id"] for row in reports] == [retried["job_id"]]


@pytest.mark.parametrize("persistent", [False, True])
def test_submission_repository_contract(tmp_path, make_record, persistent):
    repository = SQLiteStore(tmp_path / "store.sqlite3") if persistent else InMemorySubmissionRepository()
    submission = validate_record(make_record())
    assert repository.get(submission.submission_id) is None
    repository.add(submission)
    assert repository.get(submission.submission_id) == submission
    assert list(repository) == [submission]
    assert len(repository) == 1
    with pytest.raises(KeyError):
        repository.add(submission)


def test_sqlite_rolls_back_report_when_status_write_fails(settings, assignment, make_record):
    store = SQLiteStore(settings.database)
    submission = validate_record(make_record())
    store.add(submission)
    with sqlite3.connect(settings.database) as db:
        db.execute("""CREATE TRIGGER fail_success BEFORE UPDATE OF status ON jobs
                   WHEN NEW.status='succeeded'
                   BEGIN SELECT RAISE(ABORT, 'test failure'); END""")
    service = AnalysisService(
        default_registry(), ProcessingConfig(analyzers=("length",)), {assignment.assignment_id: assignment}, store,
    )

    async def scenario():
        executor = AnalysisExecutor(service, store=store)
        try:
            job = executor.submit(submission, "length")
            failed = await asyncio.wait_for(executor.wait(job.job_id), 5)
            assert (failed.status, failed.error_code) == (JobStatus.FAILED, "storage_error")
            assert store.report(job.job_id) is None
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_sqlite_recovery_preserves_history(settings, assignment, make_record):
    store = SQLiteStore(settings.database)
    submission = validate_record(make_record())
    store.add(submission)
    service = AnalysisService(
        default_registry(), ProcessingConfig(analyzers=("length",)), {assignment.assignment_id: assignment}, store,
    )

    def pending(revision):
        job = AnalysisJob(
            str(uuid4()), submission.submission_id, submission.content_hash, "length", revision, datetime.now(UTC),
        )
        return store.admit(job, 20, None, None)

    old = pending(service.config_hash)
    store.transition(old, replace(old, status=JobStatus.RUNNING, started_at=datetime.now(UTC)))
    queued = pending(service.config_hash)
    stale = pending("old-config")

    async def scenario():
        executor = AnalysisExecutor(service, store=SQLiteStore(settings.database))
        try:
            interrupted = executor.get(old.job_id)
            assert (interrupted.status, interrupted.error_code) == (JobStatus.FAILED, "interrupted")
            assert (await asyncio.wait_for(executor.wait(queued.job_id), 5)).status is JobStatus.SUCCEEDED
            assert (await asyncio.wait_for(executor.wait(stale.job_id), 5)).error_code == "configuration_changed"
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_oversized_model_input_goes_directly_to_review(settings, make_record):
    app = create_app(replace(settings, max_model_input_bytes=16))
    record = make_record(text="ё" * 20)
    with TestClient(app) as client:
        assert client.post("/submissions", json=record, headers=headers()).status_code == 201
        submission_id = record["submission_id"]
        job = start(client, submission_id, "oversized", MODEL_ID).json()
        finished = client.portal.call(app.state.executor.wait, job["job_id"])
        assert finished.execution_attempt_no == 1
        [report] = client.get(f"/submissions/{submission_id}/reports", headers=headers()).json()
        assert report["analyzer_id"] == "manual_review"
        assert report["review_required"] is True
        assert report["processing_error"] == "input_too_long"


def test_teacher_decisions_and_student_feedback_survive_restart(settings, make_record):
    record = make_record()
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.post("/submissions", json=record, headers=headers()).status_code == 201
        # An unavailable model retries and produces a manual review report without a teacher decision.
        job_id = start(client, record["submission_id"], "review", MODEL_ID).json()["job_id"]
        job = client.portal.call(app.state.executor.wait, job_id)
        assert job.execution_attempt_no == 4
        [report] = client.get(f"/submissions/{record['submission_id']}/reports", headers=headers()).json()
        assert report["report_id"] == job_id
        path = f"/reports/{job_id}/decisions"
        teacher = headers("teacher-token")
        choice = {"outcome": "needs_clarification", "rationale": "Please explain your approach."}
        assert client.get(path, headers=teacher).json() == []
        assert client.post(path, json=choice, headers=headers()).status_code == 403
        for token in ("other-token", "wrong-teacher-token"):
            assert client.get(path, headers=headers(token)).status_code == 404
            assert client.post(path, json=choice, headers=headers(token)).status_code == 404
        assert client.post(path, json=choice | {"teacher_id": "forged"}, headers=teacher).status_code == 422
        assert client.post(path, json={"outcome": "policy_violation", "rationale": " "}, headers=teacher).status_code == 422
        assert client.post(path, json={"outcome": "automatic"}, headers=teacher).status_code == 422
        first = client.post(path, json=choice | {"outcome": "policy_violation"}, headers=teacher)
        assert first.status_code == 201
        last = client.post(path, json={"outcome": "no_issue", "rationale": "Clarification accepted."}, headers=teacher)
        assert last.status_code == 201

    with TestClient(create_app(settings)) as client:
        history = client.get(path, headers=teacher).json()
        assert history == [first.json(), last.json()]
        assert all(row["teacher_id"] == "teacher" for row in history)
        assert client.get(path, headers=headers()).json() == [{
            key: last.json()[key] for key in ("outcome", "rationale", "created_at")
        }]


def test_migrate_v1_teacher_decisions_without_losing_jobs(settings, assignment, make_record):
    store = SQLiteStore(settings.database)
    submission = validate_record(make_record())
    store.add(submission)
    analysis = AnalysisService(default_registry(), ProcessingConfig(analyzers=("length",)),
                               {assignment.assignment_id: assignment}, store)

    async def complete():
        executor = AnalysisExecutor(analysis, store=store)
        try:
            job = executor.submit(submission, "length")
            await executor.wait(job.job_id)
            return job.job_id
        finally:
            await executor.shutdown()

    job_id = asyncio.run(complete())
    with sqlite3.connect(settings.database) as db:
        db.execute("DROP TABLE teacher_decisions")
        db.execute("PRAGMA user_version=1")
    migrated = SQLiteStore(settings.database)
    assert migrated.report(job_id).submission_id == submission.submission_id
    assert migrated.decisions(job_id) == []
    with sqlite3.connect(settings.database) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (2,)
