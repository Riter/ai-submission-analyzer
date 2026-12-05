"""Bounded, single-event-loop execution of synchronous analyzers."""

from __future__ import annotations

import asyncio
import math
import sqlite3
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from threading import BoundedSemaphore, Event
from typing import TYPE_CHECKING
from uuid import uuid4

from submission_analyzer.analysis.reliability import TRANSIENT_ERRORS, RetryPolicy, log_execution, random_jitter, utc_now
from submission_analyzer.analysis.service import AnalysisService
from submission_analyzer.analyzers.base import AnalysisControl
from submission_analyzer.analyzers.pair_review import BASELINE_ID, MODEL_ID
from submission_analyzer.core.errors import (
    InvalidEvidenceError, ModelCompatibilityError, ModelOutputError, ModelTimeoutError, ModelUnavailableError,
)
from submission_analyzer.core.models import Submission
from submission_analyzer.core.reports import AnalysisReport, ReportStatus


if TYPE_CHECKING:
    from submission_analyzer.storage.sqlite import SQLiteStore


class JobStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class AnalysisJob:
    job_id: str
    submission_id: str
    submission_hash: str
    analyzer_id: str
    config_hash: str
    created_at: datetime
    attempt_no: int = 1
    status: JobStatus = JobStatus.PENDING
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error_code: str | None = None
    execution_attempt_no: int = 0
    available_at: datetime | None = None
    fallback_reason: str | None = None
    correlation_id: str = ""


@dataclass(frozen=True, slots=True)
class ExecutionSettings:
    concurrency_limit: int = 3
    queue_limit: int = 20
    job_timeout_seconds: float = 30.0
    model_concurrency_limit: int = 2
    model_batch_size: int = 1

    def __post_init__(self) -> None:
        for name in ("concurrency_limit", "queue_limit", "model_concurrency_limit"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.model_batch_size) is not int or self.model_batch_size != 1:
            raise ValueError("the model adapter supports only a batch size of one")
        timeout = self.job_timeout_seconds
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("job_timeout_seconds must be finite and positive")


class QueueFullError(Exception):
    code = "queue_full"


@dataclass(slots=True)
class _JobEntry:
    job: AnalysisJob
    finished: asyncio.Future[AnalysisJob]
    stop_requested: Event = field(default_factory=Event)
    report: AnalysisReport | None = None


@dataclass(slots=True)
class _RunningAnalysis:
    work: asyncio.Future[AnalysisReport]
    deadline: asyncio.TimerHandle


class AnalysisExecutor:
    """Use from one running asyncio loop. Each instance owns its thread pool."""

    def __init__(
        self, service: AnalysisService, settings: ExecutionSettings = ExecutionSettings(), *,
        store: SQLiteStore | None = None, retry_policy: RetryPolicy | None = None,
        clock: Callable[[], datetime] = utc_now, jitter: Callable[[], float] = random_jitter,
    ) -> None:
        self._loop = asyncio.get_running_loop()
        self._service = service
        self._settings = settings
        self._store = store
        self._storage_failed = False
        self._retry = retry_policy if store is not None else None
        self._clock = clock
        self._jitter = jitter
        self._pool = ThreadPoolExecutor(max_workers=settings.concurrency_limit, thread_name_prefix="analysis")
        self._model_slots = BoundedSemaphore(settings.model_concurrency_limit)
        self._entries: dict[str, _JobEntry] = {}
        self._pending: deque[tuple[_JobEntry, Submission]] = deque()
        self._running: dict[str, _RunningAnalysis] = {}
        self._dispatch_handle: asyncio.Handle | None = None
        self._retry_timer: asyncio.TimerHandle | None = None
        self._shutdown: asyncio.Task[None] | None = None
        if store is not None:
            try:
                for job in store.running():
                    entry = self._entry(job)
                    if not self._service.supports_config(job.config_hash):
                        self._finish(entry, JobStatus.FAILED, "configuration_changed")
                    else:
                        self._failure(entry, "interrupted")
            except BaseException:
                self._pool.shutdown()
                raise
            self._schedule_dispatch()

    def submit(
        self, submission: Submission, analyzer_id: str, *,
        principal: str | None = None, request_key: str | None = None,
    ) -> AnalysisJob:
        if self._shutdown is not None:
            raise RuntimeError("analysis executor is closed")
        if self._storage_failed:
            raise sqlite3.OperationalError("analysis storage is unavailable")
        if analyzer_id not in self._service.analyzer_ids:
            raise KeyError(analyzer_id)
        if self._store is None and len(self._pending) >= self._settings.queue_limit:
            raise QueueFullError("analysis queue is full")

        job = AnalysisJob(
            job_id=str(uuid4()),
            submission_id=submission.submission_id,
            submission_hash=submission.content_hash,
            analyzer_id=analyzer_id,
            config_hash=self._service.config_hash,
            created_at=self._clock(),
            correlation_id=str(uuid4()),
        )
        if self._store is not None:
            job = self._store.admit(
                job, self._settings.queue_limit, principal, request_key, compatible_hash=self._service.compatible_hash,
            )
        else:
            entry = self._entry(job)
            self._pending.append((entry, submission))
        # Defer dispatch so submit only admits work and returns the pending state.
        self._schedule_dispatch()
        return job

    def get(self, job_id: str) -> AnalysisJob:
        return self._store.job(job_id) if self._store is not None else self._entries[job_id].job

    def report(self, job_id: str) -> AnalysisReport | None:
        return self._store.report(job_id) if self._store is not None else self._entries[job_id].report

    async def wait(self, job_id: str) -> AnalysisJob:
        """Wait for a terminal status without taking ownership of the job."""
        job = self.get(job_id)
        if job.status not in (JobStatus.PENDING, JobStatus.RUNNING):
            return job
        return await asyncio.shield(self._entry(job).finished)

    def _entry(self, job: AnalysisJob) -> _JobEntry:
        entry = self._entries.get(job.job_id)
        if entry is None:
            entry = _JobEntry(job, self._loop.create_future())
            self._entries[job.job_id] = entry
        return entry

    def cancel(self, job_id: str) -> AnalysisJob:
        job = self.get(job_id)
        if job.status not in (JobStatus.PENDING, JobStatus.RUNNING):
            return job
        entry = self._entry(job)
        if self._store is None and job.status is JobStatus.PENDING:
            for item in self._pending:
                if item[0] is entry:
                    self._pending.remove(item)
                    break
        self._finish(entry, JobStatus.CANCELLED)
        entry.stop_requested.set()
        return entry.job

    async def shutdown(self) -> None:
        if self._shutdown is None:
            self._shutdown = self._loop.create_task(self._close())
        try:
            await asyncio.shield(self._shutdown)
        except asyncio.CancelledError:
            await asyncio.shield(self._shutdown)
            raise

    async def _close(self) -> None:
        if self._retry_timer is not None:
            self._retry_timer.cancel()
        try:
            if self._store is not None:
                for pending in self._store.pending():
                    self.cancel(pending.job_id)
            while self._pending:
                self.cancel(self._pending[0][0].job.job_id)
            for job_id in self._running:
                self.cancel(job_id)
        finally:
            for job_id in self._running:
                entry = self._entries.get(job_id)
                if entry is not None:
                    entry.stop_requested.set()
            await asyncio.gather(*(run.work for run in self._running.values()), return_exceptions=True)
            self._pool.shutdown()

    def _schedule_dispatch(self) -> None:
        if self._shutdown is None and self._dispatch_handle is None and not self._storage_failed:
            self._dispatch_handle = self._loop.call_soon(self._dispatch)

    def _dispatch(self) -> None:
        self._dispatch_handle = None
        while self._shutdown is None and len(self._running) < self._settings.concurrency_limit:
            try:
                if self._store is None:
                    if not self._pending:
                        return
                    entry, submission = self._pending.popleft()
                else:
                    job = self._next_ready()
                    if job is None:
                        return
                    entry = self._entry(job)
                    if not self._service.supports_config(job.config_hash) or job.analyzer_id not in self._service.analyzer_ids:
                        self._finish(entry, JobStatus.FAILED, "configuration_changed")
                        continue
                    submission = self._store.get(job.submission_id)
                    if submission is None or submission.content_hash != job.submission_hash:
                        self._finish(entry, JobStatus.FAILED, "submission_unavailable")
                        continue
                analyzer_id = BASELINE_ID if entry.job.fallback_reason else entry.job.analyzer_id
                if analyzer_id not in self._service.analyzer_ids:
                    self._manual_review(entry, entry.job.fallback_reason or "model_unavailable")
                    continue
                running = replace(
                    entry.job, status=JobStatus.RUNNING, started_at=self._clock(), available_at=None,
                    execution_attempt_no=entry.job.execution_attempt_no + 1, error_code=None,
                )
                if self._store is not None:
                    self._store.transition(
                        entry.job, running, analyzer_id=analyzer_id,
                        analyzer_version=self._service.analyzer_version(analyzer_id),
                    )
                entry.job = running
                entry.stop_requested = Event()
                self._log(entry.job, "running")
            except sqlite3.Error:
                self._on_storage_failure()
                return
            control = AnalysisControl(entry.stop_requested, self._model_slots)
            work = self._loop.run_in_executor(
                self._pool, self._service.analyze_one, submission, analyzer_id, control, entry.job.config_hash
            )
            deadline = self._loop.call_later(self._settings.job_timeout_seconds, self._timeout, entry)
            self._running[entry.job.job_id] = _RunningAnalysis(work, deadline)
            work.add_done_callback(lambda future, entry=entry: self._collect(entry, future))

    def _next_ready(self) -> AnalysisJob | None:
        assert self._store is not None
        if self._retry_timer is not None:
            self._retry_timer.cancel()
            self._retry_timer = None
        now = self._clock()
        earliest = None
        for job in self._store.pending():
            if job.job_id in self._running:
                continue
            if job.available_at is None or job.available_at <= now:
                return job
            if earliest is None or job.available_at < earliest:
                earliest = job.available_at
        if earliest is not None:
            self._retry_timer = self._loop.call_later((earliest - now).total_seconds(), self._schedule_dispatch)
        return None

    def _timeout(self, entry: _JobEntry) -> None:
        if entry.job.status is JobStatus.RUNNING:
            entry.stop_requested.set()
            try:
                self._failure(entry, "job_timeout")
            except sqlite3.Error:
                self._on_storage_failure()

    def _collect(self, entry: _JobEntry, work: asyncio.Future[AnalysisReport]) -> None:
        self._running.pop(entry.job.job_id).deadline.cancel()
        try:
            self._collect_result(entry, work)
        except sqlite3.Error:
            try:
                self._fail(entry, "storage_error")
            except sqlite3.Error:
                self._on_storage_failure()
        finally:
            self._schedule_dispatch()

    def _collect_result(self, entry: _JobEntry, work: asyncio.Future[AnalysisReport]) -> None:
        try:
            report = work.result()
        except asyncio.CancelledError:
            if entry.job.status is JobStatus.RUNNING:
                self._finish(entry, JobStatus.CANCELLED)
        except ModelTimeoutError:
            self._failure(entry, "model_timeout")
        except ModelUnavailableError:
            self._failure(entry, "model_unavailable")
        except ModelCompatibilityError as exc:
            code = exc.code if exc.code in {"feature_schema_mismatch", "input_too_long", "stale_artifact"} else "analysis_failed"
            self._failure(entry, code)
        except ModelOutputError:
            self._failure(entry, "model_invalid_output")
        except InvalidEvidenceError:
            self._failure(entry, "invalid_evidence")
        except Exception:
            self._failure(entry, "analysis_failed")
        else:
            if entry.job.status is JobStatus.RUNNING:
                if entry.stop_requested.is_set():
                    self._fail(entry, "storage_error")
                elif report.status is ReportStatus.SUCCEEDED:
                    if entry.job.fallback_reason and report.review_required is None:
                        self._manual_review(entry, entry.job.fallback_reason)
                    else:
                        if entry.job.fallback_reason:
                            report = replace(report, processing_error=entry.job.fallback_reason)
                        self._finish(entry, JobStatus.SUCCEEDED, report=report)
                else:
                    self._failure(entry, "analysis_failed")

    def _on_storage_failure(self) -> None:
        self._storage_failed = True
        self._loop.call_exception_handler({"message": "analysis storage unavailable"})

    def _failure(self, entry: _JobEntry, code: str) -> None:
        job = entry.job
        if job.status is not JobStatus.RUNNING:
            return
        status = JobStatus.TIMED_OUT if code == "job_timeout" else JobStatus.FAILED
        if self._retry is None:
            self._finish(entry, status, code)
            return
        if job.fallback_reason or (job.analyzer_id == MODEL_ID and code == "input_too_long"):
            self._manual_review(entry, job.fallback_reason or code, execution_error=code)
        elif code in TRANSIENT_ERRORS and job.execution_attempt_no < self._retry.max_attempts:
            self._requeue(entry, code, status, self._retry.next_run(
                job.execution_attempt_no, now=self._clock(), jitter=self._jitter(),
            ))
        elif job.analyzer_id == MODEL_ID:
            self._requeue(entry, code, status, self._clock(), fallback_reason=code)
        else:
            self._finish(entry, status, code)

    def _requeue(
        self, entry: _JobEntry, code: str, status: JobStatus, available: datetime, *,
        fallback_reason: str | None = None,
    ) -> None:
        assert self._store is not None
        before = entry.job
        pending = replace(before, status=JobStatus.PENDING, available_at=available,
                          error_code=code, fallback_reason=fallback_reason)
        self._store.transition(before, pending, execution_finished_at=self._clock(), execution_status=status)
        entry.job = pending
        self._log(before, status, code)

    def _manual_review(self, entry: _JobEntry, reason: str, *, execution_error: str | None = None) -> None:
        job = entry.job
        report = AnalysisReport(
            job.submission_id, job.submission_hash, "manual_review", "1.0.0", job.config_hash,
            review_required=True, processing_error=reason,
        )
        self._finish(entry, JobStatus.SUCCEEDED, report=report, execution_error=execution_error)

    def _log(self, job: AnalysisJob, status: str, error_code: str | None = None) -> None:
        if job.started_at is None:
            return
        analyzer_id = BASELINE_ID if job.fallback_reason else job.analyzer_id
        log_execution(
            correlation_id=job.correlation_id, job_id=job.job_id, attempt_no=job.execution_attempt_no,
            status=status, started_at=job.started_at, now=self._clock(), error_code=error_code,
            analyzer_version=self._service.analyzer_version(analyzer_id),
        )

    def _fail(self, entry: _JobEntry, code: str) -> None:
        if entry.job.status is JobStatus.RUNNING:
            self._finish(entry, JobStatus.FAILED, code)

    def _finish(
        self, entry: _JobEntry, status: JobStatus, error_code: str | None = None,
        *, report: AnalysisReport | None = None, execution_error: str | None = None,
    ) -> None:
        before = entry.job
        finished = replace(before, status=status, finished_at=self._clock(), error_code=error_code, available_at=None)
        if self._store is not None:
            finished = self._store.transition(
                before, finished, report, execution_status=JobStatus.FAILED if execution_error else None,
                execution_error=execution_error,
            )
            self._entries.pop(finished.job_id, None)
        if before.status is JobStatus.RUNNING:
            self._log(before, JobStatus.FAILED if execution_error else status, execution_error or error_code)
        entry.job = finished
        entry.report = report
        entry.finished.set_result(finished)
