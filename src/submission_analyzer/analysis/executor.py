"""Bounded, single-event-loop execution of synchronous analyzers."""

from __future__ import annotations

import asyncio
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from threading import BoundedSemaphore, Event
from uuid import uuid4

from submission_analyzer.analysis.service import AnalysisService
from submission_analyzer.analyzers.base import AnalysisControl
from submission_analyzer.core.errors import ModelOutputError, ModelTimeoutError, ModelUnavailableError
from submission_analyzer.core.models import Submission
from submission_analyzer.core.reports import AnalysisReport, ReportStatus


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

    def __init__(self, service: AnalysisService, settings: ExecutionSettings = ExecutionSettings()) -> None:
        self._loop = asyncio.get_running_loop()
        self._service = service
        self._settings = settings
        self._pool = ThreadPoolExecutor(max_workers=settings.concurrency_limit, thread_name_prefix="analysis")
        self._model_slots = BoundedSemaphore(settings.model_concurrency_limit)
        self._entries: dict[str, _JobEntry] = {}
        self._pending: deque[tuple[_JobEntry, Submission]] = deque()
        self._running: dict[str, _RunningAnalysis] = {}
        self._dispatch_handle: asyncio.Handle | None = None
        self._shutdown: asyncio.Task[None] | None = None

    def submit(self, submission: Submission, analyzer_id: str) -> AnalysisJob:
        if self._shutdown is not None:
            raise RuntimeError("analysis executor is closed")
        if analyzer_id not in self._service.analyzer_ids:
            raise KeyError(analyzer_id)
        if len(self._pending) >= self._settings.queue_limit:
            raise QueueFullError("analysis queue is full")

        job = AnalysisJob(
            job_id=str(uuid4()),
            submission_id=submission.submission_id,
            submission_hash=submission.content_hash,
            analyzer_id=analyzer_id,
            config_hash=self._service.config_hash,
            created_at=datetime.now(UTC),
        )
        entry = _JobEntry(job, self._loop.create_future())
        self._entries[job.job_id] = entry
        self._pending.append((entry, submission))
        # Defer dispatch so submit only admits work and returns the pending state.
        self._schedule_dispatch()
        return job

    def get(self, job_id: str) -> AnalysisJob:
        return self._entries[job_id].job

    def report(self, job_id: str) -> AnalysisReport | None:
        return self._entries[job_id].report

    async def wait(self, job_id: str) -> AnalysisJob:
        """Wait for a terminal status without taking ownership of the job."""
        return await asyncio.shield(self._entries[job_id].finished)

    def cancel(self, job_id: str) -> AnalysisJob:
        entry = self._entries[job_id]
        if entry.job.status is JobStatus.PENDING:
            for item in self._pending:
                if item[0] is entry:
                    self._pending.remove(item)
                    break
        if entry.job.status in (JobStatus.PENDING, JobStatus.RUNNING):
            entry.stop_requested.set()
            self._finish(entry, JobStatus.CANCELLED)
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
        while self._pending:
            self.cancel(self._pending[0][0].job.job_id)
        for job_id in self._running:
            self.cancel(job_id)
        await asyncio.gather(*(run.work for run in self._running.values()), return_exceptions=True)
        self._pool.shutdown()

    def _schedule_dispatch(self) -> None:
        if self._shutdown is None and self._dispatch_handle is None:
            self._dispatch_handle = self._loop.call_soon(self._dispatch)

    def _dispatch(self) -> None:
        self._dispatch_handle = None
        while self._shutdown is None and self._pending and len(self._running) < self._settings.concurrency_limit:
            entry, submission = self._pending.popleft()
            entry.job = replace(entry.job, status=JobStatus.RUNNING, started_at=datetime.now(UTC))
            control = AnalysisControl(entry.stop_requested, self._model_slots)
            work = self._loop.run_in_executor(
                self._pool, self._service.analyze_one, submission, entry.job.analyzer_id, control
            )
            deadline = self._loop.call_later(self._settings.job_timeout_seconds, self._timeout, entry)
            self._running[entry.job.job_id] = _RunningAnalysis(work, deadline)
            work.add_done_callback(lambda future, entry=entry: self._collect(entry, future))

    def _timeout(self, entry: _JobEntry) -> None:
        if entry.job.status is JobStatus.RUNNING:
            entry.stop_requested.set()
            self._finish(entry, JobStatus.TIMED_OUT, "job_timeout")

    def _collect(self, entry: _JobEntry, work: asyncio.Future[AnalysisReport]) -> None:
        self._running.pop(entry.job.job_id).deadline.cancel()
        try:
            report = work.result()
        except asyncio.CancelledError:
            if entry.job.status is JobStatus.RUNNING:
                self._finish(entry, JobStatus.CANCELLED)
        except ModelTimeoutError:
            self._fail(entry, "model_timeout")
        except ModelUnavailableError:
            self._fail(entry, "model_unavailable")
        except ModelOutputError:
            self._fail(entry, "model_invalid_output")
        except Exception:
            self._fail(entry, "analysis_failed")
        else:
            if entry.job.status is JobStatus.RUNNING:
                if report.status is ReportStatus.SUCCEEDED:
                    entry.report = report
                    self._finish(entry, JobStatus.SUCCEEDED)
                else:
                    self._fail(entry, "analysis_failed")
        finally:
            self._schedule_dispatch()

    def _fail(self, entry: _JobEntry, code: str) -> None:
        if entry.job.status is JobStatus.RUNNING:
            self._finish(entry, JobStatus.FAILED, code)

    @staticmethod
    def _finish(entry: _JobEntry, status: JobStatus, error_code: str | None = None) -> None:
        entry.job = replace(entry.job, status=status, finished_at=datetime.now(UTC), error_code=error_code)
        entry.finished.set_result(entry.job)
