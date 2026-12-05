"""Executor acceptance tests use thread events and loop notifications."""

import asyncio
from dataclasses import replace
from datetime import UTC
from threading import BoundedSemaphore, Event, Lock

import pytest

import submission_analyzer.analysis.executor as executor_module
from submission_analyzer.analysis.executor import AnalysisExecutor, ExecutionSettings, JobStatus, QueueFullError
from submission_analyzer.analysis.registry import AnalyzerRegistry, default_registry
from submission_analyzer.analysis.service import AnalysisService
from submission_analyzer.analyzers import AnalysisContext, build_report
from submission_analyzer.analyzers.model_stub import ModelInput, ModelStubAnalyzer, StubModelClient
from submission_analyzer.core.config import ProcessingConfig
from submission_analyzer.core.models import Submission
from submission_analyzer.ingestion.validation import validate_record


class ControlledAnalyzer:
    analyzer_id = "controlled"
    analyzer_version = "1"

    def __init__(self, release_on_stop: bool = False) -> None:
        self.loop = asyncio.get_running_loop()
        self.entered: asyncio.Queue[str] = asyncio.Queue()
        self.stopping: asyncio.Queue[str] = asyncio.Queue()
        self.release = Event()
        self.lock = Lock()
        self.active = 0
        self.peak = 0
        self.release_on_stop = release_on_stop

    def analyze(self, submission: Submission, context: AnalysisContext):
        with self.lock:
            self.active += 1
            self.peak = max(self.active, self.peak)
        self.loop.call_soon_threadsafe(self.entered.put_nowait, submission.submission_id)
        try:
            if self.release_on_stop:
                assert context.control is not None
                assert context.control.stop_requested.wait(5)
                self.loop.call_soon_threadsafe(self.stopping.put_nowait, submission.submission_id)
            assert self.release.wait(5)
            if submission.submission_id == "broken":
                raise ValueError("controlled error")
            return build_report(self, submission, context)
        finally:
            with self.lock:
                self.active -= 1


def make_executor(repository, assignment, *, analyzer=None, client=None, **settings):
    registry = default_registry()
    if analyzer is not None:
        registry.register(analyzer.analyzer_id, lambda config: analyzer)
    if client is not None:
        registry = AnalyzerRegistry()
        registry.register("model_stub", lambda config: ModelStubAnalyzer(config, client=client))
    ids = tuple(a for a in ("length", "controlled", "model_stub") if a in registry.ids())
    service = AnalysisService(
        registry, ProcessingConfig(analyzers=ids), {assignment.assignment_id: assignment}, repository
    )
    return AnalysisExecutor(service, ExecutionSettings(**settings))


async def next_event(events):
    return await asyncio.wait_for(events.get(), 5)


def test_twenty_jobs_limit_three_and_collect_errors(repository, assignment, make_record):
    async def scenario():
        analyzer = ControlledAnalyzer()
        executor = make_executor(repository, assignment, analyzer=analyzer)
        submission = validate_record(make_record())
        try:
            jobs = [
                executor.submit(replace(submission, submission_id=name), "controlled")
                for name in ("broken", *(f"sub-{i}" for i in range(19)))
            ]
            assert all(job.status is JobStatus.PENDING for job in jobs)
            entered = {await next_event(analyzer.entered) for _ in range(3)}
            assert entered == {"broken", "sub-0", "sub-1"}
            assert sum(executor.get(job.job_id).status is JobStatus.RUNNING for job in jobs) == 3
            analyzer.release.set()
            results = await asyncio.gather(*(executor.wait(job.job_id) for job in jobs))
            assert analyzer.peak == 3
            assert results[0].status is JobStatus.FAILED
            assert results[0].error_code == "analysis_failed"
            assert all(job.status is JobStatus.SUCCEEDED for job in results[1:])
            for job in results[1:]:
                report = executor.report(job.job_id)
                assert report is not None
                assert report.submission_id == job.submission_id
                assert report.content_hash == job.submission_hash
                assert report.config_hash == job.config_hash
                assert job.attempt_no == 1
                assert job.created_at <= job.started_at <= job.finished_at
                assert job.finished_at.tzinfo is UTC
        finally:
            analyzer.release.set()
            await executor.shutdown()
        assert analyzer.active == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("terminal", [JobStatus.CANCELLED, JobStatus.TIMED_OUT])
def test_full_queue_and_late_result(repository, assignment, make_record, terminal):
    async def scenario():
        analyzer = ControlledAnalyzer()
        executor = make_executor(
            repository, assignment, analyzer=analyzer, concurrency_limit=1, queue_limit=1,
            job_timeout_seconds=0.5 if terminal is JobStatus.TIMED_OUT else 30,
        )
        submission = validate_record(make_record())
        repository.add(submission)
        try:
            running = executor.submit(submission, "controlled")
            await next_event(analyzer.entered)
            pending = executor.submit(submission, "length")
            with pytest.raises(QueueFullError) as full:
                executor.submit(submission, "length")
            assert full.value.code == "queue_full"
            assert repository.get(submission.submission_id) == submission
            assert executor.cancel(pending.job_id).status is JobStatus.CANCELLED
            assert executor.get(pending.job_id).started_at is None
            replacement = executor.submit(submission, "length")
            if terminal is JobStatus.CANCELLED:
                executor.cancel(running.job_id)
            stopped = await asyncio.wait_for(executor.wait(running.job_id), 5)
            assert stopped.status is terminal
            assert stopped.error_code == ("job_timeout" if terminal is JobStatus.TIMED_OUT else None)
            assert executor.get(replacement.job_id).status is JobStatus.PENDING
            analyzer.release.set()
            assert (await executor.wait(replacement.job_id)).status is JobStatus.SUCCEEDED
            assert executor.report(running.job_id) is None
            assert executor.cancel(running.job_id) == stopped
        finally:
            analyzer.release.set()
            await executor.shutdown()

    asyncio.run(scenario())


def test_shutdown_signals_worker_and_propagates_cancellation(repository, assignment, make_record):
    async def scenario():
        analyzer = ControlledAnalyzer(release_on_stop=True)
        executor = make_executor(repository, assignment, analyzer=analyzer, concurrency_limit=1)
        submission = validate_record(make_record())
        running = executor.submit(submission, "controlled")
        await next_event(analyzer.entered)
        pending = executor.submit(submission, "length")
        closing = asyncio.create_task(executor.shutdown())
        try:
            await next_event(analyzer.stopping)
            assert not closing.done()
            assert executor.get(running.job_id).status is JobStatus.CANCELLED
            assert executor.get(pending.job_id).status is JobStatus.CANCELLED
            with pytest.raises(RuntimeError, match="closed"):
                executor.submit(submission, "length")
            closing.cancel()
        finally:
            analyzer.release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 5)
        assert analyzer.active == 0
        assert executor.report(running.job_id) is None
        await executor.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("response", "code"),
    [
        (TimeoutError("deadline"), "model_timeout"),
        (ConnectionError("unavailable"), "model_unavailable"),
        ('{"criteria": [{"criterion_id": "req-1", "status": "satisfied", "explanation": "", "evidence": null}]}',
         "model_invalid_output"),
    ],
)
def test_model_error_codes(repository, assignment, make_record, response, code):
    class Client:
        def complete(self, model_input: ModelInput) -> str:
            if isinstance(response, Exception):
                raise response
            return response

    async def scenario():
        executor = make_executor(repository, assignment, client=Client())
        try:
            job = executor.submit(validate_record(make_record()), "model_stub")
            failed = await asyncio.wait_for(executor.wait(job.job_id), 5)
            assert failed.status is JobStatus.FAILED
            assert failed.error_code == code
            assert executor.report(job.job_id) is None
        finally:
            await executor.shutdown()

    asyncio.run(scenario())


def test_model_limit_two_while_three_jobs_are_running(repository, assignment, make_record, monkeypatch):
    async def scenario():
        loop = asyncio.get_running_loop()
        inside: asyncio.Queue[None] = asyncio.Queue()
        acquired: asyncio.Queue[bool] = asyncio.Queue()
        release = Event()
        lock = Lock()
        active = peak = 0

        class ObservedSemaphore(BoundedSemaphore):
            def __enter__(self):
                entered = self.acquire(blocking=False)
                loop.call_soon_threadsafe(acquired.put_nowait, entered)
                if not entered:
                    self.acquire()

        monkeypatch.setattr(executor_module, "BoundedSemaphore", ObservedSemaphore)

        class Client:
            def complete(self, model_input: ModelInput) -> str:
                nonlocal active, peak
                with lock:
                    active += 1
                    peak = max(peak, active)
                loop.call_soon_threadsafe(inside.put_nowait, None)
                try:
                    assert release.wait(5)
                    return StubModelClient().complete(model_input)
                finally:
                    with lock:
                        active -= 1

        executor = make_executor(repository, assignment, client=Client())
        submission = validate_record(make_record())
        try:
            jobs = [executor.submit(submission, "model_stub") for _ in range(3)]
            permits = [await next_event(acquired) for _ in range(3)]
            assert sorted(permits) == [False, True, True]
            for _ in range(2):
                await next_event(inside)
            assert all(executor.get(job.job_id).status is JobStatus.RUNNING for job in jobs)
            assert inside.empty()
            release.set()
            await next_event(inside)
            results = await asyncio.gather(*(executor.wait(job.job_id) for job in jobs))
            assert all(job.status is JobStatus.SUCCEEDED for job in results)
            assert peak == 2
        finally:
            release.set()
            await executor.shutdown()

    asyncio.run(scenario())
