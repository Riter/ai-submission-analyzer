"""FastAPI adapter for the local submission service."""

from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

from fastapi import Body, Depends, FastAPI, Header, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from submission_analyzer.adapters.auth import LocalAuth, Principal
from submission_analyzer.adapters.loaders import load_assignments
from submission_analyzer.adapters.local_analysis import local_analysis
from submission_analyzer.analysis.executor import AnalysisExecutor, AnalysisJob, ExecutionSettings, QueueFullError
from submission_analyzer.analysis.reliability import RetryPolicy
from submission_analyzer.analysis.service import AnalysisService
from submission_analyzer.core.config import load_config
from submission_analyzer.core.decisions import DecisionOutcome, TeacherDecision
from submission_analyzer.core.errors import ConflictError, ErrorDetail, SchemaError
from submission_analyzer.core.models import Submission
from submission_analyzer.ingestion.validation import validate_record
from submission_analyzer.storage.sqlite import SQLiteStore


@dataclass(frozen=True, slots=True)
class APISettings:
    database: Path
    auth_file: Path
    corpus: Path = Path("datasets/lab2")
    processing: Path = Path("configs/default.toml")
    mlflow_store: Path = Path("mlruns")
    run_id: str | None = None
    execution: ExecutionSettings = ExecutionSettings()
    retry: RetryPolicy = RetryPolicy()
    max_model_age_days: int = 90
    max_model_input_bytes: int = 65536

    @classmethod
    def from_env(cls) -> APISettings:
        return cls(
            database=Path(os.environ.get("SUBMISSION_DB", "out/api.sqlite3")),
            auth_file=Path(os.environ.get("SUBMISSION_AUTH", "out/auth.json")),
            corpus=Path(os.environ.get("SUBMISSION_CORPUS", "datasets/lab2")),
            processing=Path(os.environ.get("SUBMISSION_CONFIG", "configs/default.toml")),
            mlflow_store=Path(os.environ.get("SUBMISSION_MLFLOW", "mlruns")),
            run_id=os.environ.get("SUBMISSION_MLFLOW_RUN") or None,
            retry=RetryPolicy(
                int(os.environ.get("SUBMISSION_MAX_ATTEMPTS", "3")),
                float(os.environ.get("SUBMISSION_BACKOFF_SECONDS", "0.25")),
            ),
            max_model_age_days=int(os.environ.get("SUBMISSION_MODEL_MAX_AGE_DAYS", "90")),
            max_model_input_bytes=int(os.environ.get("SUBMISSION_MODEL_MAX_INPUT_BYTES", "65536")),
        )


class DecisionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: DecisionOutcome
    rationale: str = ""


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str, field: str | None = None) -> None:
        self.status = status
        self.detail = ErrorDetail(code, field, message)


def _error(status: int, *details: ErrorDetail) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return JSONResponse({"errors": [detail.to_dict() for detail in details]}, status, headers=headers)


def _not_found() -> APIError:
    return APIError(404, "not_found", "resource not found")


def create_app(
    settings: APISettings | None = None, *,
    analysis_factory: Callable[[SQLiteStore], AnalysisService] | None = None,
) -> FastAPI:
    settings = settings or APISettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        auth = LocalAuth(settings.auth_file)
        store = SQLiteStore(settings.database)
        assignments = load_assignments(settings.corpus / "assignments.json")
        if analysis_factory is None:
            service = await asyncio.to_thread(
                local_analysis, store, load_config(settings.processing), settings.corpus,
                settings.mlflow_store, settings.run_id,
                max_age_days=settings.max_model_age_days, max_input_bytes=settings.max_model_input_bytes,
            )
        else:
            service = analysis_factory(store)
        logger = logging.getLogger("submission_analyzer.jobs")
        previous_level = logger.level
        handler = logging.StreamHandler()
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            executor = AnalysisExecutor(service, settings.execution, store=store, retry_policy=settings.retry)
            app.state.auth = auth
            app.state.store = store
            app.state.executor = executor
            app.state.assignments = {item.assignment_id for item in assignments}
            try:
                yield
            finally:
                await executor.shutdown()
        finally:
            logger.removeHandler(handler)
            logger.setLevel(previous_level)

    app = FastAPI(title="Submission Analyzer", lifespan=lifespan)

    @app.exception_handler(APIError)
    async def api_error(_: Request, exc: APIError) -> JSONResponse:
        return _error(exc.status, exc.detail)

    @app.exception_handler(ConflictError)
    async def conflict(_: Request, exc: ConflictError) -> JSONResponse:
        return _error(409, *exc.details)

    @app.exception_handler(SchemaError)
    async def schema(_: Request, exc: SchemaError) -> JSONResponse:
        return _error(422, *exc.details)

    @app.exception_handler(RequestValidationError)
    async def request_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(422, *(
            ErrorDetail("invalid_request", ".".join(map(str, error["loc"])), "invalid or missing value")
            for error in exc.errors()
        ))

    @app.exception_handler(QueueFullError)
    async def queue_full(_: Request, exc: QueueFullError) -> JSONResponse:
        return _error(503, ErrorDetail(exc.code, None, "analysis queue is full"))

    @app.exception_handler(sqlite3.Error)
    async def storage_error(_: Request, __: sqlite3.Error) -> JSONResponse:
        return _error(503, ErrorDetail("storage_unavailable", None, "analysis storage is unavailable"))

    async def principal(request: Request, authorization: str = Header(default="")) -> Principal:
        identity = request.app.state.auth.authenticate(authorization)
        if identity is None:
            raise APIError(401, "unauthorized", "valid bearer credentials required")
        return identity

    def accessible(request: Request, identity: Principal, submission_id: str) -> Submission:
        submission = request.app.state.store.get(submission_id)
        if submission is None or not identity.can_access(submission):
            raise _not_found()
        return submission

    def accessible_job(request: Request, identity: Principal, job_id: str) -> AnalysisJob:
        try:
            job = request.app.state.executor.get(job_id)
        except KeyError:
            raise _not_found() from None
        accessible(request, identity, job.submission_id)
        return job

    @app.post("/submissions", status_code=201)
    async def submit(
        request: Request, record: Annotated[dict[str, Any], Body()], identity: Principal = Depends(principal),
    ) -> JSONResponse:
        if identity.role != "student":
            raise APIError(403, "student_required", "only students can submit")
        submission = validate_record(record, request.app.state.assignments)
        if submission.student_id != identity.identifier:
            raise APIError(403, "student_mismatch", "student ID does not match credentials", "student_id")
        accepted = request.app.state.store.accept(submission)
        return JSONResponse({
            "status": "accepted" if accepted else "duplicate",
            "submission_id": submission.submission_id, "content_hash": submission.content_hash,
        }, status_code=201 if accepted else 200)

    @app.post("/submissions/{submission_id}/analysis", status_code=202)
    async def analyze(
        request: Request, submission_id: str, analyzer_id: Annotated[str, Body(embed=True)],
        request_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=256)],
        identity: Principal = Depends(principal),
    ) -> JSONResponse:
        submission = accessible(request, identity, submission_id)
        if not request_key.strip():
            raise APIError(422, "invalid_request", "key must be nonempty", "Idempotency-Key")
        try:
            job = request.app.state.executor.submit(
                submission, analyzer_id, principal=identity.key, request_key=request_key,
            )
        except KeyError:
            raise APIError(422, "unknown_analyzer", "unknown analyzer", "analyzer_id") from None
        return JSONResponse(jsonable_encoder(asdict(job)), status_code=202)

    @app.get("/jobs/{job_id}")
    async def get_job(request: Request, job_id: str, identity: Principal = Depends(principal)) -> dict:
        return asdict(accessible_job(request, identity, job_id))

    @app.get("/submissions/{submission_id}/reports")
    async def reports(
        request: Request, submission_id: str, identity: Principal = Depends(principal),
    ) -> list[dict]:
        accessible(request, identity, submission_id)
        reports = await asyncio.to_thread(request.app.state.store.reports, submission_id)
        return [report.to_dict() | {"job_id": job_id, "report_id": job_id} for job_id, report in reports]

    def check_report(request: Request, identity: Principal, report_id: str) -> None:
        submission_id = request.app.state.store.report_submission_id(report_id)
        if submission_id is None:
            raise _not_found()
        accessible(request, identity, submission_id)

    @app.post("/reports/{report_id}/decisions", status_code=201)
    async def create_decision(
        request: Request, report_id: str, body: DecisionInput, identity: Principal = Depends(principal),
    ) -> dict:
        check_report(request, identity, report_id)
        if identity.role != "teacher":
            raise APIError(403, "teacher_required", "only teachers can record decisions")
        try:
            decision = TeacherDecision(
                str(uuid4()), report_id, identity.identifier, body.outcome, body.rationale.strip(), datetime.now(UTC),
            )
        except ValueError:
            raise APIError(422, "rationale_required", "policy_violation requires a rationale", "rationale") from None
        request.app.state.store.add_decision(decision)
        return asdict(decision)

    @app.get("/reports/{report_id}/decisions")
    async def report_decisions(
        request: Request, report_id: str, identity: Principal = Depends(principal),
    ) -> list[dict]:
        check_report(request, identity, report_id)
        student = identity.role == "student"
        decisions = await asyncio.to_thread(request.app.state.store.decisions, report_id, latest=student)
        if student:
            return [
                {"outcome": item.outcome, "rationale": item.rationale, "created_at": item.created_at}
                for item in decisions
            ]
        return [asdict(item) for item in decisions]

    @app.post("/jobs/{job_id}/cancel")
    async def cancel(request: Request, job_id: str, identity: Principal = Depends(principal)) -> dict:
        accessible_job(request, identity, job_id)
        return asdict(request.app.state.executor.cancel(job_id))

    return app
