"""Local SQLite storage for the single-process analysis service."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

from submission_analyzer.analysis.executor import AnalysisJob, JobStatus, QueueFullError
from submission_analyzer.core.errors import ConflictError, ErrorDetail
from submission_analyzer.core.models import AIDeclaration, Submission
from submission_analyzer.core.reports import AnalysisReport

_SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
    submission_id TEXT PRIMARY KEY, assignment_id TEXT NOT NULL,
    content_hash TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS submissions_assignment ON submissions(assignment_id, submission_id);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY, submission_id TEXT NOT NULL REFERENCES submissions,
    submission_hash TEXT NOT NULL, analyzer_id TEXT NOT NULL, config_hash TEXT NOT NULL,
    attempt_no INTEGER NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL,
    started_at TEXT, finished_at TEXT, error_code TEXT, principal TEXT, request_key TEXT,
    UNIQUE (principal, request_key),
    UNIQUE (submission_id, analyzer_id, config_hash, attempt_no)
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, created_at);
CREATE TABLE IF NOT EXISTS reports (
    job_id TEXT PRIMARY KEY REFERENCES jobs, payload TEXT NOT NULL
);
"""


def _submission(payload: str) -> Submission:
    values = json.loads(payload)
    values["submitted_at"] = datetime.fromisoformat(values["submitted_at"])
    declaration = values["ai_declaration"]
    declaration["tools"] = tuple(declaration["tools"])
    values["ai_declaration"] = AIDeclaration(**declaration)
    return Submission(**values)


def _job(row: sqlite3.Row) -> AnalysisJob:
    values = {name: row[name] for name in AnalysisJob.__dataclass_fields__}
    for field in ("created_at", "started_at", "finished_at"):
        if values[field] is not None:
            values[field] = datetime.fromisoformat(values[field])
    values["status"] = JobStatus(values["status"])
    return AnalysisJob(**values)


class SQLiteStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)

    @contextmanager
    def _db(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=0.25)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def get(self, submission_id: str) -> Submission | None:
        with self._db() as db:
            row = db.execute("SELECT payload FROM submissions WHERE submission_id=?", (submission_id,)).fetchone()
        return _submission(row[0]) if row else None

    @staticmethod
    def _insert_submission(db: sqlite3.Connection, submission: Submission) -> None:
        payload = asdict(submission)
        payload["submitted_at"] = submission.submitted_at.isoformat()
        db.execute("INSERT INTO submissions VALUES (?, ?, ?, ?)", (
            submission.submission_id, submission.assignment_id, submission.content_hash, json.dumps(payload),
        ))

    def add(self, submission: Submission) -> None:
        with self._db(write=True) as db:
            if db.execute("SELECT 1 FROM submissions WHERE submission_id=?", (submission.submission_id,)).fetchone():
                raise KeyError(submission.submission_id)
            self._insert_submission(db, submission)

    def accept(self, submission: Submission) -> bool:
        """Store an immutable submission. Return true only on first receipt."""
        with self._db(write=True) as db:
            row = db.execute("SELECT content_hash FROM submissions WHERE submission_id=?",
                             (submission.submission_id,)).fetchone()
            if row is None:
                self._insert_submission(db, submission)
                return True
            if row[0] != submission.content_hash:
                raise ConflictError([ErrorDetail("id_conflict", "submission_id", "submission ID is already in use")])
            return False

    def __len__(self) -> int:
        with self._db() as db:
            return db.execute("SELECT count(*) FROM submissions").fetchone()[0]

    def __iter__(self) -> Iterator[Submission]:
        with self._db() as db:
            rows = db.execute("SELECT payload FROM submissions ORDER BY rowid").fetchall()
        return (_submission(row[0]) for row in rows)

    def for_assignment(self, assignment_id: str) -> tuple[Submission, ...]:
        with self._db() as db:
            rows = db.execute("SELECT payload FROM submissions WHERE assignment_id=? ORDER BY submission_id",
                              (assignment_id,)).fetchall()
        return tuple(_submission(row[0]) for row in rows)

    def admit(
        self, job: AnalysisJob, queue_limit: int, principal: str | None, request_key: str | None,
    ) -> AnalysisJob:
        identity = (job.submission_id, job.analyzer_id, job.config_hash)
        with self._db(write=True) as db:
            existing = db.execute("SELECT * FROM jobs WHERE principal=? AND request_key=?",
                                  (principal, request_key)).fetchone()
            if existing:
                old = _job(existing)
                if (old.submission_hash, old.analyzer_id, old.config_hash) != (
                    job.submission_hash, job.analyzer_id, job.config_hash,
                ):
                    raise ConflictError([ErrorDetail(
                        "idempotency_conflict", "Idempotency-Key", "key was used with a different analysis request",
                    )])
                return old
            pending = db.execute("SELECT count(*) FROM jobs WHERE status='pending'").fetchone()[0]
            if pending >= queue_limit:
                raise QueueFullError("analysis queue is full")
            attempt = db.execute(
                """SELECT coalesce(max(attempt_no),0)+1 FROM jobs
                   WHERE submission_id=? AND analyzer_id=? AND config_hash=?""", identity,
            ).fetchone()[0]
            db.execute(
                """INSERT INTO jobs(job_id, submission_id, submission_hash, analyzer_id, config_hash,
                                    attempt_no, status, created_at, principal, request_key)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (job.job_id, job.submission_id, job.submission_hash, job.analyzer_id, job.config_hash,
                 attempt, job.status, job.created_at.isoformat(), principal, request_key),
            )
        return replace(job, attempt_no=attempt)

    def job(self, job_id: str) -> AnalysisJob:
        with self._db() as db:
            row = db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return _job(row)

    def next_pending(self) -> AnalysisJob | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM jobs WHERE status='pending' ORDER BY rowid LIMIT 1").fetchone()
        return _job(row) if row else None

    def transition(self, before: AnalysisJob, after: AnalysisJob, report: AnalysisReport | None = None) -> None:
        if (after.status is JobStatus.SUCCEEDED) != (report is not None):
            raise ValueError("a successful job requires a report")
        with self._db(write=True) as db:
            if report is not None:
                db.execute("INSERT INTO reports VALUES (?, ?)", (after.job_id, json.dumps(report.to_dict())))
            update = db.execute(
                """UPDATE jobs SET status=?, started_at=?, finished_at=?, error_code=? WHERE job_id=? AND status=?""",
                (after.status, after.started_at.isoformat() if after.started_at else None,
                 after.finished_at.isoformat() if after.finished_at else None, after.error_code,
                 after.job_id, before.status),
            )
            if update.rowcount != 1:
                raise RuntimeError("job changed during transition")

    def recover(self) -> None:
        with self._db(write=True) as db:
            db.execute("""UPDATE jobs SET status='failed', error_code='interrupted', finished_at=?
                          WHERE status='running'""", (datetime.now(UTC).isoformat(),))

    def report(self, job_id: str) -> AnalysisReport | None:
        with self._db() as db:
            row = db.execute("SELECT payload FROM reports WHERE job_id=?", (job_id,)).fetchone()
        return AnalysisReport.from_dict(json.loads(row[0])) if row else None

    def reports(self, submission_id: str) -> list[tuple[str, AnalysisReport]]:
        with self._db() as db:
            rows = db.execute(
                """SELECT reports.job_id, reports.payload FROM reports JOIN jobs USING(job_id)
                   WHERE jobs.submission_id=? ORDER BY jobs.rowid""", (submission_id,),
            ).fetchall()
        return [(row[0], AnalysisReport.from_dict(json.loads(row[1]))) for row in rows]
