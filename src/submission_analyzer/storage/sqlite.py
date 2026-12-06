"""Local SQLite storage for the single-process analysis service."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from submission_analyzer.analysis.executor import AnalysisJob, JobStatus, QueueFullError
from submission_analyzer.core.decisions import DecisionOutcome, TeacherDecision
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
    for field in ("created_at", "started_at", "finished_at", "available_at"):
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
        self._migrate()

    def _migrate(self) -> None:
        with self._db(write=True) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1, 2):
                raise ValueError("unsupported SQLite schema version")
            if version == 0:
                db.execute("ALTER TABLE jobs ADD COLUMN execution_attempt_no INTEGER NOT NULL DEFAULT 0")
                db.execute("ALTER TABLE jobs ADD COLUMN available_at TEXT")
                db.execute("ALTER TABLE jobs ADD COLUMN fallback_reason TEXT")
                db.execute("ALTER TABLE jobs ADD COLUMN correlation_id TEXT NOT NULL DEFAULT ''")
                db.execute("UPDATE jobs SET correlation_id=job_id")
                db.execute("""
                    CREATE TABLE executions (
                        job_id TEXT NOT NULL REFERENCES jobs, execution_no INTEGER NOT NULL,
                        analyzer_id TEXT NOT NULL, analyzer_version TEXT NOT NULL,
                        status TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT, error_code TEXT,
                        PRIMARY KEY (job_id, execution_no)
                    )
                """)
                # Lab 3 recorded only the current execution. Preserve what is known for legacy running jobs.
                db.execute("""INSERT INTO executions
                    SELECT job_id, 1, analyzer_id, 'unknown', 'running', coalesce(started_at, created_at), NULL, NULL
                    FROM jobs WHERE status='running'""")
                db.execute("UPDATE jobs SET execution_attempt_no=1 WHERE status='running'")

            if version < 2:
                db.execute("""
                    CREATE TABLE teacher_decisions (
                        decision_id TEXT PRIMARY KEY,
                        report_id TEXT NOT NULL REFERENCES reports(job_id),
                        teacher_id TEXT NOT NULL,
                        outcome TEXT NOT NULL CHECK(outcome IN ('no_issue', 'needs_clarification', 'policy_violation')),
                        rationale TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                """)
                db.execute("CREATE INDEX decisions_by_report ON teacher_decisions(report_id)")
                db.execute("PRAGMA user_version=2")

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
        self, job: AnalysisJob, queue_limit: int, principal: str | None, request_key: str | None, *,
        compatible_hash: str | None = None,
    ) -> AnalysisJob:
        identity = (job.submission_id, job.analyzer_id, job.config_hash)
        with self._db(write=True) as db:
            existing = db.execute("SELECT * FROM jobs WHERE principal=? AND request_key=?",
                                  (principal, request_key)).fetchone()
            if existing:
                old = _job(existing)
                if ((old.submission_hash, old.analyzer_id) != (job.submission_hash, job.analyzer_id)
                    or old.config_hash not in (job.config_hash, compatible_hash)):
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
                                    attempt_no, status, created_at, principal, request_key, correlation_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (job.job_id, job.submission_id, job.submission_hash, job.analyzer_id, job.config_hash,
                 attempt, job.status, job.created_at.isoformat(), principal, request_key, job.correlation_id),
            )
        return replace(job, attempt_no=attempt)

    def job(self, job_id: str) -> AnalysisJob:
        with self._db() as db:
            row = db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return _job(row)

    def pending(self) -> list[AnalysisJob]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM jobs WHERE status='pending' ORDER BY rowid").fetchall()
        return [_job(row) for row in rows]

    def running(self) -> list[AnalysisJob]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM jobs WHERE status='running' ORDER BY rowid").fetchall()
        return [_job(row) for row in rows]

    def transition(
        self, before: AnalysisJob, after: AnalysisJob, report: AnalysisReport | None = None, *,
        analyzer_id: str | None = None, analyzer_version: str = "unknown",
        execution_finished_at: datetime | None = None, execution_status: JobStatus | None = None,
        execution_error: str | None = None,
    ) -> AnalysisJob:
        if (after.status is JobStatus.SUCCEEDED) != (report is not None):
            raise ValueError("a successful job requires a report")
        with self._db(write=True) as db:
            current = _job(db.execute("SELECT * FROM jobs WHERE job_id=?", (after.job_id,)).fetchone())
            if (report is not None and current.status is JobStatus.SUCCEEDED
                    and current.execution_attempt_no == after.execution_attempt_no):
                return current
            if (current.status, current.execution_attempt_no) != (before.status, before.execution_attempt_no):
                raise RuntimeError("job changed during transition")
            if report is not None:
                db.execute("INSERT INTO reports VALUES (?, ?)", (after.job_id, json.dumps(report.to_dict())))
            db.execute(
                """UPDATE jobs SET status=?, started_at=?, finished_at=?, error_code=?, execution_attempt_no=?,
                   available_at=?, fallback_reason=? WHERE job_id=?""",
                (after.status, after.started_at.isoformat() if after.started_at else None,
                 after.finished_at.isoformat() if after.finished_at else None, after.error_code,
                 after.execution_attempt_no, after.available_at.isoformat() if after.available_at else None,
                 after.fallback_reason, after.job_id),
            )
            if after.status is JobStatus.RUNNING:
                assert after.started_at is not None
                db.execute("INSERT INTO executions VALUES (?, ?, ?, ?, ?, ?, NULL, NULL)",
                           (after.job_id, after.execution_attempt_no, analyzer_id or after.analyzer_id,
                            analyzer_version, "running", after.started_at.isoformat()))
            elif before.status is JobStatus.RUNNING:
                ended = execution_finished_at or after.finished_at
                assert ended is not None
                db.execute("""UPDATE executions SET status=?, finished_at=?, error_code=?
                              WHERE job_id=? AND execution_no=? AND status='running'""",
                           (execution_status or after.status, ended.isoformat(), execution_error or after.error_code,
                            after.job_id, before.execution_attempt_no))
        return after

    def diagnostics(self) -> dict:
        with self._db() as db:
            statuses = dict(db.execute("SELECT status, count(*) FROM jobs GROUP BY status"))
            durations = [
                (datetime.fromisoformat(row[1]) - datetime.fromisoformat(row[0])).total_seconds() * 1000
                for row in db.execute("SELECT created_at, finished_at FROM jobs WHERE finished_at IS NOT NULL")
            ]
            retries = db.execute(
                """SELECT count(*) FROM executions JOIN jobs USING(job_id)
                   WHERE execution_no > 1 AND executions.analyzer_id=jobs.analyzer_id"""
            ).fetchone()[0]
        return {"statuses": statuses, "median_duration_ms": round(median(durations), 3) if durations else None,
                "retries": retries}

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


    def report_submission_id(self, report_id: str) -> str | None:
        with self._db() as db:
            row = db.execute(
                "SELECT jobs.submission_id FROM reports JOIN jobs USING(job_id) WHERE reports.job_id=?",
                (report_id,),
            ).fetchone()
        return row[0] if row else None

    def add_decision(self, decision: TeacherDecision) -> None:
        with self._db(write=True) as db:
            db.execute("INSERT INTO teacher_decisions VALUES (?, ?, ?, ?, ?, ?)", (
                decision.decision_id, decision.report_id, decision.teacher_id, decision.outcome,
                decision.rationale, decision.created_at.isoformat(),
            ))

    def decisions(self, report_id: str, *, latest: bool = False) -> list[TeacherDecision]:
        order = "DESC LIMIT 1" if latest else "ASC"
        with self._db() as db:
            rows = db.execute(
                f"SELECT * FROM teacher_decisions WHERE report_id=? ORDER BY rowid {order}", (report_id,),
            ).fetchall()
        return [
            TeacherDecision(
                row["decision_id"], row["report_id"], row["teacher_id"], DecisionOutcome(row["outcome"]),
                row["rationale"], datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        ]
