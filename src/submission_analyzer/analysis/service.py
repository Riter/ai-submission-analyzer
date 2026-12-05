"""Central analysis service.

Runs every configured analyzer on every submission through the common
:class:`Analyzer` contract. It knows analyzers only by id (via the registry)
and never branches on a concrete analyzer class.
"""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256

from submission_analyzer.analysis.registry import AnalyzerRegistry
from submission_analyzer.analyzers import AnalysisContext, Analyzer, SubmissionReader
from submission_analyzer.analyzers.base import AnalysisControl
from submission_analyzer.core.config import ProcessingConfig, config_hash
from submission_analyzer.core.errors import InvalidEvidenceError
from submission_analyzer.core.models import Assignment, Submission
from submission_analyzer.core.reports import AnalysisReport, ReportStatus, invalid_evidence


class AnalysisService:
    def __init__(
        self,
        registry: AnalyzerRegistry,
        config: ProcessingConfig,
        assignments: Mapping[str, Assignment],
        submissions: SubmissionReader,
        *, revision: str | None = None, compatible_revision: str | None = None,
    ) -> None:
        # Unknown analyzer ids fail here, before any submission is processed.
        self._analyzers: tuple[Analyzer, ...] = tuple(registry.create(a, config) for a in config.analyzers)
        self._by_id = {analyzer.analyzer_id: analyzer for analyzer in self._analyzers}
        self._config = config
        base = config_hash(config)
        self._config_hash = base if revision is None else "sha256:" + sha256(f"{base}:{revision}".encode()).hexdigest()
        self._compatible_hash = (
            "sha256:" + sha256(f"{base}:{compatible_revision}".encode()).hexdigest()
            if compatible_revision is not None else None
        )
        self._assignments = assignments
        self._submissions = submissions

    @property
    def config_hash(self) -> str:
        return self._config_hash

    def analyze(self, submission: Submission) -> list[AnalysisReport]:
        """Run all analyzers on one submission.

        A failing analyzer yields a ``failed`` report with ``processing_error``;
        the other analyzers still run.
        """
        assignment = self._assignments.get(submission.assignment_id)
        if assignment is None:
            return [
                self._failed(a, submission, f"assignment '{submission.assignment_id}' is not loaded")
                for a in self._analyzers
            ]
        context = AnalysisContext(assignment, self._submissions, self._config, self._config_hash)
        return [self._run(analyzer, submission, context) for analyzer in self._analyzers]

    def analyze_all(self) -> list[AnalysisReport]:
        return [report for submission in self._submissions for report in self.analyze(submission)]

    @property
    def analyzer_ids(self) -> tuple[str, ...]:
        return tuple(self._by_id)

    @property
    def compatible_hash(self) -> str | None:
        return self._compatible_hash

    def supports_config(self, value: str) -> bool:
        return value in (self._config_hash, self._compatible_hash)

    def analyzer_version(self, analyzer_id: str) -> str:
        analyzer = self._by_id.get(analyzer_id)
        return analyzer.analyzer_version if analyzer is not None else "unknown"

    def analyze_one(
        self, submission: Submission, analyzer_id: str, control: AnalysisControl, config_hash_override: str | None = None
    ) -> AnalysisReport:
        """Run one analyzer and let the job executor classify adapter exceptions."""
        analyzer = self._by_id[analyzer_id]
        assignment = self._assignments.get(submission.assignment_id)
        if assignment is None:
            return self._failed(analyzer, submission, f"assignment '{submission.assignment_id}' is not loaded")
        context = AnalysisContext(
            assignment, self._submissions, self._config, config_hash_override or self._config_hash, control,
        )
        control.checkpoint()
        return self._checked_report(analyzer, submission, context)

    def _run(self, analyzer: Analyzer, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        try:
            return self._checked_report(analyzer, submission, context)
        except Exception as exc:  # noqa: BLE001 — isolate any analyzer failure
            return self._failed(analyzer, submission, f"{type(exc).__name__}: {exc}")

    def _checked_report(self, analyzer: Analyzer, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        report = analyzer.analyze(submission, context)
        if not isinstance(report, AnalysisReport):
            return self._failed(analyzer, submission, f"analyzer returned {type(report).__name__}, not AnalysisReport")
        if (report.analyzer_id, report.submission_id) != (analyzer.analyzer_id, submission.submission_id):
            return self._failed(analyzer, submission, "report does not belong to this analyzer/submission")
        if (report.config_hash, report.content_hash) != (context.config_hash, submission.content_hash):
            return self._failed(analyzer, submission, "report hashes do not match the analysis input")
        problems = invalid_evidence(report, submission)
        if problems:
            raise InvalidEvidenceError("invalid evidence: " + "; ".join(problems))
        return report

    def _failed(self, analyzer: Analyzer, submission: Submission, error: str) -> AnalysisReport:
        return AnalysisReport(
            submission_id=submission.submission_id,
            content_hash=submission.content_hash,
            analyzer_id=analyzer.analyzer_id,
            analyzer_version=analyzer.analyzer_version,
            config_hash=self._config_hash,
            status=ReportStatus.FAILED,
            processing_error=error,
        )
