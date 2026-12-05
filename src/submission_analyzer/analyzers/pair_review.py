"""Pair-based analysis of one submission against its assignment snapshot."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext

from submission_analyzer.analyzers.base import AnalysisContext, build_report
from submission_analyzer.core.errors import (
    ModelCompatibilityError, ModelOutputError, ModelTimeoutError, ModelUnavailableError,
)
from submission_analyzer.core.models import Submission
from submission_analyzer.core.reports import AnalysisReport, Evidence
from submission_analyzer.evaluation.classifier import (
    DECISION_THRESHOLD, ClassifierOutputError, ProbabilityEstimator, predict_probabilities,
)
from submission_analyzer.similarity.features import extract_features
from submission_analyzer.similarity.methods import JaccardMethod, SimilarityMethod
from submission_analyzer.similarity.pair_features import PAIR_FEATURE_SCHEMA, pair_features
from submission_analyzer.similarity.pairs import compare

BASELINE_ID = "threshold:jaccard"
MODEL_ID = "classifier:logistic_regression"


class PairReviewAnalyzer:
    analyzer_version = "1.0.0"

    def __init__(
        self, analyzer_id: str, candidates: Callable[[str], Sequence[Submission]],
        methods: Sequence[SimilarityMethod], threshold: float, index_version: str,
        *, estimator: ProbabilityEstimator | None = None, model_version: str | None = None,
        run_url: str | None = None,
        model_loader: Callable[[], tuple[ProbabilityEstimator, str, str]] | None = None,
        max_input_bytes: int = 65536,
    ) -> None:
        self.analyzer_id = analyzer_id
        self._candidates = candidates
        self._methods = methods
        self._threshold = threshold
        self._index_version = index_version
        self._estimator = estimator
        self._model_version = model_version
        self._run_url = run_url
        self._model_loader = model_loader
        self._max_input_bytes = max_input_bytes
        self._jaccard = JaccardMethod()

    def _model_decision(
        self, estimator: ProbabilityEstimator, features: Mapping[str, float | None], context: AnalysisContext,
    ) -> bool:
        with context.control.model_slots if context.control else nullcontext():
            if context.control:
                context.control.checkpoint()
            try:
                (probability,) = predict_probabilities(estimator, [features])
            except ClassifierOutputError as exc:
                raise ModelOutputError("invalid classifier output") from exc
            except TimeoutError as exc:
                raise ModelTimeoutError("classifier timed out") from exc
            except ConnectionError as exc:
                raise ModelUnavailableError("classifier unavailable") from exc
        if probability is None:
            raise ModelOutputError("invalid classifier probability")
        return probability >= DECISION_THRESHOLD

    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        model = self.analyzer_id == MODEL_ID
        estimator, model_version, run_url = self._estimator, self._model_version, self._run_url
        if model:
            self._check_size(submission)
            if self._model_loader is not None:
                try:
                    estimator, model_version, run_url = self._model_loader()
                except TimeoutError as exc:
                    raise ModelTimeoutError("model loading timed out") from exc
            if estimator is None:
                raise ModelUnavailableError("no local model configured")
        candidates = self._candidates(submission.assignment_id)
        template = context.assignment.allowed_template
        cfg = context.config.similarity
        own = extract_features(submission, template, cfg)
        review: bool | None = None
        best_score: float | None = None
        evidence: tuple[Evidence, ...] = ()
        for candidate in candidates:
            if context.control:
                context.control.checkpoint()
            if candidate.submission_id == submission.submission_id or candidate.student_id == submission.student_id:
                continue
            if model:
                self._check_size(candidate)
            other = extract_features(candidate, template, cfg)
            if self.analyzer_id == BASELINE_ID:
                result = compare(own, other, self._jaccard, threshold=self._threshold)
                score, decision = result.score, result.review_required
            else:
                features = pair_features(own, other, self._methods)
                score = features["jaccard"]
                if score is None and features["tfidf_cosine"] is None:
                    continue
                assert estimator is not None
                decision = self._model_decision(estimator, features, context)
            if score is not None and (best_score is None or score > best_score):
                best_score = score
            if decision and not review:
                result = compare(own, other, self._jaccard)
                evidence = result.evidence_a
            if decision is not None:
                review = bool(review or decision)
        return build_report(
            self, submission, context, similarity=best_score, evidence=evidence, review_required=review,
            feature_schema_version=PAIR_FEATURE_SCHEMA, index_version=self._index_version,
            model_version=model_version, mlflow_run_url=run_url,
        )


    def _check_size(self, submission: Submission) -> None:
        if len(submission.text.encode("utf-8")) + len(submission.code.encode("utf-8")) > self._max_input_bytes:
            raise ModelCompatibilityError("input_too_long")
