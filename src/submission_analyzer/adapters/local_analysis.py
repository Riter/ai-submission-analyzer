"""Compose the HTTP analyzers with versioned local training inputs."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from threading import Lock

from submission_analyzer.adapters.corpus import load_corpus
from submission_analyzer.analysis.registry import AnalyzerRegistry
from submission_analyzer.analysis.service import AnalysisService
from submission_analyzer.analyzers.pair_review import BASELINE_ID, MODEL_ID, PairReviewAnalyzer
from submission_analyzer.core.config import Mode, ProcessingConfig
from submission_analyzer.core.corpus import SplitName
from submission_analyzer.core.errors import ConfigError, ModelCompatibilityError, ModelUnavailableError
from submission_analyzer.core.hashing import canonical_json
from submission_analyzer.evaluation.classifier import ProbabilityEstimator
from submission_analyzer.evaluation.dataset import build_pair_rows, fit_methods
from submission_analyzer.evaluation.threshold import ThresholdDetector
from submission_analyzer.similarity.pair_features import PAIR_FEATURE_SCHEMA
from submission_analyzer.storage.sqlite import SQLiteStore


def local_analysis(
    store: SQLiteStore, config: ProcessingConfig, corpus_dir: Path, mlflow_store: Path, run_id: str | None,
    *, max_age_days: int = 90, max_input_bytes: int = 65536,
) -> AnalysisService:
    if config.mode is not Mode.ML or config.feature_schema_version != PAIR_FEATURE_SCHEMA:
        raise ConfigError("the service requires ML mode and the pair-1 feature schema")
    corpus = load_corpus(corpus_dir, config.similarity)
    methods = fit_methods(corpus.index, corpus.split, config.similarity)
    tune_pairs = (pair for pair in corpus.pairs if pair.split is SplitName.TUNE)
    rows = build_pair_rows(corpus.index, tune_pairs, methods)
    baseline = ThresholdDetector("jaccard")
    baseline.fit(rows)
    assert baseline.threshold is not None
    threshold = baseline.threshold
    index_inputs = {"files": corpus.file_hashes, "similarity": config.similarity.to_dict(), "schema": PAIR_FEATURE_SCHEMA}
    index_version = "sha256:" + sha256(canonical_json(index_inputs).encode()).hexdigest()
    if max_age_days < 1 or max_input_bytes < 1:
        raise ConfigError("model age and input limits must be positive")
    expected = corpus.file_hashes | {
        "feature_schema_version": PAIR_FEATURE_SCHEMA,
        "classifier": config.experiment.classifier,
        "ngram": str(config.similarity.ngram),
        "normalize_identifiers": str(config.similarity.normalize_identifiers),
        "methods": ",".join(config.similarity.methods),
    }
    lock = Lock()
    loaded: tuple[ProbabilityEstimator, str, str, datetime] | None = None
    incompatibility: str | None = None

    def model() -> tuple[ProbabilityEstimator, str, str]:
        from submission_analyzer.adapters.tracking import load_serving_model

        nonlocal loaded, incompatibility
        if run_id is None:
            raise ModelUnavailableError("no local model configured")
        with lock:
            if incompatibility is not None:
                raise ModelCompatibilityError(incompatibility)
            if loaded is None:
                try:
                    loaded = load_serving_model(mlflow_store, run_id, expected, max_age_days=max_age_days)
                except ModelCompatibilityError as exc:
                    incompatibility = exc.code
                    raise
                except TimeoutError:
                    raise
                except Exception as exc:
                    raise ModelUnavailableError("local model unavailable") from exc
            estimator, model_version, run_url, expires_at = loaded
            if datetime.now(UTC) > expires_at:
                raise ModelCompatibilityError("stale_artifact")
            return estimator, model_version, run_url

    legacy_revision = None
    if run_id is None:
        legacy_revision = canonical_json({"index": index_version, "model": None, "run": None})
    else:
        try:
            _, model_version, run_url = model()
        except (ModelCompatibilityError, ModelUnavailableError, TimeoutError):
            pass
        else:
            legacy_revision = canonical_json({"index": index_version, "model": model_version, "run": run_url})

    registry = AnalyzerRegistry()
    registry.register(BASELINE_ID, lambda _: PairReviewAnalyzer(
        BASELINE_ID, store.for_assignment, methods, threshold, index_version,
    ))
    registry.register(MODEL_ID, lambda _: PairReviewAnalyzer(
        MODEL_ID, store.for_assignment, methods, threshold, index_version,
        model_loader=model, max_input_bytes=max_input_bytes,
    ))
    return AnalysisService(
        registry, replace(config, analyzers=(BASELINE_ID, MODEL_ID)), corpus.assignments, store,
        revision=canonical_json({
            "index": index_version, "run_id": run_id, "max_age_days": max_age_days, "max_input_bytes": max_input_bytes,
        }),
        compatible_revision=legacy_revision,
    )
