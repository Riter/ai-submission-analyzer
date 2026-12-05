"""Compose the HTTP analyzers with versioned local training inputs."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from submission_analyzer.adapters.corpus import load_corpus
from submission_analyzer.analysis.registry import AnalyzerRegistry
from submission_analyzer.analysis.service import AnalysisService
from submission_analyzer.analyzers.pair_review import BASELINE_ID, MODEL_ID, PairReviewAnalyzer
from submission_analyzer.core.config import Mode, ProcessingConfig
from submission_analyzer.core.corpus import SplitName
from submission_analyzer.core.errors import ConfigError
from submission_analyzer.core.hashing import canonical_json
from submission_analyzer.evaluation.dataset import build_pair_rows, fit_methods
from submission_analyzer.evaluation.threshold import ThresholdDetector
from submission_analyzer.similarity.pair_features import PAIR_FEATURE_SCHEMA
from submission_analyzer.storage.sqlite import SQLiteStore


def local_analysis(
    store: SQLiteStore, config: ProcessingConfig, corpus_dir: Path, mlflow_store: Path, run_id: str | None,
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
    estimator = model_version = run_url = None
    if run_id is not None:
        from submission_analyzer.adapters.tracking import load_serving_model

        expected = corpus.file_hashes | {
            "feature_schema_version": PAIR_FEATURE_SCHEMA,
            "classifier": config.experiment.classifier,
            "ngram": str(config.similarity.ngram),
            "normalize_identifiers": str(config.similarity.normalize_identifiers),
            "methods": ",".join(config.similarity.methods),
        }
        estimator, model_version, run_url = load_serving_model(mlflow_store, run_id, expected)

    registry = AnalyzerRegistry()
    registry.register(BASELINE_ID, lambda _: PairReviewAnalyzer(
        BASELINE_ID, store.for_assignment, methods, threshold, index_version,
    ))
    registry.register(MODEL_ID, lambda _: PairReviewAnalyzer(
        MODEL_ID, store.for_assignment, methods, threshold, index_version,
        estimator=estimator, model_version=model_version, run_url=run_url,
    ))
    return AnalysisService(
        registry, replace(config, analyzers=(BASELINE_ID, MODEL_ID)), corpus.assignments, store,
        revision=canonical_json({"index": index_version, "model": model_version, "run": run_url}),
    )
