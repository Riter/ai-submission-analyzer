"""Build a trusted local MLflow release bundle and measure serving parity."""

from __future__ import annotations

import argparse
import json
import platform
import sqlite3
import tarfile
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Event
from time import perf_counter

from submission_analyzer.adapters.corpus import CORPUS_FILES, load_corpus
from submission_analyzer.adapters.local_analysis import local_analysis
from submission_analyzer.adapters.tracking import log_experiment
from submission_analyzer.analyzers.base import AnalysisControl
from submission_analyzer.analyzers.pair_review import BASELINE_ID, MODEL_ID
from submission_analyzer.core.config import load_config
from submission_analyzer.core.corpus import SplitName
from submission_analyzer.core.hashing import file_sha256
from submission_analyzer.evaluation.experiment import run_experiment
from submission_analyzer.evaluation.metrics import evaluate
from submission_analyzer.ingestion.validation import validate_record
from submission_analyzer.storage.sqlite import SQLiteStore


class PairStore(SQLiteStore):
    """Supply exactly one comparison submission for each evaluation pair."""

    def for_assignment(self, assignment_id):
        assert self.candidate.assignment_id == assignment_id
        return (self.candidate,)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path("/mlflow/release-1.0"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.store / "mlflow.db").exists():
        parser.error("model export requires a fresh MLflow store")
    args.output.mkdir(parents=True, exist_ok=True)
    directory = Path("datasets/lab2")
    config = load_config(Path("configs/default.toml"))
    corpus = load_corpus(directory, config.similarity)
    result = run_experiment(corpus.index, corpus.pairs, corpus.split, config, inputs=corpus.file_hashes)
    run = log_experiment(result, args.store, [directory / name for name in CORPUS_FILES], run_name="release-1.0")
    pairs = [pair for pair in corpus.pairs if pair.split is SplitName.EVAL]
    with (directory / "submissions.jsonl").open() as src:
        submissions = {record["submission_id"]: validate_record(record) for record in map(json.loads, src)}
    control = AnalysisControl(Event(), BoundedSemaphore(2))
    comparison = {}
    with TemporaryDirectory() as tmp:
        store = PairStore(Path(tmp) / "inference.db")
        service = local_analysis(store, config, directory, args.store, run.run_id)
        for analyzer_id in (BASELINE_ID, MODEL_ID):
            times = []
            for _ in range(3):
                start = perf_counter()
                predictions = []
                for pair in pairs:
                    store.candidate = submissions[pair.b]
                    report = service.analyze_one(submissions[pair.a], analyzer_id, control)
                    predictions.append(report.review_required)
                times.append(perf_counter() - start)
            reference = result.decisions[analyzer_id]
            comparison[analyzer_id] = {
                "lab2": next(entry.eval.to_dict() for entry in result.detectors if entry.detector_id == analyzer_id),
                "release": evaluate([pair.is_derived for pair in pairs], predictions).to_dict(),
                "changed_pairs": [[pair.a, pair.b] for pair, before, after in zip(pairs, reference, predictions, strict=True)
                                  if before.review_required != after],
                "median_wall_seconds": round(median(times), 6),
            }

    archive = args.output / "mlflow-release-1.0.tar.gz"
    with TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / "mlflow.db"
        with sqlite3.connect(args.store / "mlflow.db") as source, sqlite3.connect(snapshot) as backup:
            source.backup(backup)
        with tarfile.open(archive, "w:gz") as package:
            package.add(snapshot, arcname="mlflow.db")
            package.add(args.store / "artifacts", arcname="artifacts")
    model_id = run.model_uri.removeprefix("models:/")
    model_dir = args.store / "artifacts" / "models" / model_id / "artifacts"
    manifest = {
        "run_id": run.run_id, "model_id": model_id, "feature_schema_version": config.feature_schema_version,
        "seed": config.experiment.seed, "corpus": corpus.file_hashes,
        "model_files": {str(p.relative_to(model_dir)): file_sha256(p)
                        for p in sorted(model_dir.rglob("*")) if p.is_file()},
        "archive_sha256": file_sha256(archive), "dependency_lock_sha256": file_sha256(Path("uv.lock")),
        "python": platform.python_version(), "platform": platform.platform(), "repeats": 3,
        "regression": comparison,
    }
    (args.output / "release-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
