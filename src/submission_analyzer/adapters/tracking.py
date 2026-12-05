"""MLflow adapter: stores experiment parameters, metrics, split artifacts and the model.

The tracking store is a local SQLite database with artifacts next to it
(``<store>/mlflow.db``, ``<store>/artifacts``); nothing leaves the machine.
The domain (``evaluation``) does not import MLflow.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from submission_analyzer.evaluation.experiment import ExperimentResult

EXPERIMENT_NAME = "lab2-review-required"


@dataclass(frozen=True, slots=True)
class LoggedRun:
    run_id: str
    model_uri: str
    tracking_uri: str


def tracking_uri(store: Path) -> str:
    return f"sqlite:///{store.resolve() / 'mlflow.db'}"


def _mlflow(store: Path) -> Any:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    store.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri(store))
    return mlflow


def log_experiment(
    result: ExperimentResult,
    store: Path,
    artifacts: Sequence[Path],
    *,
    run_name: str | None = None,
) -> LoggedRun:
    """Log one experiment run; ``artifacts`` (split, pairs, ...) are stored under ``data/``."""
    mlflow = _mlflow(store)
    import mlflow.sklearn as mlflow_sklearn

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    experiment_id = (
        experiment.experiment_id
        if experiment is not None
        else mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=(store.resolve() / "artifacts").as_uri())
    )
    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name) as run:
        mlflow.log_params({key: str(value) for key, value in result.params.items()})
        mlflow.log_metrics(result.metrics())
        for path in artifacts:
            mlflow.log_artifact(str(path), artifact_path="data")
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "experiment.json"
            report.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            mlflow.log_artifact(str(report))
        info = mlflow_sklearn.log_model(result.classifier.estimator, name="model")
        mlflow.set_tag("feature_schema_version", result.classifier.feature_schema)
        mlflow.set_tag("model_uri", info.model_uri)
    return LoggedRun(run.info.run_id, info.model_uri, tracking_uri(store))


def load_run(store: Path, run_id: str) -> tuple[dict[str, str], dict[str, float], Any]:
    """Parameters, metrics and the logged estimator of a run (for reproducibility checks)."""
    mlflow = _mlflow(store)
    import mlflow.sklearn as mlflow_sklearn

    run = mlflow.get_run(run_id)
    model = mlflow_sklearn.load_model(run.data.tags["model_uri"])
    return dict(run.data.params), dict(run.data.metrics), model


def load_serving_model(
    store: Path, run_id: str, expected: dict[str, str], *,
    now: datetime | None = None, max_age_days: int = 90,
) -> tuple[Any, str, str, datetime]:
    """Use a trusted, locally stored model whose run matches the inference inputs."""
    from urllib.parse import unquote, urlparse

    from submission_analyzer.core.errors import ModelCompatibilityError, ModelUnavailableError

    if not (store / "mlflow.db").is_file():
        raise ModelUnavailableError("local store unavailable")
    mlflow = _mlflow(store)
    import mlflow.sklearn as mlflow_sklearn

    run = mlflow.get_run(run_id)
    schema = expected["feature_schema_version"]
    if run.data.tags.get("feature_schema_version") != schema or run.data.params.get("feature_schema_version") != schema:
        raise ModelCompatibilityError("feature_schema_mismatch")
    expires_at = datetime.fromtimestamp(run.info.start_time / 1000, UTC) + timedelta(days=max_age_days)
    if (
        run.info.status != "FINISHED" or any(run.data.params.get(k) != v for k, v in expected.items())
        or (now or datetime.now(UTC)) > expires_at
    ):
        raise ModelCompatibilityError("stale_artifact")
    model_uri = run.data.tags.get("model_uri", "")
    if not model_uri.startswith("models:/m-"):
        raise ModelCompatibilityError("stale_artifact")
    model = mlflow.get_logged_model(model_uri.removeprefix("models:/"))
    if model.source_run_id != run.info.run_id:
        raise ModelCompatibilityError("stale_artifact")
    uri = urlparse(model.artifact_location)
    model_path = Path(unquote(uri.path)) if uri.scheme == "file" else Path(model.artifact_location)
    if (
        uri.scheme not in ("", "file") or uri.netloc or not model_path.is_absolute()
        or not model_path.resolve().is_relative_to(store.resolve())
    ):
        raise ModelCompatibilityError("stale_artifact")
    if not model_path.is_dir():
        raise ModelUnavailableError("local model artifact unavailable")
    return (
        mlflow_sklearn.load_model(str(model_path)), model.model_id,
        f"http://127.0.0.1:5000/#/experiments/{run.info.experiment_id}/runs/{run.info.run_id}",
        expires_at,
    )
