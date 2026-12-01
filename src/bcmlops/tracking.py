"""Entraînement + traçabilité MLflow (Git commit, version DVC des données, paramètres, métriques, artefacts)."""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import yaml
from mlflow.models import infer_signature

from .config import ROOT
from .model import as_float_dict, build_model, confusion_figure, evaluate


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # dans un conteneur sans .git : commit transmis par variable d'env
        return os.getenv("GIT_COMMIT") or os.getenv("CI_COMMIT_SHORT_SHA", "unknown")


def data_version(raw_path: str) -> str:
    """md5 du dataset tel qu'enregistré dans le fichier .dvc (= version des données)."""
    dvc_file = ROOT / f"{raw_path}.dvc"
    if dvc_file.exists():
        meta = yaml.safe_load(dvc_file.read_text())
        return meta["outs"][0]["md5"]
    return "untracked"


def setup_mlflow(experiment_name: str) -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment(experiment_name)


def train_and_log(
    X_train, X_test, y_train, y_test, *, model_type: str, params: dict,
    run_name: str, raw_path: str, tags: dict | None = None, seed: int = 42,
    nested: bool = False,
):
    """Entraîne un modèle, logue tout dans MLflow et renvoie (modèle, métriques, run_id)."""
    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        mlflow.set_tags({
            "git_commit": git_commit(),
            "data_version": data_version(raw_path),
            "model_type": model_type,
            **(tags or {}),
        })
        mlflow.log_params({"model_type": model_type, **params, "seed": seed})
        mlflow.log_param("n_train", len(X_train))

        model = build_model(model_type, params, seed)
        model.fit(X_train, y_train)
        metrics = as_float_dict(evaluate(model, X_test, y_test))
        mlflow.log_metrics(metrics)

        fig = confusion_figure(model, X_test, y_test, f"{run_name} – F1={metrics['f1']:.3f}")
        mlflow.log_figure(fig, "confusion_matrix.png")
        mlflow.sklearn.log_model(
            model, name="model",
            signature=infer_signature(X_test, model.predict(X_test)),
            input_example=X_test.head(2),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        return model, metrics, run.info.run_id


def export_model(model, metrics: dict, *, run_id: str, version: str, raw_path: str,
                 model_type: str, params: dict, out_dir: str | Path = "models") -> Path:
    """Export « backend-indépendant » : un joblib + un metadata.json lus par l'API."""
    out = ROOT / out_dir / version
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    meta = {
        "version": version,
        "model_type": model_type,
        "params": params,
        "metrics": metrics,
        "mlflow_run_id": run_id,
        "git_commit": git_commit(),
        "data_version": data_version(raw_path),
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return out
