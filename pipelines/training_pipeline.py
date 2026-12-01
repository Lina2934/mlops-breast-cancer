"""Pipeline ZenML : data -> train -> eval -> export.

Exemples :
    python pipelines/training_pipeline.py                          # baseline (params.yaml)
    python pipelines/training_pipeline.py --model-type rf --param n_estimators=200
    python pipelines/training_pipeline.py --smoke                  # run CT rapide (subset)
    python pipelines/training_pipeline.py --export-version v2 --model-type svm --param C=3.2
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Annotated, Tuple

import pandas as pd
from sklearn.pipeline import Pipeline as SkPipeline
from zenml import pipeline, step

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bcmlops.config import ROOT, load_params  # noqa: E402
from bcmlops.data import TARGET, load_dataset, split  # noqa: E402
from bcmlops.tracking import export_model, setup_mlflow, train_and_log  # noqa: E402


@step
def load_data(raw_path: str, smoke: bool = False) -> Annotated[pd.DataFrame, "dataset"]:
    df = load_dataset(ROOT / raw_path)
    if smoke:  # run "smoke" de CT : sous-échantillon stratifié
        df = df.groupby(TARGET, group_keys=False).sample(frac=0.4, random_state=0)
    return df


@step
def split_data(df: pd.DataFrame, test_size: float, random_state: int) -> Tuple[
    Annotated[pd.DataFrame, "X_train"], Annotated[pd.DataFrame, "X_test"],
    Annotated[pd.Series, "y_train"], Annotated[pd.Series, "y_test"],
]:
    X_train, X_test, y_train, y_test = split(df, test_size, random_state)
    return X_train, X_test, y_train, y_test


@step(enable_cache=False)
def train_eval(
    X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series,
    model_type: str, params: dict, run_name: str, raw_path: str, experiment: str,
) -> Tuple[Annotated[SkPipeline, "model"], Annotated[dict, "metrics"],
           Annotated[str, "mlflow_run_id"]]:
    setup_mlflow(experiment)
    from zenml import get_step_context
    zen_run = get_step_context().pipeline_run.name
    model, metrics, run_id = train_and_log(
        X_train, X_test, y_train, y_test, model_type=model_type, params=params,
        run_name=run_name, raw_path=raw_path, tags={"zenml_run": zen_run, "source": "zenml"},
    )
    print(f"[train_eval] {run_name}: {json.dumps(metrics)}")
    return model, metrics, run_id


@step(enable_cache=False)
def export(model: SkPipeline, metrics: dict, run_id: str, version: str, raw_path: str,
           model_type: str, params: dict, min_f1: float = 0.90) -> Annotated[str, "export_path"]:
    """Quality gate : on n'exporte que si F1 >= min_f1."""
    if not version:
        return "not-exported"
    if metrics["f1"] < min_f1:
        raise RuntimeError(f"Quality gate KO : F1={metrics['f1']} < {min_f1}")
    path = export_model(model, metrics, run_id=run_id, version=version, raw_path=raw_path,
                        model_type=model_type, params=params)
    return str(path)


@pipeline(enable_cache=True)
def training_pipeline(raw_path: str, test_size: float, random_state: int, model_type: str,
                      params: dict, run_name: str, experiment: str, version: str = "",
                      smoke: bool = False):
    df = load_data(raw_path, smoke)
    X_train, X_test, y_train, y_test = split_data(df, test_size, random_state)
    model, metrics, run_id = train_eval(X_train, X_test, y_train, y_test, model_type, params,
                                 run_name, raw_path, experiment)
    export(model, metrics, run_id, version, raw_path, model_type, params,
           min_f1=0.5 if smoke else 0.90)


def _parse_kv(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        out[k] = v
    return out


def main():
    p = load_params()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-type", default=p["train"]["model_type"])
    ap.add_argument("--param", action="append", help="hyperparamètre k=v (répétable)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--export-version", default="", help="ex. v1, v2 : exporte le modèle")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    params = _parse_kv(a.param) if a.param else (
        p["train"]["params"] if a.model_type == p["train"]["model_type"] else {})
    run_name = a.run_name or ("smoke" if a.smoke else f"{a.model_type}-" + "-".join(
        f"{k}{v}" for k, v in params.items()) or a.model_type)
    training_pipeline.with_options(run_name=f"bc-{run_name}-{{date}}-{{time}}")(
        raw_path=p["data"]["raw_path"], test_size=p["data"]["test_size"],
        random_state=p["data"]["random_state"], model_type=a.model_type, params=params,
        run_name=run_name, experiment=p["mlflow"]["experiment_name"],
        version=a.export_version, smoke=a.smoke,
    )


if __name__ == "__main__":
    main()
