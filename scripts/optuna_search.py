"""Étude Optuna courte (10 trials) sur un SVM, chaque trial = run MLflow imbriqué.

Le meilleur jeu d'hyperparamètres est écrit dans reports/optuna_best.json, puis
ré-entraîné via le pipeline ZenML (export v2) :
    python pipelines/training_pipeline.py --model-type svm --param C=... --param gamma=... \
        --run-name optuna-best --export-version v2
"""
import json
import sys
from pathlib import Path

import mlflow
import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bcmlops.config import ROOT, load_params  # noqa: E402
from bcmlops.data import load_dataset, split  # noqa: E402
from bcmlops.model import build_model  # noqa: E402
from bcmlops.tracking import data_version, git_commit, setup_mlflow  # noqa: E402

P = load_params()
df = load_dataset(ROOT / P["data"]["raw_path"])
X_train, X_test, y_train, y_test = split(df, P["data"]["test_size"], P["data"]["random_state"])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def objective(trial: optuna.Trial) -> float:
    params = {
        "C": trial.suggest_float("C", 1e-2, 1e2, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 1e-1, log=True),
        "kernel": "rbf",
    }
    with mlflow.start_run(run_name=f"optuna-trial-{trial.number:02d}", nested=True):
        mlflow.set_tags({"source": "optuna", "git_commit": git_commit(),
                         "data_version": data_version(P["data"]["raw_path"])})
        mlflow.log_params({"model_type": "svm", **params})
        # objectif = F1 moyen en validation croisée (le test set reste intact)
        score = cross_val_score(build_model("svm", params), X_train, y_train,
                                scoring="f1", cv=cv).mean()
        mlflow.log_metric("cv_f1", round(float(score), 4))
    return score


if __name__ == "__main__":
    setup_mlflow(P["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="optuna-study-svm") as parent:
        mlflow.set_tag("source", "optuna")
        study = optuna.create_study(direction="maximize", study_name="svm-f1",
                                    sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=P["optuna"]["n_trials"])
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_cv_f1", round(study.best_value, 4))
        fig = optuna.visualization.matplotlib.plot_optimization_history(study).figure
        fig.set_size_inches(6, 3.5)
        fig.tight_layout()
        mlflow.log_figure(fig, "optuna_history.png")
        fig.savefig(ROOT / "reports/figures/optuna_history.png", dpi=150)

    best = {"best_params": study.best_params, "best_cv_f1": round(study.best_value, 4),
            "parent_run_id": parent.info.run_id}
    (ROOT / "reports/optuna_best.json").write_text(json.dumps(best, indent=2))
    print(json.dumps(best, indent=2))
