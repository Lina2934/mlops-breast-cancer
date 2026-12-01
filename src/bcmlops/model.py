"""Fabrique de modèles + évaluation."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_model(model_type: str, params: dict | None = None, seed: int = 42) -> Pipeline:
    params = dict(params or {})
    if model_type == "logreg":
        clf = LogisticRegression(random_state=seed, **params)
    elif model_type == "rf":
        clf = RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
    elif model_type == "svm":
        clf = SVC(probability=True, random_state=seed, **params)
    else:
        raise ValueError(f"model_type inconnu : {model_type}")
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def evaluate(model, X_test, y_test) -> dict[str, float]:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "f1": f1_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def confusion_figure(model, X_test, y_test, title: str = ""):
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=["benign", "malignant"], ax=ax,
        colorbar=False, cmap="Blues",
    )
    ax.set_title(title or "Matrice de confusion")
    fig.tight_layout()
    return fig


def as_float_dict(d: dict) -> dict[str, float]:
    return {k: float(np.round(v, 4)) for k, v in d.items()}
