"""Données : UCI Breast Cancer Wisconsin (Diagnostic), 569 patientes, 30 features.

La cible est recodée pour que la classe positive soit la tumeur maligne (1).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

TARGET = "malignant"


def export_raw_dataset(path: str | Path) -> Path:
    """Écrit le CSV brut (utilisé une seule fois, ensuite c'est DVC qui versionne)."""
    ds = load_breast_cancer(as_frame=True)
    df = ds.frame.copy()
    df.columns = [c.replace(" ", "_") for c in df.columns]
    df[TARGET] = (df.pop("target") == 0).astype(int)  # 0 = malignant dans sklearn
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_dataset(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Colonne cible '{TARGET}' absente de {path}")
    return df


def split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


FEATURES: list[str] = [
    c.replace(" ", "_") for c in load_breast_cancer().feature_names
]
