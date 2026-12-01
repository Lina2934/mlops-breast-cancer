import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bcmlops.data import FEATURES, TARGET, export_raw_dataset, load_dataset, split  # noqa: E402
from bcmlops.model import build_model, evaluate  # noqa: E402


@pytest.fixture(scope="module")
def df(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "bc.csv"
    export_raw_dataset(p)
    return load_dataset(p)


def test_dataset_schema(df):
    assert len(df) == 569
    assert set(FEATURES) | {TARGET} == set(df.columns)
    assert df[TARGET].sum() == 212  # 212 tumeurs malignes


def test_split_is_stratified_and_reproducible(df):
    a = split(df, 0.2, 42)
    b = split(df, 0.2, 42)
    assert a[0].index.equals(b[0].index)
    assert abs(a[2].mean() - a[3].mean()) < 0.02


@pytest.mark.parametrize("model_type", ["logreg", "rf", "svm"])
def test_models_beat_threshold(df, model_type):
    X_tr, X_te, y_tr, y_te = split(df)
    m = build_model(model_type, {"n_estimators": 50} if model_type == "rf" else {})
    m.fit(X_tr, y_tr)
    assert evaluate(m, X_te, y_te)["f1"] > 0.85


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("xgboost")
