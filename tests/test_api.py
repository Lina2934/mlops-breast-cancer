"""Tests de contrat de l'API (entraîne un mini-modèle temporaire si besoin)."""
import importlib
import json
import sys
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from bcmlops.data import FEATURES, export_raw_dataset, load_dataset, split  # noqa: E402
from bcmlops.model import build_model  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    d = tmp_path_factory.mktemp("model")
    df = load_dataset(export_raw_dataset(d / "bc.csv"))
    X_tr, X_te, y_tr, _ = split(df)
    m = build_model("logreg", {"max_iter": 1000}).fit(X_tr, y_tr)
    joblib.dump(m, d / "model.joblib")
    (d / "metadata.json").write_text(json.dumps({
        "version": "test", "model_type": "logreg", "params": {}, "metrics": {},
        "mlflow_run_id": "-", "git_commit": "-", "data_version": "-"}))
    monkeypatch_module.setenv("MODEL_DIR", str(d))
    import serving.app as app_mod
    importlib.reload(app_mod)
    return TestClient(app_mod.app), X_te


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_health(client):
    c, _ = client
    r = c.get("/health")
    assert r.status_code == 200 and r.json()["model_version"] == "test"


def test_predict_contract(client):
    c, X = client
    r = c.post("/predict", json={"instances": X.head(3).to_dict(orient="records")})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == 3
    assert body["predictions"][0]["label"] in {"benign", "malignant"}
    assert r.headers["X-Model-Version"] == "test"


def test_predict_missing_feature(client):
    c, X = client
    rec = X.head(1).to_dict(orient="records")[0]
    rec.pop(FEATURES[0])
    assert c.post("/predict", json={"instances": [rec]}).status_code == 422


def test_metrics(client):
    c, _ = client
    assert "api_requests_total" in c.get("/metrics").text
