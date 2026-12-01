"""Test d'inférence post-déploiement : /health, /version, /predict sur 5 patientes réelles."""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

URL = "http://localhost:8000"
ap = argparse.ArgumentParser()
ap.add_argument("--expect", help="version attendue (v1, v2...)")
ap.add_argument("-n", type=int, default=5)
a = ap.parse_args()


def get(path):
    return json.load(urllib.request.urlopen(URL + path, timeout=5))


df = pd.read_csv(Path(__file__).resolve().parents[1] / "data/raw/breast_cancer.csv")
sample = df.sample(a.n, random_state=7)
truth = sample.pop("malignant").map({1: "malignant", 0: "benign"}).tolist()

ver = get("/version")
req = urllib.request.Request(URL + "/predict", method="POST",
                             data=json.dumps({"instances": sample.to_dict(orient="records")}).encode(),
                             headers={"Content-Type": "application/json"})
resp = json.load(urllib.request.urlopen(req, timeout=5))

print(f"   modèle servi : {ver['version']} ({ver['model_type']}, F1 test={ver['metrics']['f1']}, "
      f"git={ver['git_commit']}, data={ver['data_version'][:8]})")
for p, t in zip(resp["predictions"], truth):
    ok = "✓" if p["label"] == t else "✗"
    print(f"   {ok} prédit={p['label']:<9} p(malin)={p['malignant_probability']:.3f}  vérité={t}")
if a.expect and ver["version"] != a.expect:
    print(f"   version attendue {a.expect}, obtenue {ver['version']}")
    sys.exit(1)
