"""Génère le CSV brut une seule fois (ensuite : `dvc add` / `dvc push`)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bcmlops.config import ROOT, load_params  # noqa: E402
from bcmlops.data import export_raw_dataset  # noqa: E402

if __name__ == "__main__":
    out = export_raw_dataset(ROOT / load_params()["data"]["raw_path"])
    print(f"Dataset écrit : {out}")
