"""Lance le baseline + des variations simples, chacun comme une exécution du pipeline ZenML."""
import subprocess
import sys

RUNS = [
    # (model_type, [params], run_name, export_version)
    ("logreg", ["C=1.0", "max_iter=1000"], "baseline-logreg-C1", "v1"),
    ("logreg", ["C=0.1", "max_iter=1000"], "logreg-C0.1", ""),
    ("logreg", ["C=10.0", "max_iter=1000"], "logreg-C10", ""),
    ("rf", ["n_estimators=100", "max_depth=5"], "rf-100-d5", ""),
    ("rf", ["n_estimators=300", "max_depth=null"], "rf-300", ""),
    ("svm", ["C=1.0", "kernel=\"rbf\""], "svm-rbf-C1", ""),
]

for model_type, params, name, version in RUNS:
    cmd = [sys.executable, "pipelines/training_pipeline.py", "--model-type", model_type,
           "--run-name", name]
    for prm in params:
        cmd += ["--param", prm]
    if version:
        cmd += ["--export-version", version]
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
