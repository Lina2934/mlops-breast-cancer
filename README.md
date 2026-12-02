# Mini-projet MLOps – Diagnostic du cancer du sein

Workflow MLOps de bout en bout sur un cas d'usage santé : classifier une tumeur
**maligne / bénigne** à partir de 30 mesures cytologiques (UCI Breast Cancer Wisconsin
Diagnostic, 569 patientes, 212 malignes).

| Brique | Outil | Où |
|---|---|---|
| Code | Git (branches `main`/`dev`, tags `v1`, `v2`) | ce dépôt |
| Conteneurs | Docker + Docker Compose | `docker/`, `docker-compose.yml` |
| Données | DVC (remote + push/pull) | `data/raw/breast_cancer.csv.dvc`, `.dvc/config` |
| Suivi d'expériences | MLflow (params, métriques, figures, modèle) | `src/bcmlops/tracking.py` |
| Pipeline / CT | ZenML : `load_data → split_data → train_eval → export` | `pipelines/training_pipeline.py` |
| Optimisation | Optuna (10 trials, SVM, F1 en CV 5-fold) | `scripts/optuna_search.py` |
| CI/CD | GitLab CI : lint, tests, build + push images, job CT planifié | `.gitlab-ci.yml` |
| Serving | FastAPI `/predict` (+ `/health`, `/version`, `/metrics`) | `serving/app.py` |
| Déploiement | v1 → v2 + rollback (auto si smoke test KO) | `deploy/` |

## Cas d'usage, métrique, résultats

* **Classe positive = maligne.** Métrique principale : **F1 (malignant)** – un faux négatif
  (cancer manqué) coûte bien plus qu'un faux positif ; on suit aussi recall, precision,
  accuracy et ROC-AUC.
* Split stratifié 80/20 (`random_state=42`) → 114 patientes de test dont 42 malignes.

| Run (pipeline ZenML) | Modèle | F1 | Recall | Precision | ROC-AUC |
|---|---|---|---|---|---|
| **baseline (v1)** | LogReg C=1 | 0.951 | 0.929 | 0.975 | 0.996 |
| variation | LogReg C=0.1 | 0.976 | 0.952 | 1.000 | 0.998 |
| variation | LogReg C=10 | 0.964 | 0.952 | 0.976 | 0.986 |
| variation | RF 100 arbres, prof. 5 | 0.963 | 0.929 | 1.000 | 0.995 |
| variation | RF 300 arbres | 0.963 | 0.929 | 1.000 | 0.994 |
| variation | SVM RBF C=1 | 0.963 | 0.929 | 1.000 | 0.995 |
| **Optuna best (v2)** | SVM RBF C=8.47, γ=0.0063 | **0.976** | **0.952** | **1.000** | **0.997** |

Optuna optimise le F1 en **validation croisée sur le train uniquement** (meilleur CV-F1 = 0.967) ;
le test n'est utilisé qu'une fois, pour le run final. v2 : 2 cancers manqués sur 42 au lieu de 3,
0 faux positif.

## Structure

```
├── params.yaml                  # configuration unique (data, modèle, MLflow, Optuna)
├── data/raw/breast_cancer.csv.dvc   # pointeur DVC (le CSV n'est pas dans Git)
├── dvc-storage/                 # remote DVC (stockage des données versionnées)
├── src/bcmlops/                 # data.py, model.py, tracking.py, config.py
├── pipelines/training_pipeline.py   # pipeline ZenML + CLI
├── scripts/
│   ├── prepare_data.py          # génère le CSV brut (une seule fois)
│   ├── run_experiments.py       # baseline + 5 variations (= 6 runs ZenML)
│   └── optuna_search.py         # étude Optuna → reports/optuna_best.json
├── serving/app.py               # API FastAPI (ne dépend ni de MLflow ni de ZenML)
├── docker/Dockerfile.train      # image entraînement (ZenML, MLflow, DVC, Optuna)
├── docker/Dockerfile.serve      # image API légère, modèle embarqué (bc-api:v1, bc-api:v2)
├── docker-compose.yml           # mlflow server + api + trainer (profil "train")
├── deploy/                      # deploy.sh, rollback.sh, smoke_test.py, release_args/
├── tests/                       # tests unitaires + contrat de l'API
└── .gitlab-ci.yml
```

## Exécution

### 1. Installation locale
```bash
git clone https://github.com/Lina2934/mlops-breast-cancer.git && cd mlops-breast-cancer
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
zenml init
```

### 2. Données (DVC)
```bash
dvc pull                       # récupère data/raw/breast_cancer.csv depuis le remote
# preuve de reproductibilité :
rm data/raw/breast_cancer.csv && rm -rf .dvc/cache
dvc pull && dvc status         # → "Data and pipelines are up to date."
```
Le remote par défaut (`localremote`) est le dossier `dvc-storage/`, versionné dans le dépôt : un simple
`git clone` suivi de `dvc pull` suffit, sans compte cloud. (Le dataset fait 120 Ko ; pour un vrai projet,
on utiliserait un remote distant, voir ci-dessous.)
Pour un remote partagé : `dvc remote add -d storage s3://…` (ou `gdrive://…`, `ssh://…`).
Création initiale : `python scripts/prepare_data.py && dvc add data/raw/breast_cancer.csv && dvc push`.

### 3. Expériences (ZenML + MLflow)
```bash
python scripts/run_experiments.py              # baseline (export v1) + 5 variations
python scripts/optuna_search.py                # 10 trials, runs MLflow imbriqués
python pipelines/training_pipeline.py $(cat deploy/release_args/v2) --export-version v2
python pipelines/training_pipeline.py --smoke  # run CT rapide (sous-échantillon 40 %)

mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000
zenml login --local                                 # dashboard http://127.0.0.1:8237
```
Chaque run MLflow porte les tags `git_commit`, `data_version` (md5 DVC) et `zenml_run` :
on remonte de n'importe quel modèle servi à son code, ses données et son exécution de pipeline.
Le step `export` applique une **quality gate** (F1 ≥ 0.90) avant d'écrire `models/<version>/`.

### 4. Stack Docker Compose
Prérequis : les modèles exportés `models/v1/` et `models/v2/` (étape 3), embarqués dans les images d'API.
```bash
docker compose build                           # images bc-trainer + bc-api:v1
API_TAG=v2 docker compose build api            # image bc-api:v2
docker compose up -d mlflow api                # MLflow :5000, API :8000
export GIT_COMMIT=$(git rev-parse --short HEAD)
docker compose --profile train run --rm trainer   # dvc pull + run smoke loggé dans MLflow
```

### 5. Inférence, mise à jour et rollback
```bash
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"instances": [{"mean_radius": 17.99, "mean_texture": 10.38, ...}]}'
./deploy/deploy.sh v1        # déploie + smoke test
./deploy/deploy.sh v2        # mise à jour ; rollback AUTOMATIQUE si le smoke test échoue
./deploy/rollback.sh         # rollback manuel vers la version précédente
curl localhost:8000/metrics  # monitoring : requêtes, erreurs, latence, prédictions
```
Le contrat `/predict` est identique en v1 (LogReg) et v2 (SVM) : le changement de modèle est
transparent pour les clients ; l'en-tête `X-Model-Version` et `/version` indiquent la version servie.

### 6. Tests & lint
```bash
ruff check . && pytest -q
```

## CI/CD/CT (GitLab)
* `lint` (ruff) et `test` (pytest) sur chaque push / MR.
* `build-trainer` : image poussée dans le Container Registry pour `main`, `dev` et les tags.
* `build-api` (sur tag `v*`) : relance le pipeline avec `deploy/release_args/<tag>`, exporte
  le modèle et pousse `bc-api:<tag>`.
* `ct-smoke` : déclenché par un **Pipeline schedule** GitLab (ex. hebdomadaire) → run smoke.

## Bonus
* **Monitoring** : `/metrics` au format Prometheus (requêtes par route/statut, erreurs,
  latence moyenne de `/predict`, distribution des prédictions).
* **Retrain** : job `ct-smoke` planifié + quality gate dans le pipeline.

## Notes
* Dataset public chargé via `sklearn.datasets.load_breast_cancer` (copie de l'UCI), cible recodée
  pour que `malignant = 1`.
* Les Dockerfiles utilisent `python:3.12-slim` (surchargeable par `BASE_IMAGE`).

## Captures (livrables)
| Fichier | Contenu |
|---|---|
| `docs/captures/mlflow_runs.png` | Liste des runs MLflow avec métriques |
| `docs/captures/mlflow_optuna.png` | Étude Optuna (10 trials imbriqués, `cv_f1`) |
| `docs/captures/mlflow_charts.png` | Comparaison graphique des runs |
| `docs/captures/mlflow_run.png`, `mlflow_artifact.png` | Détail du run v2 : tags de traçabilité, params, matrice de confusion |
| `docs/captures/zenml_runs.png`, `zenml_dag.png` | Exécutions du pipeline ZenML et DAG |
| `docs/captures/dvc_push_pull.png` | Preuve DVC : suppression données + cache → `dvc pull` → même md5 |
| `docs/captures/deploy_v2.png`, `rollback_v1.png` | Mise à jour v1 → v2 et rollback (test d'inférence) |
| `docs/captures/ci_lint_tests.png` | Jobs CI + lint/tests en local |
