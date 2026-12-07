# Diabetes MLOps Pipeline

An end-to-end MLOps pipeline that trains and compares diabetes prediction models, tracks every experiment, versions the data and the pipeline, registers the winning model, and serves predictions through a containerized REST API.

> Educational project built on the Pima Indians Diabetes dataset. Predictions are **not** medical advice.

## Tech stack

| Area | Tool |
|---|---|
| Modeling | Python, scikit-learn |
| Experiment tracking and model registry | MLflow |
| Data and pipeline versioning | DVC |
| Serving | FastAPI + uvicorn |
| Packaging | Docker |
| Testing | pytest |

## Project structure

```
diabetes-mlops/
├── src/
│   ├── app.py              # FastAPI app (/predict, /model-info, /health)
│   ├── train.py            # Cross-validation, tuning, comparison, registry, export
│   ├── show_registry.py    # Prints registered model versions and the champion alias
│   └── download_data.py    # Downloads the dataset and adds column headers
├── tests/                  # pytest suite (API, config, data, training functions)
├── data/
│   └── diabetes.csv.dvc    # DVC pointer file (the raw CSV is not in Git)
├── params.yaml             # Every setting: data, models, CV, tuning, threshold, registry
├── dvc.yaml                # DVC pipeline definition (train stage)
├── dvc.lock                # Exact hashes of the last pipeline run
├── metrics.json            # Metrics written by training, tracked by DVC
├── tasks.bat               # Short commands: train, test, serve, registry, docker-build...
├── requirements.txt        # Runtime dependencies (used by Docker)
├── requirements-dev.txt    # Runtime + test dependencies
├── pytest.ini
├── Dockerfile
├── model/                  # Exported champion model + serving_config.json, managed by DVC
└── mlflow.db, mlruns/      # Local MLflow tracking data and model registry, git-ignored
```

## Setup (Windows, Command Prompt)

Run every command from the project root.

1. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
2. Install dependencies. DVC is a dev tool, so it is not in either requirements file:
   ```
   python -m pip install -r requirements-dev.txt dvc
   ```
3. Download the dataset:
   ```
   mkdir data
   python src/download_data.py
   ```
   `data/diabetes.csv` is tracked by DVC and excluded from Git.

## Task runner

`tasks.bat` wraps the common commands and always uses the virtual environment's Python.

| Command | What it does |
|---|---|
| `tasks train` | Train, tune, compare and register models, then export the champion to `model/` |
| `tasks test` | Run the pytest suite |
| `tasks serve` | Start the API locally on port 8000 with auto-reload |
| `tasks mlflow-ui` | Open the MLflow UI on port 5001 |
| `tasks registry` | Show registered model versions and the champion alias |
| `tasks docker-build` | Build the `diabetes-api` image |
| `tasks docker-run` | Run the container on port 8000 |

In PowerShell, type `.\tasks <command>` instead.

## Configuration

Every setting lives in `params.yaml`. Change a value and re-run the pipeline; no code edits are needed.

| Section | Controls |
|---|---|
| `data` | Dataset path, test split size and seed, zero-value imputation toggle |
| `selection` | Metric used to pick the winner (`accuracy`, `precision`, `recall`, `f1` or `roc_auc`) |
| `models` | The candidates (`random_forest`, `gradient_boosting`, `logistic_regression`) and their base hyperparameters |
| `cv` | Number of cross-validation folds and seed |
| `tuning` | Hyperparameter search on or off, number of random combinations, inner folds, and a search space per model |
| `threshold` | Target recall for the decision-threshold analysis |
| `registry` | Registered model name and the alias given to the winner |
| `export` | Folder the champion model is exported to |
| `mlflow` | Experiment name |

## Training and model selection

```
dvc repro
```
(or `tasks train`, which runs the same script without DVC's caching)

For every candidate the pipeline:

1. **Tunes** hyperparameters with a randomized search.
2. **Cross-validates** with nested CV: the search runs inside each outer fold, so tuning cannot inflate the score.
3. **Fits** on the full training split and scores **once** on the held-out test split.
4. **Picks the winner** on the cross-validated score of `selection.metric`, never on the test split.
5. **Analyzes the decision threshold** for the winner using out-of-fold probabilities, and reports the result on the test split.
6. **Registers** the winner in the MLflow Model Registry and points the `champion` alias at it.
7. **Exports** the winner to `model/`, together with `serving_config.json` (decision threshold, registered version, CV score), and writes `metrics.json`.

Imputation is off by default. When it is on, medians come from the training split only.

### Latest results

| Model | Nested CV F1 | Nested CV recall | Nested CV ROC-AUC | Test F1 | Test recall | Test ROC-AUC |
|---|---|---|---|---|---|---|
| Random Forest | 0.639 | 0.606 | 0.828 | 0.637 | 0.655 | 0.821 |
| Gradient Boosting | 0.637 | 0.611 | **0.839** | **0.661** | 0.691 | 0.809 |
| Logistic Regression | **0.676** | **0.737** | 0.833 | 0.624 | **0.709** | 0.813 |

- Logistic Regression won on nested-CV F1. Its tuned configuration uses `class_weight: balanced`, which trades precision for recall.
- The three models have very similar ROC-AUC (0.81 to 0.84), so most of the F1 difference comes from where each model draws its decision line, not from how well it ranks patients.
- The test split has only about 154 rows, so test scores are noisy; differences of a few points between models should not be over-read.
- **Threshold analysis:** to reach the 0.80 target recall on out-of-fold predictions, the analysis picks a threshold of **0.40** (out-of-fold recall 0.82, precision 0.57). On the test split that threshold gives recall 0.76 and precision 0.53.
- The API **applies this threshold**: it predicts "diabetic" when the probability is at or above 0.40, not the default 0.5.
- Per-model confusion matrices and the full threshold table are in `metrics.json` and in each MLflow run.

### Explore runs and the registry

```
tasks mlflow-ui
```
Open http://127.0.0.1:5001. Each run logs its parameters, CV and test metrics, a confusion matrix and (for the winner) the threshold table. The **Models** page shows registered versions.

```
tasks registry
```
Prints each registered version with its tags and which one `champion` points to. The registry lives in the git-ignored `mlflow.db`, so it is local to the machine that trained the models.

## Reproducible pipeline (DVC)

Training is a DVC stage in `dvc.yaml`. It depends on `src/train.py`, the dataset and the sections of `params.yaml` listed there, and it produces `model/` and `metrics.json`. `dvc.lock` records the exact hashes of the last run.

| Command | What it does |
|---|---|
| `dvc repro` | Re-runs training only if the code, data or params changed |
| `dvc metrics show` | Prints the metrics from `metrics.json` |
| `dvc push` | Uploads the dataset and model to the DVC remote |
| `dvc pull` | Downloads the dataset and model from the DVC remote |
| `dvc status -c` | Checks that the local cache and the remote are in sync |

To rebuild the data and model from a fresh clone:

```
git clone https://github.com/shreyans-chordia/diabetes_mlops
cd diabetes_mlops
dvc pull
```

The remote is currently a local folder (`D:\dvc-remote`, set in `.dvc/config`), so `dvc pull` only works on the machine that holds it. It will be replaced with a cloud remote before CI/CD is added.

## Run the tests

```
tasks test
```

The suite covers the API endpoints (including rejection of missing, non-numeric, out-of-range and unknown fields, the serving threshold and `/model-info`), the `params.yaml` configuration, the dataset shape, and the training functions (imputation, winner selection, tuning setup, threshold selection, confusion counts, model registration). A test is skipped, not failed, when `model/` or `data/diabetes.csv` is missing.

## Run the API locally

```
tasks serve
```

The API loads the champion model and `model/serving_config.json` once at startup, so run the pipeline (or `dvc pull`) first. It logs one line at startup describing the loaded model, and one line per prediction with the outcome, probability, threshold and latency. Patient measurements are never logged.

The examples below use `curl.exe` in **Command Prompt**. Windows PowerShell strips the inner quotes from the JSON, so in PowerShell use `Invoke-RestMethod` instead:

```
$p = @{Pregnancies=6; Glucose=148; BloodPressure=72; SkinThickness=35; Insulin=0; BMI=33.6; DiabetesPedigreeFunction=0.627; Age=50}
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body ($p | ConvertTo-Json)
```

### Endpoints

**`GET /health`**
```
curl.exe http://127.0.0.1:8000/health
```
Returns `{"status":"healthy","model_source":"model"}`.

**`POST /predict`**
```
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"Pregnancies\": 6, \"Glucose\": 148, \"BloodPressure\": 72, \"SkinThickness\": 35, \"Insulin\": 0, \"BMI\": 33.6, \"DiabetesPedigreeFunction\": 0.627, \"Age\": 50}"
```
Returns `prediction` (0 or 1), `probability`, the `threshold` applied, and `status` (`diabetic` or `healthy`). `prediction` is 1 when `probability` is at or above `threshold`. Because the tuned model uses `class_weight: balanced`, treat the probability as a score rather than a calibrated risk.

Inputs are validated. Each field must be a number within a plausible range; anything else returns **422** with a message naming the field:

| Field | Allowed range |
|---|---|
| Pregnancies | 0 to 20 |
| Glucose | 0 to 300 |
| BloodPressure | 0 to 200 |
| SkinThickness | 0 to 100 |
| Insulin | 0 to 1000 |
| BMI | 0 to 80 |
| DiabetesPedigreeFunction | 0 to 3 |
| Age | 1 to 120 |

Zero is allowed where the dataset uses it to mean "not measured". Unknown fields are rejected.

**`GET /model-info`**
```
curl.exe http://127.0.0.1:8000/model-info
```
Describes the model being served: the estimator, decision threshold, registered model name and version, selection metric and cross-validated score.

Interactive docs are available at http://127.0.0.1:8000/docs.

## Run with Docker

Make sure Docker Desktop is running, and re-run the pipeline whenever you want the image to contain a newer model.

```
tasks docker-build
tasks docker-run
```

The image is based on `python:3.11-slim` and contains `src/`, the pinned runtime dependencies, and the exported `model/` folder. The same `curl.exe` commands above work against the container. `serving_config.json` is copied in with `model/`, so the container applies the same threshold. The `pip install` step uses a longer timeout and retries, so builds survive slow or unstable connections.

## Design decision: model export instead of artifact lookup

MLflow 3.x resolves relative artifact paths to absolute paths when an experiment is created. On Windows these become absolute Windows paths, which do not exist inside a Linux container. To avoid this, training exports the champion to a fixed `model/` folder with `mlflow.sklearn.save_model()`, and the API loads it directly. Serving no longer depends on MLflow's tracking store; the registry records which version is the champion, and `model/` always holds that same model.

## Roadmap

- [x] Environment setup, DVC data versioning, MLflow tracking, FastAPI serving, Docker
- [x] **Stage A:** Random Forest vs Gradient Boosting comparison with automatic best-model export
- [x] **Stage B:** Repo restructure (`src/` layout, `params.yaml`, pytest tests, `tasks.bat`)
- [x] **Stage C:** DVC pipeline (`dvc.yaml`) with metrics and a local DVC remote (cloud remote planned with CI/CD)
- [x] **Stage D:** Logistic Regression candidate, nested cross-validation, hyperparameter tuning, ROC-AUC, confusion matrices, threshold analysis, MLflow Model Registry with a `champion` alias
- [x] **Stage E:** API hardening (input range validation, `/model-info`, the chosen decision threshold applied in serving, startup handler and prediction logging)
- [ ] **Stage F:** CI/CD with GitHub Actions (lint, tests, Docker build and push) and a cloud DVC remote
- [ ] **Stage G:** Docker Compose and monitoring (drift reports)
- [ ] **Stage H:** Cloud deployment and final polish
