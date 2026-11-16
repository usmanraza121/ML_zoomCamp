# Online Shopping Purchase Prediction

This project estimates whether an e-commerce browsing
session will end in a purchase. It uses browsing and vistor information to classifies historical shopping sessions as purchase or no purchase. It include data retrieval, exploratory analysis, model comparsion and tuning. it also implemented Flask API and Docker configuration.

An e-commerce analyst could use it to study which recorded session characteristics are associated with purchases.

# Key-Highlights:

- UCI dataset is downloaded and checksum-verified;
- duplicate predictor rows are removed before a stratified train/validation/test
  split;
- three model families are compared with cross-validation;
- preprocessing and the selected classifier are saved as one artifact;
- a validated Flask API is served with Waitress and packaged with Docker.


## Results

The included run used Python 3.12 and `random_state=42`. Average precision (AP)
is the primary metric because purchases are a minority class.

| Model | Mean CV AP | Validation AP | Validation ROC AUC |
| --- | ---: | ---: | ---: |
| Prior baseline | — | 0.1561 | 0.5000 |
| Logistic regression | 0.3147 | 0.3306 | 0.7581 |
| Decision tree | 0.3167 | 0.3310 | 0.7462 |
| **Random forest** | **0.3776** | **0.3726** | **0.7764** |

The selected random forest has 200 trees, unrestricted depth, minimum leaf size
10, and `class_weight="balanced_subsample"`. The decision threshold (`0.479732`)
was selected on the validation partition by F1; the test partition was not used
for model or threshold selection.

| Held-out test metric | Selected forest | Prior baseline |
| --- | ---: | ---: |
| Average precision | **0.3684** | 0.1565 |
| ROC AUC | **0.7804** | 0.5000 |
| F1 at selected threshold | **0.4305** | — |

Detailed metrics, tuning results, predictions and plots are in
[`reports/`](reports/). The notebook contains the exploratory analysis and
executed outputs.

## Dataset and feature policy

The project uses the [UCI Online Shoppers Purchasing Intention
Dataset](https://doi.org/10.24432/C5F88Q) by Sakar and Kastro (2018), licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It contains
12,330 sessions and 17 original predictors. The target is `Revenue`.

[`download_data.py`](download_data.py) retrieves the public CSV without
credentials and verifies its expected SHA256 checksum. The raw CSV is ignored
by Git and can always be recreated. The current run contains:

| Quantity | Value |
| --- | ---: |
| Raw sessions | 12,330 |
| Duplicate predictor rows removed | 125 |
| Sessions used for modelling | 12,205 |
| Purchase rate after cleaning | 15.65% |
| Model predictors | 16 |

`PageValues` is excluded because its availability at the intended prediction
time is uncertain. `Revenue` is never used as a predictor. The feature schema,
validation rules and preprocessing are shared by [`common.py`](common.py),
[`train.py`](train.py), the notebook and [`predict.py`](predict.py).

## Quick start

First install dependencies, retrieve the public dataset, and train the model.

### Linux and macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python download_data.py
python train.py
python -m unittest discover -s tests -v
python scripts/smoke_test.py
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\smoke_test.py
```

`requirements.txt` contains direct runtime dependencies and
`requirements-dev.txt` adds notebook tooling. The lock files pin the complete
runtime and development environments. Training creates
`artifacts/model.joblib` and refreshes the reproducible evidence in `reports/`.
The generated dataset and model are intentionally not committed.

## Training and evaluation design

1. Load and validate the UCI CSV.
2. Remove exact duplicate predictor rows. Conflicting labels for identical
   predictors fail loudly instead of being silently resolved.
3. Create fixed, stratified 60/20/20 train/validation/test partitions.
4. Fit imputation, scaling and one-hot encoding inside each pipeline and CV fold.
5. Tune logistic regression, a decision tree and a random forest using three-fold
   CV on the training partition, selecting by AP.
6. Select the model family and F1 threshold on validation data.
7. Evaluate once on the held-out test partition and save the selected pipeline.

This design keeps the test partition out of fitting and selection. It also
prevents category vocabulary and imputation statistics from leaking across
partitions. See [`notebook.ipynb`](notebook.ipynb) for EDA and
[`reports/metrics.json`](reports/metrics.json) for the run metadata.

## Prediction API

After training, start the service:

```bash
python serve.py
```

Waitress listens on `http://127.0.0.1:9696`. `PORT` and `MODEL_PATH` can be set
to override the defaults. In a second terminal:

```bash
curl http://localhost:9696/health
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  --data-binary @examples/session.json
```

The included client performs the same check:

```bash
python test_request.py
```

`GET /health` returns the selected model when the artifact is available.
`POST /predict` accepts one JSON object containing all 16 model features and
returns:

```json
{
  "model": "random_forest",
  "purchase_probability": 0.5647925078940235,
  "purchase_prediction": true,
  "threshold": 0.4797320038188009
}
```

The API rejects missing or unexpected fields, invalid types, non-finite numbers,
invalid categories, non-JSON requests and bodies larger than 16 KiB. See
[`examples/session.json`](examples/session.json) for a complete valid request.

## Docker

Train locally first so that `artifacts/model.joblib` exists. Docker does not
download data or retrain:

```bash
docker build -t shopping-purchase-api .
docker run --rm --name shopping-purchase-api -p 9696:9696 shopping-purchase-api
```

Then verify the container from another terminal:

```bash
python test_request.py
docker inspect --format '{{.State.Health.Status}}' shopping-purchase-api
```

The image contains only the runtime dependencies, source needed for inference,
and the trusted trained artifact. Stop it with `docker stop
shopping-purchase-api`. Docker build and execution must be verified on a host
with Docker installed; no cloud deployment is claimed.

## Notebook and validation

Open the executed notebook with:

```bash
python -m jupyterlab notebook.ipynb
```

To execute all notebook cells non-interactively:

```bash
python scripts/execute_notebook.py
```

The validation suite covers the API contract, readiness, direct-model/API
agreement, invalid inputs, oversized requests, split isolation and
training-only preprocessing. The smoke test starts a temporary real HTTP
server, checks health and prediction responses, saves
[`reports/api_smoke_test.json`](reports/api_smoke_test.json), and shuts the
server down.

## Repository layout

```text
midterm_project/
├── common.py                 # Schema, validation, cleaning and preprocessing
├── download_data.py          # UCI retrieval and checksum verification
├── train.py                  # Tuning, evaluation, diagnostics and artifact export
├── predict.py                # Flask app and request validation
├── serve.py                  # Waitress entry point
├── notebook.ipynb             # Executed EDA and modelling workflow
├── examples/session.json      # Valid API request
├── tests/                     # Unit and integration tests
├── scripts/                   # Notebook execution and HTTP smoke test helpers
├── reports/                   # Metrics, tables, plots and smoke-test evidence
├── data/README.md             # Dataset attribution and retrieval notes
├── artifacts/README.md        # Generated model artifact notes
├── Dockerfile
└── requirements*.txt          # Direct dependencies and lock files
```

```mermaid
flowchart LR
    UCI[UCI CSV] --> Prep[Validate, deduplicate, split]
    Prep --> Train[CV training pipelines]
    Train --> Select[Validation model and threshold]
    Select --> Test[Held-out test report]
    Select --> Artifact[model.joblib]
    Artifact --> API[Flask + Waitress]
    API --> Docker[Docker]
```
