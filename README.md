# Stroke Prediction – Mini Production MLOps System

**BITS Pilani | ML Model Engineering**

## 1. Project overview

This project implements a small, reproducible machine-learning system for stroke-risk prediction. It covers data ingestion, preprocessing, model training and evaluation, online and batch inference, Docker packaging, and operational monitoring.

The selected baseline is Logistic Regression with class weighting. A Random Forest candidate is evaluated against the baseline. Model promotion is governed by the configured ROC-AUC criteria rather than accuracy alone, because the target dataset is imbalanced.

> **Important:** This is an academic demonstration. Predictions are model-generated risk estimates and are not a medical diagnosis or a substitute for professional clinical assessment.

## 2. System components

- **Data pipeline:** validates and prepares the source data while preserving patient IDs for uniqueness and split-leakage checks.
- **Training and evaluation:** performs a stratified train/validation split, excludes the patient ID from model features, evaluates candidate models, and serializes the selected model.
- **Online inference:** FastAPI exposes `/health` and `/predict`.
- **Batch inference:** a command-line script scores unseen CSV records in a vectorized operation and writes predictions with record IDs.
- **Monitoring:** compares reference and recent input/prediction distributions, reports data-quality issues, and evaluates configured retraining triggers.
- **Containerization:** Docker packages the API and its pinned Python dependencies.

## 3. Repository layout

```text
MLOps System/
├── config/
│   └── config.py
├── data/                         # Supply an authorized dataset locally
├── artifacts/                    # Generated locally; not committed
├── models/                       # Generated locally; not committed
├── scripts/
│   ├── ingest_data.py
│   ├── preprocess_data.py
│   ├── train.py
│   ├── inference_api.py
│   ├── predict_batch.py
│   └── monitoring.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
└── README.md
```

Patient-level datasets, prediction logs, model binaries, evaluation artifacts, virtual environments, and IDE state are excluded from this public repository. Obtain an authorized dataset and train the model locally before running inference. Do not commit patient data or generated prediction logs.

## 4. Environment setup

### Prerequisites

- Python 3.12
- pip
- Git (for repository version control)
- Docker Desktop (optional, for container execution)

Open PowerShell in the project root.

### Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the Python executable in the environment directly or follow your local PowerShell execution-policy guidance.

### Install pinned dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The project uses the dependency versions pinned in `requirements.txt` to improve reproducibility.

## 5. Data preparation and model training

Place the canonical source dataset at:

```text
data/healthcare-dataset-stroke-data.csv
```

Run ingestion from the project root:

```powershell
python scripts/ingest_data.py
```

The ingestion step builds the master training dataset. The canonical source is used as the authoritative dataset; historical or synthetic copies should not be treated as new patient observations.

Train and evaluate the models:

```powershell
python scripts/train.py
```

The training workflow validates patient IDs, rejects missing or duplicate IDs, excludes `id` from model features, uses a stratified split, and checks that patient IDs do not overlap between training and validation partitions. The selected model and evaluation artifacts are written to the configured `models/` and `artifacts/` directories.

## 6. Online inference API

Start the API from the project root:

```powershell
uvicorn --app-dir scripts inference_api:app --host 127.0.0.1 --port 8000
```

Available endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service health check |
| `POST /predict` | Validate one input record and return a prediction |

Open the interactive API documentation at:

```text
http://127.0.0.1:8000/docs
```

Use the Swagger UI to inspect the request schema and submit a sample prediction. The prediction response includes the predicted class, estimated stroke probability, model version, and model name. The API validates input and returns an error response when the request is invalid or scoring cannot be completed.

Stop the local server with `Ctrl+C`.

## 7. Batch inference

The batch CLI accepts an unseen CSV containing the required input fields:

```text
id, gender, age, hypertension, heart_disease, ever_married,
work_type, Residence_type, avg_glucose_level, bmi, smoking_status
```

Do not include the target column `stroke`. BMI may be blank and is handled by the project's preprocessing/imputation logic.

Run batch prediction:

```powershell
python scripts/predict_batch.py --input data/unseen_patients.csv
```

Choose an output path:

```powershell
python scripts/predict_batch.py `
  --input data/unseen_patients.csv `
  --output artifacts/batch_predictions.csv
```

The output CSV retains each record's `id` and includes the predicted class, predicted probability, model name, and model version. The script validates required fields, IDs, numeric values, and supported categorical values before scoring. It logs execution status, elapsed time, and records-per-second throughput.

## 8. Monitoring and retraining signals

Run the monitoring analysis from the project root:

```powershell
python scripts/monitoring.py --analyze
```

The monitoring workflow compares reference data with recent prediction/input records. It includes:

- Input feature drift using Population Stability Index (PSI).
- Prediction-probability distribution drift using PSI and Jensen–Shannon divergence.
- Predicted-class distribution comparison using Jensen–Shannon divergence.
- Data-quality checks and monitoring alerts.
- Configured retraining recommendations based on drift/performance signals.

A drift alert is a signal to investigate, not proof that predictive performance has degraded. Outcome-based performance metrics require verified ground-truth labels linked to prediction records. Retraining should be performed only after reviewing data quality, label availability, and model evaluation results.

## 9. Docker execution

Build the image from the project root:

```powershell
docker build -t stroke-prediction-api:v1 .
```

Run the container:

```powershell
docker run -d --name stroke-api-container -p 8000:8000 stroke-prediction-api:v1
```

Verify the service using:

```text
http://127.0.0.1:8000/health
http://127.0.0.1:8000/docs
```

View container logs:

```powershell
docker logs stroke-api-container
```

Stop and remove the container:

```powershell
docker stop stroke-api-container
docker rm stroke-api-container
```

## 10. Validation and observed results

The following checks were completed in the local development environment:

- Training completed with 5,109 usable records after preprocessing; patient IDs were unique and there was no train/validation ID overlap.
- Logistic Regression achieved validation ROC-AUC **0.8389** and PR-AUC **0.2642**. The Random Forest candidate did not identify positive cases at the default 0.5 classification threshold, so it was not selected over the baseline.
- The API `/health`, `/docs`, and `/predict` endpoints were exercised locally and in Docker.
- A 50-request local API benchmark recorded an average latency of **6.9 ms**, p95 latency of **7.57 ms**, and throughput of **144.95 requests/second**. These are measurements from the tested local environment, not production service-level guarantees.
- Batch inference was exercised using an unseen four-record CSV and produced an output file retaining the input IDs.
- Robustness checks confirmed that blank BMI is handled, unsupported categories and missing required columns are rejected, and extreme glucose values trigger a warning/rejection according to configured input sanity limits.

Performance results depend on the machine, runtime, request payload, and test method. Repeat measurements in the target environment before making deployment decisions.

## 11. Known limitations

- The dataset is imbalanced; accuracy alone is not an adequate measure of model usefulness.
- The current evaluation is based on a validation split and does not establish clinical effectiveness or generalization to a real clinical population.
- Recent prediction drift has been observed. Drift alone does not establish a drop in model performance.
- Outcome-based monitoring requires verified labels associated with prediction IDs.
- The configured extreme-value limits are engineering input-sanity checks, not medically validated thresholds.
- This project demonstrates a mini production-style workflow; it is not a certified clinical decision-support system.

## 12. Source code repository

**Public GitHub/GitLab repository:** [ADD YOUR PUBLIC REPOSITORY URL HERE]

The public repository should contain the source code, this README, pinned `requirements.txt`, reproducible commands, and the artifacts required to reproduce the demonstration, subject to dataset licensing and institutional submission requirements.
