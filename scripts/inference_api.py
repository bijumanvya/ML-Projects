
import os
import pandas as pd
import numpy as np
import joblib
import sys
import csv
import hmac
import threading
import time
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from typing import Literal, Optional, List

# Add the directory containing config.py and preprocess_data.py to sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, os.pardir))
config_path = os.path.join(project_root, 'config')
scripts_path = os.path.join(project_root, 'scripts')

if config_path not in sys.path:
    sys.path.insert(0, config_path)
import config

if scripts_path not in sys.path:
    sys.path.insert(0, scripts_path)
import preprocess_data

# Clean up sys.path after import (only within the script's execution context)
if scripts_path in sys.path:
    sys.path.remove(scripts_path)
if config_path in sys.path:
    sys.path.remove(config_path)


# Define a Pydantic model for the input data
class StrokePredictionInput(BaseModel):
    gender: Literal["Male", "Female"]
    age: float = Field(ge=0, le=120)
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(gt=0)
    bmi: Optional[float] = Field(default=None, gt=0, le=100)
    smoking_status: Literal["formerly smoked", "never smoked", "smokes", "Unknown"]

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "gender": "Male",
                    "age": 67.0,
                    "hypertension": 0,
                    "heart_disease": 1,
                    "ever_married": "Yes",
                    "work_type": "Private",
                    "Residence_type": "Urban",
                    "avg_glucose_level": 228.69,
                    "bmi": 36.6,
                    "smoking_status": "formerly smoked"
                }
            ]
        }
    }


class StrokeOutcomeFeedback(BaseModel):
    prediction_id: str
    stroke: Literal[0, 1]

# Prediction monitoring log.
# This stores feature values and prediction outputs (no patient identifier is collected).
MONITORING_LOG_PATH = os.path.join(config.ARTIFACTS_DIR, "prediction_monitoring_log.csv")
OUTCOME_LOG_PATH = os.path.join(config.ARTIFACTS_DIR, "prediction_outcomes.csv")
OUTCOME_API_TOKEN = os.environ.get("MLOPS_OUTCOME_API_TOKEN")
os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)
_monitoring_log_lock = threading.Lock()
_api_started_at = time.monotonic()
_api_metrics_lock = threading.Lock()
_api_metrics = {"requests": 0, "errors": 0, "total_latency_ms": 0.0, "last_request_utc": None}

MONITORING_LOG_FIELDS = [
    "prediction_id",
    "timestamp_utc",
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "avg_glucose_level",
    "bmi",
    "smoking_status",
    "prediction_class",
    "prediction_probability",
]


def log_prediction(
    prediction_id: str,
    input_data: dict,
    prediction_class: int,
    prediction_probability: float
) -> None:
    """Append prediction features and outputs for drift and outcome monitoring."""
    row = {
        "prediction_id": prediction_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **input_data,
        "prediction_class": prediction_class,
        "prediction_probability": round(float(prediction_probability), 6),
    }

    with _monitoring_log_lock:
        file_exists = os.path.exists(MONITORING_LOG_PATH)
        if file_exists and os.path.getsize(MONITORING_LOG_PATH) > 0:
            with open(MONITORING_LOG_PATH, newline="", encoding="utf-8") as existing_file:
                reader = csv.DictReader(existing_file)
                existing_rows = list(reader)
                existing_fields = reader.fieldnames or []
            if existing_fields != MONITORING_LOG_FIELDS:
                with open(MONITORING_LOG_PATH, "w", newline="", encoding="utf-8") as log_file:
                    writer = csv.DictWriter(log_file, fieldnames=MONITORING_LOG_FIELDS)
                    writer.writeheader()
                    writer.writerows(existing_rows)

        with open(MONITORING_LOG_PATH, "a", newline="", encoding="utf-8") as log_file:
            writer = csv.DictWriter(log_file, fieldnames=MONITORING_LOG_FIELDS)
            if not file_exists or os.path.getsize(MONITORING_LOG_PATH) == 0:
                writer.writeheader()
            writer.writerow({field: row.get(field) for field in MONITORING_LOG_FIELDS})


def log_outcome(prediction_id: str, stroke: int) -> None:
    """Store a labeled outcome against a prediction without collecting identity data."""
    with _monitoring_log_lock:
        if not os.path.exists(MONITORING_LOG_PATH):
            raise HTTPException(status_code=404, detail="Prediction ID was not found.")
        with open(MONITORING_LOG_PATH, newline="", encoding="utf-8") as prediction_file:
            prediction_ids = {row.get("prediction_id") for row in csv.DictReader(prediction_file)}
        if prediction_id not in prediction_ids:
            raise HTTPException(status_code=404, detail="Prediction ID was not found.")

        outcome_exists = os.path.exists(OUTCOME_LOG_PATH)
        if outcome_exists:
            with open(OUTCOME_LOG_PATH, newline="", encoding="utf-8") as outcome_file:
                if any(row["prediction_id"] == prediction_id for row in csv.DictReader(outcome_file)):
                    raise HTTPException(status_code=409, detail="An outcome is already recorded for this prediction.")

        with open(OUTCOME_LOG_PATH, "a", newline="", encoding="utf-8") as outcome_file:
            writer = csv.DictWriter(outcome_file, fieldnames=["prediction_id", "stroke", "timestamp_utc"])
            if not outcome_exists or os.path.getsize(OUTCOME_LOG_PATH) == 0:
                writer.writeheader()
            writer.writerow({
                "prediction_id": prediction_id,
                "stroke": stroke,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            })


# Load the trained model
model_path = os.path.join(config.MODELS_DIR, config.PROMOTED_MODEL_FILENAME)

if os.path.exists(model_path):
    loaded_model = joblib.load(model_path)
    print(f"Successfully loaded model from: {model_path}")
else:
    # Fallback to the non-promoted model if the promoted one doesn't exist
    model_path = os.path.join(config.MODELS_DIR, config.MODEL_FILENAME)
    if os.path.exists(model_path):
        loaded_model = joblib.load(model_path)
        print(f"Successfully loaded model from: {model_path}")
    else:
        raise FileNotFoundError(f"No trained model found at {config.MODELS_DIR}. Please run the training pipeline first.")

app = FastAPI(
    title="Stroke Prediction API",
    description="Stroke prediction API with operational and model monitoring endpoints.",
    version="1.0.0"
)


@app.middleware("http")
async def record_api_health(request, call_next):
    started_at = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        elapsed_ms = (time.perf_counter() - started_at) * 1000
        with _api_metrics_lock:
            _api_metrics["requests"] += 1
            _api_metrics["errors"] += int(status_code >= 400)
            _api_metrics["total_latency_ms"] += elapsed_ms
            _api_metrics["last_request_utc"] = datetime.now(timezone.utc).isoformat()


@app.get("/health")
async def health_check():
    return {"status": "ok", "model_loaded": loaded_model is not None}


@app.get("/metrics")
async def api_metrics():
    with _api_metrics_lock:
        requests = _api_metrics["requests"]
        return {
            **_api_metrics,
            "average_latency_ms": round(_api_metrics["total_latency_ms"] / requests, 3) if requests else 0.0,
            "uptime_seconds": round(time.monotonic() - _api_started_at, 3),
        }


@app.post("/outcomes")
async def record_outcome(
    data: StrokeOutcomeFeedback,
    monitoring_token: Optional[str] = Header(default=None, alias="X-Monitoring-Token"),
):
    if not OUTCOME_API_TOKEN:
        raise HTTPException(status_code=503, detail="Outcome feedback is disabled; configure MLOPS_OUTCOME_API_TOKEN.")
    if not monitoring_token or not hmac.compare_digest(monitoring_token, OUTCOME_API_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid monitoring token.")
    log_outcome(data.prediction_id, data.stroke)
    return {"status": "recorded", "prediction_id": data.prediction_id}


@app.post("/predict")
async def predict_stroke(data: StrokePredictionInput):
    """
    Predicts the likelihood of stroke based on input patient data.
    """
    try:
        # Convert Pydantic model to dictionary
        input_dict = data.model_dump()

        # Preprocess the input data using the function from preprocess_data.py
        processed_input = preprocess_data.preprocess_for_inference(
            input_dict,
            config.MODEL_FEATURES_COLUMNS
        )

        # Make prediction
        prediction_proba = loaded_model.predict_proba(processed_input)[0, 1]
        prediction_class = int(loaded_model.predict(processed_input)[0])
        prediction_id = str(uuid.uuid4())

        # Logging failure must not make an otherwise valid prediction fail.
        try:
            log_prediction(prediction_id, input_dict, prediction_class, prediction_proba)
        except Exception as log_error:
            print(f"WARNING: Prediction monitoring log write failed: {log_error}")

        return {
            "prediction_id": prediction_id,
            "prediction_class": prediction_class,
            "probability_of_stroke": round(float(prediction_proba), 4),
            "model_version": "1.0",
            "model_name": os.path.basename(model_path)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

if __name__ == '__main__':
    # This block is for local testing with uvicorn directly
    # In a Colab environment, it's typically run via nest_asyncio and uvicorn.run
    # or using the provided run_server.py in a production setup.
    # For direct execution, you'd usually call:
    # uvicorn.run(app, host="0.0.0.0", port=8000)
    # The actual execution in Colab for testing is in the notebook cells, not this script.
    print("This script defines the FastAPI application. To run it, use uvicorn in a terminal:")
    print("uvicorn inference_api:app --host 0.0.0.0 --port 8000")
