"""
Batch inference CLI for the Stroke Prediction MLOps project.

Usage:
    python scripts/predict_batch.py --input data/unseen_patients.csv
    python scripts/predict_batch.py --input data/unseen_patients.csv --output artifacts/batch_predictions.csv

The input CSV must contain:
    id, gender, age, hypertension, heart_disease, ever_married, work_type,
    Residence_type, avg_glucose_level, bmi, smoking_status

The `stroke` target column must not be supplied. BMI may be blank.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CONFIG_DIR = PROJECT_ROOT / "config"

if str(CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(CONFIG_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import config  # noqa: E402
import preprocess_data  # noqa: E402


REQUIRED_COLUMNS = [
    "id",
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
]

CATEGORICAL_VALUES = {
    "gender": {"Male", "Female"},
    "ever_married": {"Yes", "No"},
    "work_type": {"Private", "Self-employed", "Govt_job", "children", "Never_worked"},
    "Residence_type": {"Urban", "Rural"},
    "smoking_status": {"formerly smoked", "never smoked", "smokes", "Unknown"},
}

NUMERIC_COLUMNS = [
    "age",
    "hypertension",
    "heart_disease",
    "avg_glucose_level",
]


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_model():
    """Use the same promoted-model-then-baseline selection as the API."""
    candidates = [
        Path(config.MODELS_DIR) / config.PROMOTED_MODEL_FILENAME,
        Path(config.MODELS_DIR) / config.MODEL_FILENAME,
    ]

    for model_path in candidates:
        if model_path.is_file():
            logging.info("Loading model: %s", model_path)
            return joblib.load(model_path), model_path

    raise FileNotFoundError(
        f"No trained model found. Expected one of: {', '.join(map(str, candidates))}. "
        "Run scripts/train.py first."
    )


def validate_input(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw batch input and prevent target leakage."""
    if "stroke" in df.columns:
        raise ValueError(
            "Input must contain unseen records only. Remove the target column 'stroke'."
        )

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    if df.empty:
        raise ValueError("Input CSV contains no records.")

    data = df[REQUIRED_COLUMNS].copy()

    if data["id"].isna().any():
        raise ValueError("Input contains missing record IDs.")
    if data["id"].duplicated().any():
        raise ValueError("Input contains duplicate record IDs.")

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if data[column].isna().any():
            raise ValueError(f"Column '{column}' contains missing or non-numeric values.")

    if not data["hypertension"].isin([0, 1]).all():
        raise ValueError("'hypertension' must contain only 0 or 1.")
    if not data["heart_disease"].isin([0, 1]).all():
        raise ValueError("'heart_disease' must contain only 0 or 1.")
    if (data["age"] < 0).any() or (data["age"] > 120).any():
        raise ValueError("'age' must be between 0 and 120.")
    if (data["avg_glucose_level"] <= 0).any():
        raise ValueError("'avg_glucose_level' must be greater than 0.")
    # Flag unusually high values for review; reject clearly implausible magnitudes.
    # The warning threshold is a safety signal, not a clinical decision boundary.
    if (data["avg_glucose_level"] > 500).any():
        logging.warning(
            "Unusually high avg_glucose_level detected (>500). "
            "Review input values before interpreting predictions."
        )
    if (data["avg_glucose_level"] > 1000).any():
        raise ValueError(
            "'avg_glucose_level' must not exceed 1000; value is outside the "
            "configured input sanity limit."
        )

    data["bmi"] = pd.to_numeric(data["bmi"], errors="coerce")
    # Blank BMI is supported and imputed by the existing training/inference logic.
    invalid_bmi = data["bmi"].notna() & ((data["bmi"] <= 0) | (data["bmi"] > 100))
    if invalid_bmi.any():
        raise ValueError("'bmi', when supplied, must be greater than 0 and at most 100.")

    for column, allowed_values in CATEGORICAL_VALUES.items():
        invalid = sorted(set(data[column].dropna().astype(str)) - allowed_values)
        if data[column].isna().any() or invalid:
            raise ValueError(
                f"Column '{column}' contains missing or unsupported values: {invalid}. "
                f"Allowed values: {sorted(allowed_values)}"
            )

    return data


def score_batch(input_path: Path, output_path: Path) -> dict:
    started = time.perf_counter()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    logging.info("Reading input file: %s", input_path)
    raw_df = pd.read_csv(input_path)
    validated_df = validate_input(raw_df)
    record_ids = validated_df["id"].reset_index(drop=True)

    model, model_path = load_model()

    # Reuse the project's established cleaning and feature-engineering functions.
    # This creates one aligned feature matrix for the complete batch.
    cleaned_df = preprocess_data.preprocess_raw_data(validated_df.copy())
    if len(cleaned_df) != len(validated_df):
        raise ValueError(
            "Preprocessing changed the number of records. Batch scoring stopped "
            "to avoid losing record IDs."
        )

    features = preprocess_data.feature_engineer_data(cleaned_df)
    probabilities = model.predict_proba(features)[:, 1]
    predictions = model.predict(features)

    results = pd.DataFrame({
        "id": record_ids,
        "prediction_class": predictions.astype(int),
        "probability_of_stroke": probabilities.astype(float).round(4),
        "model_name": model_path.name,
        "model_version": "1.0",
    })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)

    elapsed = time.perf_counter() - started
    row_count = len(results)
    throughput = row_count / elapsed if elapsed > 0 else 0.0

    summary = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "records_scored": row_count,
        "elapsed_seconds": round(elapsed, 4),
        "throughput_records_per_second": round(throughput, 2),
        "model": model_path.name,
    }

    logging.info("Batch scoring completed successfully.")
    logging.info("Records scored: %s", row_count)
    logging.info("Elapsed time: %.4f seconds", elapsed)
    logging.info("Throughput: %.2f records/second", throughput)
    logging.info("Predictions saved to: %s", output_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score an unseen CSV file with the trained stroke prediction model."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to an unseen patient input CSV file.",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "artifacts" / "batch_predictions.csv"),
        help="Output CSV path (default: artifacts/batch_predictions.csv).",
    )
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()

    try:
        summary = score_batch(Path(args.input).resolve(), Path(args.output).resolve())
        print("\nBatch prediction summary")
        for key, value in summary.items():
            print(f"{key}: {value}")
        return 0
    except Exception as exc:
        logging.exception("Batch scoring failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
