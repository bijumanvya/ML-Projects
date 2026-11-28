"""Ingest the authoritative full stroke dataset without mixing overlapping batches.

If data/healthcare-dataset-stroke-data.csv exists and passes schema validation,
it is the sole training source. Historical batch CSVs are audited but excluded:
they may contain modified versions of the same patient IDs and must not override
the canonical source. No records are generated, resampled, or augmented.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = Path(os.environ.get("MLOPS_DATA_DIR", PROJECT_ROOT / "data")).resolve()
if str(CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(CONFIG_DIR))
import config  # noqa: E402
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import preprocess_data  # noqa: E402

REQUIRED_COLUMNS = [
    "id", "gender", "age", "hypertension", "heart_disease", "ever_married",
    "work_type", "Residence_type", "avg_glucose_level", "bmi",
    "smoking_status", "stroke",
]
CANONICAL_FILENAME = "healthcare-dataset-stroke-data.csv"


def validate_raw_frame(frame: pd.DataFrame, source: Path) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    data = frame[REQUIRED_COLUMNS].copy()
    if data["id"].isna().any():
        raise ValueError("Patient id contains null values")
    ids = pd.to_numeric(data["id"], errors="coerce")
    if ids.isna().any() or (ids % 1 != 0).any():
        raise ValueError("Patient id must contain numeric whole numbers")
    data["id"] = ids.astype("int64")
    target = pd.to_numeric(data["stroke"], errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError("stroke must contain only 0 or 1")
    data["stroke"] = target.astype("int64")
    if data.empty:
        raise ValueError("Dataset contains no records")
    if data["id"].duplicated().any():
        raise ValueError("Source dataset contains duplicate patient IDs")
    return data


def discover_and_load_sources() -> tuple[list[tuple[str, pd.DataFrame]], list[dict]]:
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {DATA_DIR}")
    paths = sorted(Path(p) for p in glob.glob(str(DATA_DIR / "healthcare-dataset-stroke-data*.csv")))
    if not paths:
        raise FileNotFoundError("No healthcare-dataset-stroke-data*.csv files found.")

    audit: list[dict] = []
    loaded_by_path: dict[Path, pd.DataFrame] = {}
    for path in paths:
        try:
            frame = validate_raw_frame(pd.read_csv(path), path)
            loaded_by_path[path] = frame
            audit.append({
                "file": path.name, "status": "validated",
                "rows": int(len(frame)), "unique_ids": int(frame["id"].nunique()),
                "stroke_positive": int((frame["stroke"] == 1).sum()),
                "stroke_negative": int((frame["stroke"] == 0).sum()),
            })
        except Exception as exc:
            audit.append({"file": path.name, "status": "skipped", "reason": str(exc)})

    canonical = DATA_DIR / CANONICAL_FILENAME
    if canonical in loaded_by_path:
        # Canonical full dataset is authoritative. Do not merge generated or
        # overlapping historical batches, whose same IDs can have changed data.
        selected = [(str(canonical), loaded_by_path[canonical])]
        for item in audit:
            if item["file"] == CANONICAL_FILENAME:
                item["status"] = "included"
            elif item["status"] == "validated":
                item["status"] = "excluded"
                item["reason"] = (
                    "A valid canonical full dataset is present; this overlapping "
                    "historical batch is retained for audit only and is not used for training."
                )
        return selected, audit

    # No canonical file: retain legacy batch-only behavior, but reject conflicts.
    selected = [(str(path), frame) for path, frame in loaded_by_path.items()]
    for item in audit:
        if item["status"] == "validated":
            item["status"] = "included"
    if not selected:
        raise ValueError("No valid stroke dataset CSVs were found.")
    return selected, audit


def combine_unique_patients(sources: list[tuple[str, pd.DataFrame]]) -> tuple[pd.DataFrame, dict]:
    frames = []
    total_rows = 0
    for filename, frame in sources:
        part = frame.copy()
        part["_source_file"] = Path(filename).name
        total_rows += len(part)
        frames.append(part)
    combined = pd.concat(frames, ignore_index=True)

    conflicts = []
    for patient_id, group in combined.groupby("id", sort=False):
        if len(group[REQUIRED_COLUMNS].drop_duplicates()) > 1:
            conflicts.append(int(patient_id))
    if conflicts:
        raise ValueError(
            "Conflicting duplicate patient IDs remain among selected sources. "
            f"First IDs: {conflicts[:20]}"
        )

    unique = combined.drop_duplicates(subset=["id"], keep="first")[REQUIRED_COLUMNS].reset_index(drop=True)
    stats = {
        "source_files_included": len(sources),
        "source_rows_total": int(total_rows),
        "unique_patient_rows": int(len(unique)),
        "duplicate_rows_removed": int(total_rows - len(unique)),
        "unique_patient_ids": int(unique["id"].nunique()),
        "positive_cases": int((unique["stroke"] == 1).sum()),
        "negative_cases": int((unique["stroke"] == 0).sum()),
        "authoritative_source": Path(sources[0][0]).name if len(sources) == 1 else None,
    }
    return unique, stats


def rebuild_master_dataset():
    sources, audit = discover_and_load_sources()
    raw_unique, stats = combine_unique_patients(sources)

    cleaned = preprocess_data.preprocess_raw_data(raw_unique.copy())
    patient_ids = cleaned["id"].reset_index(drop=True)
    target = cleaned["stroke"].reset_index(drop=True)
    raw_features = cleaned.drop(columns=["id", "stroke"], errors="ignore")
    engineered = preprocess_data.feature_engineer_data(raw_features).reset_index(drop=True)

    if len(engineered) != len(patient_ids) or len(engineered) != len(target):
        raise RuntimeError("Preprocessing changed the row count; patient IDs cannot be aligned safely")

    master = engineered.copy()
    master.insert(0, "id", patient_ids)
    master["stroke"] = target.astype("int64")
    if master["id"].isna().any():
        raise RuntimeError("Post-processing produced missing patient IDs")
    if master["id"].duplicated().any():
        raise RuntimeError("Post-processing produced duplicate patient IDs")

    master_path = DATA_DIR / config.MASTER_TRAINING_DATA_FILENAME
    master.to_csv(master_path, index=False)
    stats.update({
        "rows_after_preprocessing": int(len(master)),
        "master_file": str(master_path),
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    })
    return master, stats, audit


if __name__ == "__main__":
    print("Building master dataset using the authoritative source when available...")
    print(f"Data directory: {DATA_DIR}")
    master_df, stats, file_audit = rebuild_master_dataset()

    audit_path = DATA_DIR / "ingestion_audit_latest.json"
    with audit_path.open("w", encoding="utf-8") as handle:
        json.dump({"summary": stats, "files": file_audit}, handle, indent=2)

    log_path = DATA_DIR / config.INGESTION_LOG_FILENAME
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\\n--- Authoritative-source ingestion ---\\n")
        for key, value in stats.items():
            log.write(f"{key}: {value}\\n")
        for item in file_audit:
            log.write(f"file_audit: {json.dumps(item, ensure_ascii=False)}\\n")

    print("\\nIngestion completed.")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"audit_file: {audit_path}")
    print("\\nFile audit:")
    for item in file_audit:
        status = item["status"].upper()
        reason = f" — {item['reason']}" if item.get("reason") else ""
        print(f"  {status} {item['file']}{reason}")
    print("\\nNo records were generated, resampled, or augmented.")
