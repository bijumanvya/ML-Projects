
import os
import pandas as pd
import numpy as np
import datetime
import sys
from dataclasses import dataclass, field
from typing import List, Dict, Any

# Add the directory containing config.py to sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, os.pardir))
config_path = os.path.join(project_root, 'config')

if config_path not in sys.path:
    sys.path.insert(0, config_path)
import config

# Clean up sys.path after import (only within the script's execution context)
if config_path in sys.path:
    sys.path.remove(config_path)

# --- Monitoring & Retraining Data Structures ---
@dataclass
class DataDriftReport:
    age_mean_shift_ratio: float = 0.0
    bmi_mean_shift_ratio: float = 0.0
    age_out_of_range_ratio: float = 0.0
    bmi_out_of_range_ratio: float = 0.0
    overall_psi: float = 0.0 # Placeholder for a more comprehensive drift metric

@dataclass
class ModelPerformanceReport:
    has_ground_truth: bool = False
    roc_auc: float = 0.0
    f1_score: float = 0.0
    # Add other metrics if needed: precision, recall, accuracy

@dataclass
class PredictionDriftReport:
    # Jensen-Shannon divergence between baseline/current probability histograms.
    js_divergence: float = 0.0
    probability_psi: float = 0.0
    # Separate check for predicted class 0/1 distribution.
    class_distribution_js_divergence: float = 0.0
    baseline_positive_prediction_rate: float = 0.0
    current_positive_prediction_rate: float = 0.0

@dataclass
class DataQualityReport:
    null_rate_exceeded: bool = False
    schema_violation_detected: bool = False
    # Add other data quality issues

@dataclass
class MonitoringReports:
    data_drift: DataDriftReport = field(default_factory=DataDriftReport)
    model_performance: ModelPerformanceReport = field(default_factory=ModelPerformanceReport)
    prediction_drift: PredictionDriftReport = field(default_factory=PredictionDriftReport)
    data_quality: DataQualityReport = field(default_factory=DataQualityReport)

def data_quality_drift_check(
    new_data_df: pd.DataFrame,
    baseline_stats: Dict[str, Dict[str, float]],
    std_multiplier: int = 3,
    out_of_range_threshold: float = 0.01
) -> List[str]:
    """Check missing, non-numeric, out-of-range, and shifted numeric features."""
    if new_data_df.empty:
        return ["Warning: New data is empty; data-quality and drift checks were skipped."]

    issues = []
    for feature, stats in baseline_stats.items():
        if feature not in new_data_df.columns:
            issues.append(f"Schema violation: feature '{feature}' is missing.")
            continue

        values = pd.to_numeric(new_data_df[feature], errors="coerce")
        missing_count = int(values.isna().sum())
        if missing_count:
            issues.append(f"Data quality: '{feature}' has {missing_count}/{len(values)} missing or non-numeric values.")
        valid_values = values.dropna()
        if valid_values.empty:
            continue

        out_of_range_count = int(((valid_values < stats['min_value']) |
                                  (valid_values > stats['max_value'])).sum())
        out_of_range_ratio = out_of_range_count / len(new_data_df)
        if out_of_range_ratio > out_of_range_threshold:
            issues.append(
                f"Alert: {feature.capitalize()}: {out_of_range_ratio * 100:.2f}% of values are outside "
                f"the training range ({stats['min_value']:.2f}-{stats['max_value']:.2f})."
            )
        elif out_of_range_count:
            issues.append(f"Warning: {feature.capitalize()}: {out_of_range_count} values are outside the training range.")

        mean_diff = abs(float(valid_values.mean()) - stats['mean'])
        std_dev_threshold = std_multiplier * stats['std']
        if mean_diff > std_dev_threshold:
            issues.append(
                f"Alert: {feature.capitalize()} mean shifted significantly; difference {mean_diff:.2f} "
                f"exceeds {std_dev_threshold:.2f}."
            )
        elif mean_diff > stats['std']:
            issues.append(f"Warning: {feature.capitalize()} mean shows a noticeable shift ({mean_diff:.2f}).")

    return issues


def summarize_input_quality(data: pd.DataFrame) -> Dict[str, Any]:
    """Report schema, missingness, invalid feature values, and category violations."""
    required_columns = [
        "prediction_id", "gender", "age", "hypertension", "heart_disease", "ever_married", "work_type",
        "Residence_type", "avg_glucose_level", "bmi", "smoking_status",
        "prediction_class", "prediction_probability",
    ]
    missing_columns = [column for column in required_columns if column not in data.columns]
    null_rates = {
        column: float(data[column].isna().mean())
        for column in required_columns if column in data.columns and column != "prediction_id"
    }
    required_for_prediction = [column for column in required_columns if column not in ("bmi", "prediction_id")]
    missing_prediction_id_count = int(
        data["prediction_id"].fillna("").astype(str).str.strip().eq("").sum()
    ) if "prediction_id" in data.columns else int(len(data))
    null_rate_exceeded = any(
        null_rates[column] > 0.05 for column in required_for_prediction if column in null_rates
    )
    invalid_counts = {}
    numeric_ranges = {
        "age": (0, 120),
        "avg_glucose_level": (0, float("inf")),
        "bmi": (0, 100),
        "hypertension": (0, 1),
        "heart_disease": (0, 1),
        "prediction_class": (0, 1),
        "prediction_probability": (0, 1),
    }
    for column, (minimum, maximum) in numeric_ranges.items():
        if column in data.columns:
            values = pd.to_numeric(data[column], errors="coerce")
            present = data[column].notna()
            lower_bound_violation = values <= minimum if column in ("avg_glucose_level", "bmi") else values < minimum
            invalid = (present & values.isna()) | (values.notna() & (lower_bound_violation | (values > maximum)))
            invalid_counts[column] = int(invalid.sum())

    categories = {
        "gender": {"Male", "Female"},
        "ever_married": {"Yes", "No"},
        "work_type": {"Private", "Self-employed", "Govt_job", "children", "Never_worked"},
        "Residence_type": {"Urban", "Rural"},
        "smoking_status": {"formerly smoked", "never smoked", "smokes", "Unknown"},
    }
    for column, allowed in categories.items():
        if column in data.columns:
            invalid_counts[column] = int((~data[column].isin(allowed) & data[column].notna()).sum())

    return {
        "rows": int(len(data)),
        "missing_columns": missing_columns,
        "schema_violation_detected": bool(missing_columns),
        "null_rate_threshold": 0.05,
        "null_rate_exceeded": bool(null_rate_exceeded),
        "null_rates": null_rates,
        "missing_prediction_id_count": missing_prediction_id_count,
        "invalid_value_counts": invalid_counts,
        "invalid_value_total": int(sum(invalid_counts.values())),

    }


def _binary_metrics(actual: np.ndarray, predicted: np.ndarray, probabilities: np.ndarray) -> Dict[str, Any]:
    actual = actual.astype(int)
    predicted = predicted.astype(int)
    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    positive_count = int((actual == 1).sum())
    negative_count = int((actual == 0).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / positive_count if positive_count else None
    specificity = tn / negative_count if negative_count else None
    f1 = 2 * precision * recall / (precision + recall) if recall is not None and precision + recall else 0.0

    auc = None
    if positive_count and negative_count:
        ranks = pd.Series(probabilities).rank(method="average").to_numpy()
        auc = float((ranks[actual == 1].sum() - positive_count * (positive_count + 1) / 2) /
                    (positive_count * negative_count))

    return {
        "samples": int(len(actual)),
        "positive_cases": positive_count,
        "negative_cases": negative_count,
        "accuracy": float((tp + tn) / len(actual)),
        "precision": float(precision),
        "recall_sensitivity": None if recall is None else float(recall),
        "specificity": None if specificity is None else float(specificity),
        "false_negative_rate": None if recall is None else float(1 - recall),
        "f1_score": float(f1),
        "roc_auc": auc,
        "confusion_matrix": {"true_positive": tp, "true_negative": tn, "false_positive": fp, "false_negative": fn},
    }


def analyze_labeled_performance(
    prediction_log_path: str,
    outcome_log_path: str,
    minimum_subgroup_size: int = 10
) -> Dict[str, Any]:
    """Join verified outcomes to predictions and report overall and subgroup metrics."""
    predictions = pd.read_csv(prediction_log_path)
    outcomes = pd.read_csv(outcome_log_path)
    required_prediction_columns = {"prediction_id", "prediction_class", "prediction_probability", "gender", "age"}
    if not required_prediction_columns.issubset(predictions.columns):
        raise ValueError(f"Prediction log is missing required columns: {sorted(required_prediction_columns - set(predictions.columns))}")
    if not {"prediction_id", "stroke"}.issubset(outcomes.columns):
        raise ValueError("Outcome log must contain 'prediction_id' and 'stroke' columns.")

    joined = predictions.merge(outcomes[["prediction_id", "stroke"]], on="prediction_id", how="inner", validate="one_to_one")
    if joined.empty:
        raise ValueError("No prediction records match the available outcome labels.")
    for column in ("stroke", "prediction_class"):
        joined[column] = pd.to_numeric(joined[column], errors="coerce")
    joined["prediction_probability"] = pd.to_numeric(joined["prediction_probability"], errors="coerce")
    valid = joined["stroke"].isin([0, 1]) & joined["prediction_class"].isin([0, 1]) & joined["prediction_probability"].between(0, 1)
    joined = joined.loc[valid].copy()
    if joined.empty:
        raise ValueError("Matched prediction outcomes contain no valid binary labels and probability scores.")

    def metrics(frame: pd.DataFrame) -> Dict[str, Any]:
        return _binary_metrics(
            frame["stroke"].to_numpy(), frame["prediction_class"].to_numpy(),
            frame["prediction_probability"].to_numpy()
        )

    overall = metrics(joined)
    joined["age_group"] = pd.cut(
        pd.to_numeric(joined["age"], errors="coerce"),
        bins=[0, 18, 45, 65, float("inf")],
        labels=["Child", "Adult", "Middle-Aged", "Senior"],
        right=False,
    ).astype("object").fillna("Unknown")
    subgroups = {}
    subgroup_recall_gaps = {}
    for feature in ("gender", "age_group"):
        subgroups[feature] = {}
        for name, group in joined.groupby(feature, dropna=False):
            if len(group) < minimum_subgroup_size:
                continue
            subgroups[feature][str(name)] = metrics(group)
        recalls = [
            group_metrics["recall_sensitivity"]
            for group_metrics in subgroups[feature].values()
            if group_metrics["recall_sensitivity"] is not None
        ]
        subgroup_recall_gaps[feature] = max(recalls) - min(recalls) if len(recalls) >= 2 else None

    return {
        "labeled_predictions": int(len(joined)),
        "minimum_subgroup_size": minimum_subgroup_size,
        "overall": overall,
        "subgroups": subgroups,
        "subgroup_recall_gaps": subgroup_recall_gaps,
        "interpretation": "Metrics describe only predictions with recorded outcomes; subgroup comparisons need adequate sample sizes and clinical review.",
    }

def check_retraining_triggers(
    monitoring_reports: MonitoringReports,
    retraining_config: config.RetrainingConfig,
    current_date: datetime.date = None
) -> (bool, List[str]):
    """Evaluate scheduled, feature-drift, prediction-drift and labeled-performance triggers.

    Data-quality failures are reported separately as issues to investigate/fix; they do not
    automatically recommend retraining on potentially corrupted data.
    """
    retrain_needed = False
    reasons = []
    current_date = current_date or datetime.date.today()

    if retraining_config.retraining_schedule == "monthly" and current_date.day == 1:
        retrain_needed = True
        reasons.append("Scheduled retraining due (monthly on 1st day).")
    elif retraining_config.retraining_schedule == "weekly" and current_date.weekday() == 0:
        retrain_needed = True
        reasons.append("Scheduled retraining due (weekly on Monday).")

    drift = monitoring_reports.data_drift
    drift_checks = [
        (abs(drift.age_mean_shift_ratio) > retraining_config.drift_thresholds.age_mean_shift_ratio,
         f"Age mean shift {drift.age_mean_shift_ratio:.3f} exceeds threshold {retraining_config.drift_thresholds.age_mean_shift_ratio:.3f}."),
        (abs(drift.bmi_mean_shift_ratio) > retraining_config.drift_thresholds.bmi_mean_shift_ratio,
         f"BMI mean shift {drift.bmi_mean_shift_ratio:.3f} exceeds threshold {retraining_config.drift_thresholds.bmi_mean_shift_ratio:.3f}."),
        (drift.age_out_of_range_ratio > retraining_config.drift_thresholds.age_out_of_range_ratio,
         f"Age out-of-range ratio {drift.age_out_of_range_ratio:.3f} exceeds configured threshold."),
        (drift.bmi_out_of_range_ratio > retraining_config.drift_thresholds.bmi_out_of_range_ratio,
         f"BMI out-of-range ratio {drift.bmi_out_of_range_ratio:.3f} exceeds configured threshold."),
        (drift.overall_psi > retraining_config.drift_thresholds.overall_psi,
         f"Input feature PSI {drift.overall_psi:.3f} exceeds threshold {retraining_config.drift_thresholds.overall_psi:.3f}."),
    ]
    for triggered, reason in drift_checks:
        if triggered:
            retrain_needed = True
            reasons.append(reason)

    if monitoring_reports.model_performance.has_ground_truth:
        perf = monitoring_reports.model_performance
        thresholds = retraining_config.performance_thresholds
        if perf.roc_auc is not None:
            if perf.roc_auc < thresholds.min_roc_auc:
                retrain_needed = True
                reasons.append(f"Labeled ROC-AUC {perf.roc_auc:.3f} is below minimum {thresholds.min_roc_auc:.3f}.")
            elif thresholds.baseline_roc_auc - perf.roc_auc > thresholds.max_auc_drop:
                retrain_needed = True
                reasons.append(f"Labeled ROC-AUC dropped more than {thresholds.max_auc_drop:.3f} from baseline {thresholds.baseline_roc_auc:.3f}.")
        if perf.f1_score is not None and perf.f1_score < thresholds.min_f1_score:
            retrain_needed = True
            reasons.append(f"Labeled F1 {perf.f1_score:.3f} is below minimum {thresholds.min_f1_score:.3f}.")

    prediction = monitoring_reports.prediction_drift
    prediction_threshold = retraining_config.prediction_drift_thresholds
    if prediction.js_divergence > prediction_threshold.js_divergence:
        retrain_needed = True
        reasons.append(f"Prediction probability JS divergence {prediction.js_divergence:.3f} exceeds threshold {prediction_threshold.js_divergence:.3f}.")
    if prediction.class_distribution_js_divergence > prediction_threshold.js_divergence:
        retrain_needed = True
        reasons.append(f"Predicted class-distribution JS divergence {prediction.class_distribution_js_divergence:.3f} exceeds threshold {prediction_threshold.js_divergence:.3f}.")
    if prediction.probability_psi > prediction_threshold.probability_psi:
        retrain_needed = True
        reasons.append(f"Prediction probability PSI {prediction.probability_psi:.3f} exceeds threshold {prediction_threshold.probability_psi:.3f}.")

    # Keep ordering stable and avoid duplicate messages. Quality issues are intentionally
    # handled as data-quality alerts, not as a signal to retrain on bad input data.
    return retrain_needed, list(dict.fromkeys(reasons))


def calculate_psi(
    baseline_values: pd.Series,
    current_values: pd.Series,
    number_of_bins: int = 10,
    epsilon: float = 1e-6
) -> float:
    """
    Calculate Population Stability Index (PSI) for one numeric feature.
    Bin boundaries are derived from baseline quantiles and then applied
    consistently to both baseline and current data.
    """
    baseline = pd.to_numeric(baseline_values, errors="coerce").dropna().to_numpy()
    current = pd.to_numeric(current_values, errors="coerce").dropna().to_numpy()

    if baseline.size == 0 or current.size == 0:
        raise ValueError("Baseline and current values must both contain numeric observations.")
    if number_of_bins < 2:
        raise ValueError("number_of_bins must be at least 2.")

    quantiles = np.linspace(0, 1, number_of_bins + 1)
    edges = np.unique(np.quantile(baseline, quantiles))

    # Constant or near-constant baseline: use one central split so the
    # metric remains defined and can still detect values outside baseline.
    if edges.size < 2:
        value = float(edges[0])
        edges = np.array([-np.inf, value, np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    baseline_counts, _ = np.histogram(baseline, bins=edges)
    current_counts, _ = np.histogram(current, bins=edges)

    baseline_pct = baseline_counts / baseline_counts.sum()
    current_pct = current_counts / current_counts.sum()

    baseline_pct = np.clip(baseline_pct, epsilon, None)
    current_pct = np.clip(current_pct, epsilon, None)

    return float(np.sum((current_pct - baseline_pct) *
                        np.log(current_pct / baseline_pct)))


def calculate_js_divergence(
    baseline_values: pd.Series,
    current_values: pd.Series,
    number_of_bins: int = 10,
    epsilon: float = 1e-10,
) -> float:
    """Calculate bounded Jensen-Shannon divergence (base 2) for numeric distributions.

    Histogram edges are based on baseline quantiles and reused for current values.
    The returned value is between 0 (identical) and 1 (maximally different).
    """
    baseline = pd.to_numeric(baseline_values, errors="coerce").dropna().to_numpy()
    current = pd.to_numeric(current_values, errors="coerce").dropna().to_numpy()
    if baseline.size == 0 or current.size == 0:
        raise ValueError("Baseline and current values must both contain numeric observations for JSD.")
    if number_of_bins < 2:
        raise ValueError("number_of_bins must be at least 2.")

    edges = np.unique(np.quantile(baseline, np.linspace(0, 1, number_of_bins + 1)))
    if edges.size < 2:
        edges = np.array([-np.inf, float(edges[0]), np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(baseline, bins=edges)[0].astype(float)
    q = np.histogram(current, bins=edges)[0].astype(float)
    p /= p.sum()
    q /= q.sum()
    p = np.clip(p, epsilon, None); p /= p.sum()
    q = np.clip(q, epsilon, None); q /= q.sum()
    midpoint = 0.5 * (p + q)
    divergence = 0.5 * np.sum(p * np.log2(p / midpoint)) + 0.5 * np.sum(q * np.log2(q / midpoint))
    return float(np.clip(divergence, 0.0, 1.0))


def calculate_categorical_js_divergence(
    baseline_values: pd.Series, current_values: pd.Series, categories=(0, 1), epsilon: float = 1e-10
) -> float:
    """Calculate base-2 Jensen-Shannon divergence for a small categorical distribution."""
    p = np.array([(pd.to_numeric(baseline_values, errors="coerce") == value).sum() for value in categories], dtype=float)
    q = np.array([(pd.to_numeric(current_values, errors="coerce") == value).sum() for value in categories], dtype=float)
    if p.sum() == 0 or q.sum() == 0:
        raise ValueError("Both class distributions must contain at least one valid class 0/1 prediction.")
    p /= p.sum(); q /= q.sum()
    p = np.clip(p, epsilon, None); p /= p.sum()
    q = np.clip(q, epsilon, None); q /= q.sum()
    midpoint = 0.5 * (p + q)
    value = 0.5 * np.sum(p * np.log2(p / midpoint)) + 0.5 * np.sum(q * np.log2(q / midpoint))
    return float(np.clip(value, 0.0, 1.0))


def analyze_prediction_log(
    baseline_data_path: str = None,
    prediction_log_path: str = None,
    features: tuple = ("age", "bmi", "avg_glucose_level"),
    number_of_bins: int = 10
) -> Dict[str, Any]:
    """Compare logged inputs and outputs with training-baseline model predictions."""
    import joblib

    baseline_data_path = baseline_data_path or os.path.join(config.DATA_DIR, config.MASTER_TRAINING_DATA_FILENAME)
    prediction_log_path = prediction_log_path or os.path.join(config.ARTIFACTS_DIR, "prediction_monitoring_log.csv")
    if not os.path.exists(baseline_data_path):
        raise FileNotFoundError(f"Training baseline dataset not found: {baseline_data_path}")
    if not os.path.exists(prediction_log_path):
        raise FileNotFoundError(f"Prediction log not found: {prediction_log_path}. Send prediction requests to the API first.")

    baseline_df = pd.read_csv(baseline_data_path)
    current_df = pd.read_csv(prediction_log_path)
    if current_df.empty:
        raise ValueError("Prediction monitoring log contains no prediction records.")
    required_log_columns = {"prediction_probability", "prediction_class"}
    missing_log_columns = sorted(required_log_columns - set(current_df.columns))
    if missing_log_columns:
        raise ValueError(f"Prediction log is missing required output columns: {missing_log_columns}")

    feature_psi = {}
    for feature in features:
        if feature in baseline_df.columns and feature in current_df.columns:
            feature_psi[feature] = calculate_psi(baseline_df[feature], current_df[feature], number_of_bins)
    if not feature_psi:
        raise ValueError("No shared numeric input features found between baseline and prediction log.")

    model_path = os.path.join(config.MODELS_DIR, config.PROMOTED_MODEL_FILENAME)
    if not os.path.exists(model_path):
        model_path = os.path.join(config.MODELS_DIR, config.MODEL_FILENAME)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No model available for baseline prediction drift analysis in {config.MODELS_DIR}.")
    missing_model_features = sorted(set(config.MODEL_FEATURES_COLUMNS) - set(baseline_df.columns))
    if missing_model_features:
        raise ValueError(f"Baseline dataset is missing model features: {missing_model_features}")

    baseline_model = joblib.load(model_path)
    baseline_probabilities = pd.Series(baseline_model.predict_proba(baseline_df[config.MODEL_FEATURES_COLUMNS])[:, 1])
    current_probabilities = pd.to_numeric(current_df["prediction_probability"], errors="coerce")
    current_classes = pd.to_numeric(current_df["prediction_class"], errors="coerce")
    valid_probabilities = current_probabilities.dropna()
    valid_classes = current_classes[current_classes.isin([0, 1])]
    if valid_probabilities.empty or valid_classes.empty:
        raise ValueError("Prediction log contains no valid probabilities or binary predicted classes.")

    probability_psi = calculate_psi(baseline_probabilities, valid_probabilities, number_of_bins)
    probability_js = calculate_js_divergence(baseline_probabilities, valid_probabilities, number_of_bins)
    baseline_classes = (baseline_probabilities >= 0.5).astype(int)
    class_js = calculate_categorical_js_divergence(baseline_classes, valid_classes)
    baseline_positive_rate = float((baseline_classes == 1).mean())
    current_positive_rate = float((valid_classes == 1).mean())
    quality = summarize_input_quality(current_df)

    return {
        "baseline_dataset": os.path.basename(baseline_data_path),
        "prediction_log": os.path.basename(prediction_log_path),
        "baseline_model": os.path.basename(model_path),
        "baseline_rows": int(len(baseline_df)),
        "prediction_rows": int(len(current_df)),
        "input_feature_psi": feature_psi,
        "overall_input_psi": float(np.mean(list(feature_psi.values()))),
        "prediction_probability_psi": probability_psi,
        "prediction_probability_js_divergence": probability_js,
        "prediction_class_distribution": {
            "baseline": {"class_0_rate": 1.0 - baseline_positive_rate, "class_1_rate": baseline_positive_rate},
            "current": {"class_0_rate": 1.0 - current_positive_rate, "class_1_rate": current_positive_rate},
            "js_divergence": class_js,
        },
        "prediction_probability_baseline": "Current selected model scores on the training baseline; this is a drift reference, not an unbiased performance estimate.",
        "data_quality": quality,
        "alerts": _monitoring_alerts(
            feature_psi, probability_psi, quality, probability_js, class_js
        ),
        "interpretation": "PSI < 0.10: little or no shift; 0.10–0.20: moderate shift; PSI >= 0.20: substantial shift. Jensen-Shannon divergence is bounded from 0 to 1. Review sample size and context before acting.",
    }


def _monitoring_alerts(
    input_feature_psi: Dict[str, float],
    probability_psi: float,
    data_quality: Dict[str, Any],
    probability_js: float = 0.0,
    class_js: float = 0.0,
) -> List[str]:
    """Apply configured drift and data-quality thresholds."""
    alerts = []
    thresholds = config.RetrainingConfig()
    if any(value > thresholds.drift_thresholds.overall_psi for value in input_feature_psi.values()):
        alerts.append(f"At least one input feature PSI exceeds {thresholds.drift_thresholds.overall_psi:.2f}.")
    if probability_psi > thresholds.prediction_drift_thresholds.probability_psi:
        alerts.append(f"Prediction probability PSI exceeds {thresholds.prediction_drift_thresholds.probability_psi:.2f}.")
    if probability_js > thresholds.prediction_drift_thresholds.js_divergence:
        alerts.append(f"Prediction probability JS divergence exceeds {thresholds.prediction_drift_thresholds.js_divergence:.2f}.")
    if class_js > thresholds.prediction_drift_thresholds.js_divergence:
        alerts.append(f"Predicted class-distribution JS divergence exceeds {thresholds.prediction_drift_thresholds.js_divergence:.2f}.")
    if data_quality["schema_violation_detected"]:
        alerts.append("Prediction log has a schema violation.")
    if data_quality["null_rate_exceeded"]:
        alerts.append("At least one required input has a null rate above 5%.")
    if data_quality["invalid_value_total"]:
        alerts.append(f"Prediction log contains {data_quality['invalid_value_total']} invalid feature values.")
    if data_quality["missing_prediction_id_count"]:
        alerts.append(f"{data_quality['missing_prediction_id_count']} prediction records lack correlation IDs; outcome metrics cannot use those records.")
    return alerts


def save_prediction_drift_report(report: Dict[str, Any], output_path: str = None) -> str:
    """Save the PSI monitoring result as a timestamped JSON report."""
    import json

    os.makedirs(config.EVAL_ARTIFACTS_DIR, exist_ok=True)
    if output_path is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(
            config.EVAL_ARTIFACTS_DIR, f"monitoring_report_{timestamp}.json"
        )

    with open(output_path, "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=4)

    return output_path


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == "--analyze":
        try:
            report = analyze_prediction_log()
            outcome_path = os.path.join(config.ARTIFACTS_DIR, "prediction_outcomes.csv")
            monitoring_reports = MonitoringReports(
                data_drift=DataDriftReport(overall_psi=report["overall_input_psi"]),
                prediction_drift=PredictionDriftReport(
                    js_divergence=report["prediction_probability_js_divergence"],
                    probability_psi=report["prediction_probability_psi"],
                    class_distribution_js_divergence=report["prediction_class_distribution"]["js_divergence"],
                    baseline_positive_prediction_rate=report["prediction_class_distribution"]["baseline"]["class_1_rate"],
                    current_positive_prediction_rate=report["prediction_class_distribution"]["current"]["class_1_rate"],
                ),
                data_quality=DataQualityReport(
                    null_rate_exceeded=report["data_quality"]["null_rate_exceeded"],
                    schema_violation_detected=report["data_quality"]["schema_violation_detected"],
                ),
            )

            if os.path.exists(outcome_path):
                performance = analyze_labeled_performance(
                    os.path.join(config.ARTIFACTS_DIR, "prediction_monitoring_log.csv"), outcome_path
                )
                report["labeled_performance"] = performance
                overall = performance["overall"]
                monitoring_reports.model_performance = ModelPerformanceReport(
                    has_ground_truth=True, roc_auc=overall["roc_auc"], f1_score=overall["f1_score"]
                )
                thresholds = config.RetrainingConfig().performance_thresholds
                for feature, gap in performance["subgroup_recall_gaps"].items():
                    if gap is not None and gap > thresholds.max_subgroup_recall_gap:
                        report["alerts"].append(
                            f"Recall gap across adequately sized {feature} subgroups is {gap:.3f}, above {thresholds.max_subgroup_recall_gap:.2f}."
                        )
            else:
                report["labeled_performance"] = {
                    "available": False,
                    "reason": "No outcome labels recorded yet; submit verified labels to POST /outcomes."
                }

            retrain, reasons = check_retraining_triggers(monitoring_reports, config.RetrainingConfig())
            report["retraining_assessment"] = {
                "retraining_recommended": retrain,
                "reasons": reasons,
                "note": "This is a monitoring recommendation only; retraining and model promotion remain manual decisions."
            }
            report["alerts"] = list(dict.fromkeys(report["alerts"] + reasons))
            report_path = save_prediction_drift_report(report)

            print("Monitoring analysis completed.")
            print(f"Baseline rows: {report['baseline_rows']}")
            print(f"Prediction rows: {report['prediction_rows']}")
            for feature, value in report["input_feature_psi"].items():
                print(f"{feature} PSI: {value:.4f}")
            print(f"Overall input PSI: {report['overall_input_psi']:.4f}")
            print(f"Prediction probability PSI: {report['prediction_probability_psi']:.4f}")
            print(f"Prediction probability JSD: {report['prediction_probability_js_divergence']:.4f}")
            print(f"Predicted class distribution: {report['prediction_class_distribution']}")
            print(f"Predicted class JSD: {report['prediction_class_distribution']['js_divergence']:.4f}")
            print(f"Labeled performance available: {report['labeled_performance'].get('available', True)}")
            print(f"Retraining recommended: {retrain}")
            for reason in reasons:
                print(f"RETRAINING SIGNAL: {reason}")
            for alert in report["alerts"]:
                print(f"ALERT: {alert}")
            print(f"Report saved to: {report_path}")
        except Exception as error:
            print(f"Monitoring analysis failed: {error}")
            raise
        sys.exit(0)

    print("Running monitoring.py in standalone mode (for demonstration).")

    # Simulate baseline statistics (these would typically be loaded from artifacts)
    baseline_stats = {
        'age': {
            'min_value': 0.08,
            'max_value': 82.00,
            'mean': 43.12,
            'std': 22.65
        },
        'bmi': {
            'min_value': 10.30,
            'max_value': 97.60,
            'mean': 28.88,
            'std': 7.75
        }
    }

    # Create a dummy DataFrame for data_quality_drift_check demonstration
    # This mimics the 'simulated_prod_data' after basic cleaning
    data = {
        'age': [45.0, 22.0, 78.0, 15.0, 55.0, 130.0, -5.0],
        'bmi': [25.0, 30.0, 18.0, 20.0, 99.0, 29.0, 31.0],
        'gender': ['Male', 'Female', 'Male', 'Female', 'Female', 'Male', 'Female']
    }
    dummy_new_data = pd.DataFrame(data)

    print("\n--- Data Quality/Drift Check Demonstration ---")
    issues = data_quality_drift_check(dummy_new_data, baseline_stats)
    if issues:
        for issue in issues:
            print(issue)
    else:
        print("No data quality or drift issues detected in dummy data.")

    print("\n--- Retraining Trigger Check Demonstration ---")
    retraining_config = config.RetrainingConfig()
    today = datetime.date.today()

    # Scenario 1: No issues, scheduled retraining is not due
    print("\nScenario 1: No issues, scheduled retraining is not due")
    mock_reports_no_issues = MonitoringReports(
        data_drift=DataDriftReport(age_mean_shift_ratio=0.01, bmi_mean_shift_ratio=0.005),
        model_performance=ModelPerformanceReport(has_ground_truth=True, roc_auc=0.78, f1_score=0.68),
        prediction_drift=PredictionDriftReport(js_divergence=0.05),
        data_quality=DataQualityReport(null_rate_exceeded=False, schema_violation_detected=False)
    )
    # Simulate a date where scheduled retraining is NOT due (e.g., any day other than 1st of month)
    today_not_1st = datetime.date(2023, 10, 15)
    retrain, reasons = check_retraining_triggers(mock_reports_no_issues, retraining_config, current_date=today_not_1st)
    print(f"Retrain Needed: {retrain}")
    print(f"Reasons: {reasons}")

    # Scenario 2: Scheduled retraining is due
    print("\nScenario 2: Scheduled retraining is due")
    # Simulate a date where scheduled retraining IS due (e.g., 1st of month)
    today_1st = datetime.date(2023, 11, 1)
    retrain, reasons = check_retraining_triggers(mock_reports_no_issues, retraining_config, current_date=today_1st)
    print(f"Retrain Needed: {retrain}")
    print(f"Reasons: {reasons}")

    # Scenario 3: Data Drift Detected (Age mean shift)
    print("\nScenario 3: Data Drift Detected (Age mean shift)")
    mock_reports_data_drift = MonitoringReports(
        data_drift=DataDriftReport(age_mean_shift_ratio=0.18, bmi_mean_shift_ratio=0.02, overall_psi=0.07), # Age shift > threshold
        model_performance=ModelPerformanceReport(has_ground_truth=True, roc_auc=0.77, f1_score=0.67),
        prediction_drift=PredictionDriftReport(js_divergence=0.08),
        data_quality=DataQualityReport(null_rate_exceeded=False, schema_violation_detected=False)
    )
    retrain, reasons = check_retraining_triggers(mock_reports_data_drift, retraining_config, current_date=today_not_1st)
    print(f"Retrain Needed: {retrain}")
    print(f"Reasons: {reasons}")

    # Scenario 4: Model Performance Degradation Detected (ROC-AUC drop)
    print("\nScenario 4: Model Performance Degradation Detected (ROC-AUC drop)")
    mock_reports_performance_degradation = MonitoringReports(
        data_drift=DataDriftReport(age_mean_shift_ratio=0.03, bmi_mean_shift_ratio=0.01),
        model_performance=ModelPerformanceReport(has_ground_truth=True, roc_auc=0.74, f1_score=0.63), # AUC below min_roc_auc
        prediction_drift=PredictionDriftReport(js_divergence=0.06),
        data_quality=DataQualityReport(null_rate_exceeded=False, schema_violation_detected=False)
    )
    retrain, reasons = check_retraining_triggers(mock_reports_performance_degradation, retraining_config, current_date=today_not_1st)
    print(f"Retrain Needed: {retrain}")
    print(f"Reasons: {reasons}")

    # Scenario 5: Multiple Triggers (BMI out of range, Prediction Drift)
    print("\nScenario 5: Multiple Triggers (BMI out of range, Prediction Drift)")
    mock_reports_multiple_triggers = MonitoringReports(
        data_drift=DataDriftReport(
            age_mean_shift_ratio=0.05,
            bmi_mean_shift_ratio=0.03,
            age_out_of_range_ratio=0.005,
            bmi_out_of_range_ratio=0.02 # bmi out of range > threshold
        ),
        model_performance=ModelPerformanceReport(has_ground_truth=True, roc_auc=0.77, f1_score=0.66),
        prediction_drift=PredictionDriftReport(js_divergence=0.18), # js divergence > threshold
        data_quality=DataQualityReport(null_rate_exceeded=False, schema_violation_detected=False)
    )
    retrain, reasons = check_retraining_triggers(mock_reports_multiple_triggers, retraining_config, current_date=today_not_1st)
    print(f"Retrain Needed: {retrain}")
    print(f"Reasons: {reasons}")
