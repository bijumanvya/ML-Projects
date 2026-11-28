
import os
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any

# --- Paths Configuration ---
PROJECT_ROOT_DIR = os.path.abspath(os.environ.get(
    'MLOPS_PROJECT_ROOT', os.path.join(os.path.dirname(__file__), os.pardir)
))
DATA_DIR = os.path.abspath(os.environ.get('MLOPS_DATA_DIR', os.path.join(PROJECT_ROOT_DIR, 'data')))
MODELS_DIR = os.path.join(PROJECT_ROOT_DIR, 'models')
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT_DIR, 'artifacts')
EVAL_ARTIFACTS_DIR = os.path.join(ARTIFACTS_DIR, 'eval')
PREPROCESSING_ARTIFACTS_DIR = os.path.join(ARTIFACTS_DIR, 'preprocessing')
SCRIPTS_DIR = os.path.join(PROJECT_ROOT_DIR, 'scripts')
SERVICES_DIR = os.path.join(PROJECT_ROOT_DIR, 'services')
CONFIG_DIR = os.path.join(PROJECT_ROOT_DIR, 'config')

# --- File Names ---
RAW_DATA_FILENAME = 'healthcare-dataset-stroke-data.csv'
MASTER_TRAINING_DATA_FILENAME = 'master_stroke_training_data.csv'
INGESTION_LOG_FILENAME = 'ingestion_log.txt'
MODEL_FILENAME = 'logistic_regression_stroke_model.joblib'
PROMOTED_MODEL_FILENAME = 'promoted_stroke_model.joblib'
EVALUATION_REPORT_FILENAME_PREFIX = 'evaluation_report_'

# --- Preprocessing Parameters ---
MEAN_BMI = 28.889379893988643
AGE_BINS = [0, 18, 45, 65, float('inf')]
AGE_LABELS = ['Child', 'Adult', 'Middle-Aged', 'Senior']
BMI_BINS = [0, 18.5, 24.9, 29.9, 34.9, 39.9, float('inf')]
BMI_LABELS = ['Underweight', 'Normal', 'Overweight', 'Obesity_Class_I', 'Obesity_Class_II', 'Obesity_Class_III']
CATEGORICAL_COLS = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status', 'age_group', 'bmi_category']
MODEL_FEATURES_COLUMNS = ['age', 'hypertension', 'heart_disease', 'avg_glucose_level', 'bmi', 'hypertension_heart_disease', 'gender_Male', 'ever_married_Yes', 'work_type_Never_worked', 'work_type_Private', 'work_type_Self-employed', 'work_type_children', 'Residence_type_Urban', 'smoking_status_formerly smoked', 'smoking_status_never smoked', 'smoking_status_smokes', 'age_group_Adult', 'age_group_Middle-Aged', 'age_group_Senior', 'bmi_category_Normal', 'bmi_category_Overweight', 'bmi_category_Obesity_Class_I', 'bmi_category_Obesity_Class_II', 'bmi_category_Obesity_Class_III']

# --- Model Training & Evaluation Configuration ---
RANDOM_STATE = 42
TEST_SIZE = 0.2
BASELINE_ROC_AUC = 0.8389
PROMOTION_THRESHOLD_AUC = 0.8
MAX_AUC_DEGRADATION = 0.01
MIN_IMPROVEMENT_FOR_CONSIDERATION = 0.005

# --- Monitoring & Retraining Configuration ---
@dataclass
class DriftThresholds:
    age_mean_shift_ratio: float = 0.1
    bmi_mean_shift_ratio: float = 0.05
    age_out_of_range_ratio: float = 0.01
    bmi_out_of_range_ratio: float = 0.01
    overall_psi: float = 0.1

@dataclass
class PerformanceThresholds:
    # Baseline from the latest validation evaluation (ROC-AUC = 0.8389).
    baseline_roc_auc: float = 0.8389
    min_roc_auc: float = 0.75
    max_auc_drop: float = 0.02
    # Provisional guardrail below observed validation F1 = 0.2071 at threshold 0.50.
    # Revisit after the classification threshold is calibrated.
    min_f1_score: float = 0.18
    # Review this provisional subgroup recall gap with clinical stakeholders.
    max_subgroup_recall_gap: float = 0.15

@dataclass
class PredictionDriftThresholds:
    js_divergence: float = 0.15
    probability_psi: float = 0.1

@dataclass
class RetrainingConfig:
    retraining_schedule: str = "monthly"
    drift_thresholds: DriftThresholds = field(default_factory=DriftThresholds)
    performance_thresholds: PerformanceThresholds = field(default_factory=PerformanceThresholds)
    prediction_drift_thresholds: PredictionDriftThresholds = field(default_factory=PredictionDriftThresholds)
