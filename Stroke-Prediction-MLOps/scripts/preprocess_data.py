
import pandas as pd
import numpy as np
import os
import joblib
import sys
import json

# Add the directory containing config.py to sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, os.pardir))
config_path = os.path.join(project_root, 'config')
if config_path not in sys.path:
    sys.path.insert(0, config_path)
import config

def preprocess_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies initial cleaning steps to the raw DataFrame.
    - Handles 'Other' in gender column by dropping the row.
    - Imputes missing BMI values with the pre-calculated mean BMI from config.
    """
    df_cleaned = df[df['gender'] != 'Other'].copy()
    df_cleaned['bmi'] = df_cleaned['bmi'].fillna(config.MEAN_BMI)
    return df_cleaned

def feature_engineer_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies feature engineering steps to a cleaned DataFrame.
    - Drops 'id' column.
    - Creates 'age_group' and 'bmi_category' features by binning.
    - Creates 'hypertension_heart_disease' interaction feature.
    - One-hot encodes specified categorical columns.
    - Drops original categorical columns after one-hot encoding.
    - Aligns columns with the `config.MODEL_FEATURES_COLUMNS` to ensure consistency.
    """
    df_features = df.drop('id', axis=1, errors='ignore') # Use errors='ignore' in case 'id' is already dropped

    # Create age_group and bmi_category BEFORE one-hot encoding
    df_features['age_group'] = pd.cut(df_features['age'], bins=config.AGE_BINS, labels=config.AGE_LABELS, right=False)
    df_features['bmi_category'] = pd.cut(df_features['bmi'], bins=config.BMI_BINS, labels=config.BMI_LABELS, right=True)

    # Interaction Feature: Hypertension and Heart Disease
    df_features['hypertension_heart_disease'] = ((df_features['hypertension'] == 1) & (df_features['heart_disease'] == 1)).astype(int)

    # List of all categorical columns to be one-hot encoded, including the newly created ones
    cols_to_encode = config.CATEGORICAL_COLS

    df_features_encoded = pd.get_dummies(df_features, columns=cols_to_encode, drop_first=True)

    # Drop original categorical columns after encoding
    non_numeric_cols = df_features_encoded.select_dtypes(exclude=[np.number, bool]).columns
    df_features_final = df_features_encoded.drop(columns=non_numeric_cols, errors='ignore')

    # Crucial: Reindex to ensure all expected model features are present, filling missing with 0
    df_features_aligned = df_features_final.reindex(columns=config.MODEL_FEATURES_COLUMNS, fill_value=0)

    # Convert boolean columns to int (0 or 1) to prevent NaN issues during concatenation due to dtype mismatch
    for col in config.MODEL_FEATURES_COLUMNS:
        if col in df_features_aligned.columns and df_features_aligned[col].dtype == 'bool':
            df_features_aligned[col] = df_features_aligned[col].astype(int)

    # Explicitly fill any remaining NaNs with 0 (defensive step)
    df_features_aligned = df_features_aligned.fillna(0)

    return df_features_aligned

def preprocess_for_inference(raw_data: dict, model_features_columns: list) -> pd.DataFrame:
    """
    Preprocesses raw input data for inference, applying the same steps as training.
    Uses configuration parameters directly from the config module.
    """
    df_inference = pd.DataFrame([raw_data])
    df_inference['bmi'] = df_inference['bmi'].fillna(config.MEAN_BMI)
    df_inference['age_group'] = pd.cut(df_inference['age'], bins=config.AGE_BINS, labels=config.AGE_LABELS, right=False)
    df_inference['bmi_category'] = pd.cut(df_inference['bmi'], bins=config.BMI_BINS, labels=config.BMI_LABELS, right=True)
    df_inference['hypertension_heart_disease'] = ((df_inference['hypertension'] == 1) & (df_inference['heart_disease'] == 1)).astype(int)

    # One-Hot Encoding for categorical features
    # Ensure original column names for one-hot encoding are preserved
    cols_to_encode = config.CATEGORICAL_COLS
    df_inference_processed = pd.get_dummies(df_inference, columns=cols_to_encode, drop_first=True)

    # Drop original categorical columns after encoding
    non_numeric_cols = df_inference_processed.select_dtypes(exclude=[np.number, bool]).columns
    df_inference_processed = df_inference_processed.drop(columns=non_numeric_cols, errors='ignore')

    # Crucial: Align columns with the model's expected feature set
    # This handles cases where new data might miss a category or have an unseen category
    processed_features = df_inference_processed.reindex(columns=model_features_columns, fill_value=0)

    # Convert boolean columns to int (0 or 1) to prevent NaN issues during concatenation due to dtype mismatch
    for col in model_features_columns:
        if col in processed_features.columns and processed_features[col].dtype == 'bool':
            processed_features[col] = processed_features[col].astype(int)

    # Explicitly fill any remaining NaNs with 0 (defensive step)
    processed_features = processed_features.fillna(0)

    return processed_features

def save_preprocessing_artifacts(artifacts_dir: str):
    """
    Saves preprocessing parameters as a JSON artifact.
    """
    os.makedirs(artifacts_dir, exist_ok=True)

    # Handle np.inf for JSON serialization
    age_bins_serializable = [('Infinity' if x == np.inf else x) for x in config.AGE_BINS]
    bmi_bins_serializable = [('Infinity' if x == np.inf else x) for x in config.BMI_BINS]

    preprocessing_params = {
        'MEAN_BMI': config.MEAN_BMI,
        'AGE_BINS': age_bins_serializable,
        'AGE_LABELS': config.AGE_LABELS,
        'BMI_BINS': bmi_bins_serializable,
        'BMI_LABELS': config.BMI_LABELS,
        'CATEGORICAL_COLS': config.CATEGORICAL_COLS,
        'MODEL_FEATURES_COLUMNS': config.MODEL_FEATURES_COLUMNS
    }

    artifact_path = os.path.join(artifacts_dir, 'preprocessing_parameters.json')
    with open(artifact_path, 'w') as f:
        json.dump(preprocessing_params, f, indent=4)
    print(f"Preprocessing parameters saved to: {artifact_path}")

if __name__ == '__main__':
    print("This script is primarily a module for preprocessing functions.")
    print("It can be imported and used in other scripts like ingest_data.py or train.py.")
