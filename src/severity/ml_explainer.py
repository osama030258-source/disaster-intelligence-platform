"""
ML Explainability Layer — Phase 3, Step 5

The rule_engine.py severity_score is the system's actual source of truth
(deterministic, auditable). This module trains an XGBoost regressor as a
SURROGATE model that learns to reproduce the rule engine's own scores from
the raw input features, purely so SHAP can decompose each prediction into
per-feature contributions.

Why a surrogate model instead of feeding SHAP straight into the rule engine:
the rule engine's logic is a mix of conditional branches (different sensor
signals for different disaster types), which weighted-sum SHAP tools can't
introspect directly. Training a regressor to mimic its behavior gives SHAP
a tree structure it CAN decompose, and because the surrogate is fit to
reproduce the rule engine (not to predict some unrelated ground truth), a
high surrogate R^2 means "SHAP's explanation is a faithful proxy for the
rule engine's actual reasoning" — which is exactly the property we need.

Note on dataset size: 44 events is small for a genuinely predictive model.
That's not the goal here — the surrogate only needs to fit the rule
engine's own deterministic function well, which is a much easier target
than predicting real-world unseen outcomes.
"""

import sys
import os
import json

import numpy as np
import pandas as pd
import xgboost as xgb
import shap

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.severity.feature_builder import build_features
from src.severity.rule_engine import score_all_events


# ============================================================
# CONFIG
# ============================================================

_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models")
_MODEL_PATH = os.path.join(_MODEL_DIR, "severity_xgb_surrogate.json")
_FEATURE_COLS_PATH = os.path.join(_MODEL_DIR, "severity_feature_columns.json")

NUMERIC_FEATURE_COLS = [
    "density_multiplier", "infra_vulnerability_multiplier", "hospital_capacity_score", "city_population",
    "max_water_level_m", "avg_water_level_m", "max_seismic_activity", "avg_seismic_activity", "sensor_reading_count",
    "max_rainfall_mm", "avg_rainfall_mm", "max_wind_speed_kmh", "avg_wind_speed_kmh", "avg_humidity_pct", "weather_reading_count",
    "avg_congestion_pct", "max_congestion_pct", "avg_speed_kmh", "min_speed_kmh", "traffic_reading_count",
    "nlp_prediction_count", "avg_nlp_confidence", "pct_high_urgency", "pct_type_match",
    "data_completeness",
]


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_training_data():
    """
    Build the feature matrix (X) and target vector (y = rule engine's
    severity_score) for the surrogate model. disaster_type is one-hot
    encoded since it's a key driver in the rule engine but categorical.
    """
    features_df = build_features()
    scores_df = score_all_events(features_df)

    merged = features_df.merge(
        scores_df[["event_id", "severity_score"]], on="event_id"
    )

    disaster_dummies = pd.get_dummies(merged["disaster_type"], prefix="type")
    X = pd.concat([merged[NUMERIC_FEATURE_COLS], disaster_dummies], axis=1)
    X = X.fillna(0.0)
    y = merged["severity_score"]

    return X, y, merged["event_id"]


# ============================================================
# TRAINING
# ============================================================

def train_surrogate_model():
    """Train the XGBoost surrogate model and persist it + its feature columns."""
    X, y, event_ids = prepare_training_data()

    model = xgb.XGBRegressor(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.9,
        random_state=42,
    )
    model.fit(X, y)

    # Fit quality check: this measures how faithfully the surrogate
    # reproduces the rule engine, NOT predictive skill on unseen events.
    preds = model.predict(X)
    r2 = 1 - np.sum((y - preds) ** 2) / np.sum((y - y.mean()) ** 2)
    mae = np.mean(np.abs(y - preds))

    os.makedirs(_MODEL_DIR, exist_ok=True)
    model.save_model(_MODEL_PATH)
    with open(_FEATURE_COLS_PATH, "w") as f:
        json.dump(list(X.columns), f)

    print(f"Surrogate model trained on {len(X)} events, {len(X.columns)} features.")
    print(f"Fit to rule engine — R^2: {r2:.4f}, MAE: {mae:.3f} (fidelity, not predictive accuracy)")

    return model, X, y, event_ids


# ============================================================
# LOADING (for inference without retraining)
# ============================================================

def load_surrogate_model():
    if not os.path.exists(_MODEL_PATH) or not os.path.exists(_FEATURE_COLS_PATH):
        raise FileNotFoundError(
            "Surrogate model not found. Run `python src/severity/ml_explainer.py` once to train it."
        )
    model = xgb.XGBRegressor()
    model.load_model(_MODEL_PATH)
    with open(_FEATURE_COLS_PATH) as f:
        feature_cols = json.load(f)
    return model, feature_cols


# ============================================================
# SHAP EXPLANATION
# ============================================================

def explain_event(event_id: str) -> dict:
    """
    Return a SHAP-based feature contribution breakdown for a single event.
    Positive values pushed the surrogate's severity estimate up, negative
    values pulled it down. base_value is the average severity score across
    all events (the starting point before any feature's influence).
    """
    model, feature_cols = load_surrogate_model()

    X, y, event_ids = prepare_training_data()
    # Ensure column order matches what the model was trained on
    X = X.reindex(columns=feature_cols, fill_value=0.0)

    if event_id not in event_ids.values:
        raise ValueError(f"event_id {event_id} not found in feature data")

    idx = event_ids[event_ids == event_id].index[0]
    row_X = X.loc[[idx]]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(row_X)

    contributions = {
        col: round(float(val), 3)
        for col, val in zip(feature_cols, shap_values.values[0])
    }
    # Sort by absolute impact, descending
    contributions_sorted = dict(
        sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
    )

    return {
        "event_id": event_id,
        "base_value": round(float(shap_values.base_values[0]), 3),
        "predicted_severity_by_surrogate": round(float(shap_values.base_values[0] + shap_values.values[0].sum()), 3),
        "actual_rule_engine_severity": round(float(y.loc[idx]), 3),
        "feature_contributions": contributions_sorted,
    }


if __name__ == "__main__":
    train_surrogate_model()

    # Quick sanity check: explain one event
    _, _, event_ids = prepare_training_data()
    sample_event_id = event_ids.iloc[0]
    print(f"\nSample explanation for event {sample_event_id}:")
    explanation = explain_event(sample_event_id)
    for k, v in list(explanation["feature_contributions"].items())[:8]:
        print(f"  {k:35s} {v:+.3f}")
    print(f"  base_value: {explanation['base_value']}")
    print(f"  surrogate prediction: {explanation['predicted_severity_by_surrogate']}")
    print(f"  actual rule-engine score: {explanation['actual_rule_engine_severity']}")