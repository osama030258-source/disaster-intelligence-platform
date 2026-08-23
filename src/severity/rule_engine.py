"""
Rule-Based Severity Scoring Engine — Phase 3

Takes the per-event feature table (from feature_builder.py) and computes,
for every event:
    - severity_score            (0-100)
    - population_impact         (estimated affected people)
    - infrastructure_damage     (low / medium / high / critical)
    - resource_requirement      (dict: ambulances, fire_units, rescue_teams,
                                  helicopters, medical_teams)
    - confidence_score          (0-1, based on data completeness + NLP agreement)

Design choice: deterministic, explicit weighted-sum scoring rather than a
black-box model. Every input signal's contribution is traceable, which
matters for a public-safety decision-support system. ml_explainer.py (next
step) trains an XGBoost regressor on these outputs purely to produce
SHAP-based feature-importance visualizations for the dashboard/report —
the rule engine below remains the actual source of truth.

Normalization notes (thresholds are simulation-realistic, not hydrology/
seismology textbook values, since this operates on synthetic sensor data):
    water_level_m      : 0m (dry) -> 5m+ (severe flood) essentially fits
                          the simulator's generated range
    seismic_activity    : Richter-like scale, 0 -> 8+ severe
    rainfall_mm         : 0 -> 300mm+ (severe monsoon/flash-flood range)
    wind_speed_kmh       : 0 -> 150 km/h+ (cyclone-level)
    congestion_pct       : 0-100, already a percentage
"""

import sys
import os

import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.severity.feature_builder import build_features


# ============================================================
# DISASTER TYPE BASE WEIGHTS
# ============================================================
# Base lethality/impact weight per disaster type (0-1), reflecting typical
# real-world severity potential independent of sensor readings. Combined
# multiplicatively with sensor-driven signals below.

DISASTER_TYPE_BASE_WEIGHT = {
    "earthquake": 0.90,
    "flood": 0.80,
    "building_collapse": 0.85,
    "chemical_leak": 0.85,
    "wildfire": 0.70,
    "landslide": 0.75,
    "road_accident": 0.40,
}

# Resource requirement baseline per disaster type (units needed at moderate severity)
RESOURCE_BASELINE = {
    "earthquake": {"ambulances": 8, "fire_units": 4, "rescue_teams": 6, "helicopters": 2, "medical_teams": 5},
    "flood": {"ambulances": 6, "fire_units": 2, "rescue_teams": 8, "helicopters": 3, "medical_teams": 4},
    "building_collapse": {"ambulances": 6, "fire_units": 5, "rescue_teams": 7, "helicopters": 1, "medical_teams": 4},
    "chemical_leak": {"ambulances": 5, "fire_units": 6, "rescue_teams": 3, "helicopters": 1, "medical_teams": 6},
    "wildfire": {"ambulances": 3, "fire_units": 8, "rescue_teams": 2, "helicopters": 2, "medical_teams": 2},
    "landslide": {"ambulances": 4, "fire_units": 2, "rescue_teams": 6, "helicopters": 2, "medical_teams": 3},
    "road_accident": {"ambulances": 3, "fire_units": 1, "rescue_teams": 1, "helicopters": 0, "medical_teams": 2},
}

INFRA_DAMAGE_LABELS = ["low", "medium", "high", "critical"]


# ============================================================
# NORMALIZATION HELPERS
# ============================================================

def _normalize(value, low, high):
    """Clip and scale a raw value into 0-1 given expected [low, high] range."""
    if pd.isna(value):
        return 0.0
    scaled = (value - low) / (high - low)
    return float(np.clip(scaled, 0.0, 1.0))


def _sensor_intensity_score(row) -> float:
    """
    Combine water level + seismic activity into a single 0-1 environmental
    intensity signal. Only the relevant sub-signal(s) for the disaster type
    are weighted in; irrelevant ones (e.g. seismic activity for a flood)
    are ignored rather than dragging the score toward 0.
    """
    disaster_type = row["disaster_type"]

    water_score = _normalize(row.get("max_water_level_m"), 0, 5)
    seismic_score = _normalize(row.get("max_seismic_activity"), 0, 8)
    rainfall_score = _normalize(row.get("max_rainfall_mm"), 0, 300)
    wind_score = _normalize(row.get("max_wind_speed_kmh"), 0, 150)

    if disaster_type == "flood":
        return float(np.mean([water_score, rainfall_score]))
    elif disaster_type == "earthquake":
        return seismic_score
    elif disaster_type == "landslide":
        return float(np.mean([water_score, rainfall_score])) * 0.7 + seismic_score * 0.3
    elif disaster_type == "wildfire":
        return float(np.mean([wind_score, 1 - _normalize(row.get("avg_humidity_pct"), 0, 100)]))
    else:
        # building_collapse, road_accident, chemical_leak: no direct
        # environmental sensor signal, rely on NLP/traffic/base weight instead
        return 0.5


def _traffic_disruption_score(row) -> float:
    """GPS/traffic congestion as a proxy for on-ground disruption."""
    return _normalize(row.get("avg_congestion_pct"), 0, 100)


def _nlp_urgency_score(row) -> float:
    """NLP-derived urgency, weighted by reporting confidence and volume."""
    pct_high = row.get("pct_high_urgency")
    avg_conf = row.get("avg_nlp_confidence")

    if pd.isna(pct_high):
        return 0.5  # no NLP data available, neutral default
    pct_high = float(pct_high)
    avg_conf = 0.5 if pd.isna(avg_conf) else float(avg_conf)

    return pct_high * 0.7 + avg_conf * 0.3


# ============================================================
# CORE SCORING FUNCTIONS
# ============================================================

def compute_severity_score(row) -> float:
    """
    Weighted combination:
        35% disaster-type base weight
        30% sensor/environmental intensity
        20% NLP urgency signal
        15% traffic disruption
    Scaled to 0-100.
    """
    base = DISASTER_TYPE_BASE_WEIGHT.get(row["disaster_type"], 0.5)
    sensor = _sensor_intensity_score(row)
    nlp = _nlp_urgency_score(row)
    traffic = _traffic_disruption_score(row)

    raw_score = (base * 0.35) + (sensor * 0.30) + (nlp * 0.20) + (traffic * 0.15)
    return round(raw_score * 100, 2)


def compute_population_impact(row, severity_score: float) -> int:
    """
    Estimated affected population = city population * density multiplier
    * severity fraction * a disaster-type reach factor (some disasters
    affect a smaller radius than others even at high severity).
    """
    reach_factor = {
        "earthquake": 0.015, "flood": 0.02, "building_collapse": 0.0008,
        "chemical_leak": 0.005, "wildfire": 0.01, "landslide": 0.006,
        "road_accident": 0.0002,
    }.get(row["disaster_type"], 0.005)

    severity_fraction = severity_score / 100
    impact = (
        row["city_population"]
        * row["density_multiplier"]
        * severity_fraction
        * reach_factor
    )
    return int(round(impact))


def compute_infra_damage(row, severity_score: float) -> str:
    """
    Infrastructure damage tier, combining severity score with the city's
    infra vulnerability multiplier (weaker infra -> tips into a higher tier
    at the same severity level).
    """
    adjusted = severity_score * (0.6 + 0.4 * row["infra_vulnerability_multiplier"])
    if adjusted < 30:
        return "low"
    elif adjusted < 55:
        return "medium"
    elif adjusted < 80:
        return "high"
    else:
        return "critical"


def compute_resource_requirement(row, severity_score: float) -> dict:
    """
    Scale the disaster-type resource baseline by severity (0.4x at low
    severity up to ~2x at critical severity) and round to whole units.
    """
    baseline = RESOURCE_BASELINE.get(
        row["disaster_type"],
        {"ambulances": 3, "fire_units": 2, "rescue_teams": 2, "helicopters": 0, "medical_teams": 2},
    )
    scale = 0.4 + (severity_score / 100) * 1.6

    return {unit: max(0, int(round(count * scale))) for unit, count in baseline.items()}


def compute_confidence_score(row) -> float:
    """
    Confidence in the severity assessment itself, based on:
        - how many of the 4 data sources reported for this event
        - NLP-predicted disaster type agreement with ground truth (proxy
          for how trustworthy the qualitative signals are)
    """
    completeness = row.get("data_completeness", 0.0)
    type_match = row.get("pct_type_match")
    type_match = 0.5 if pd.isna(type_match) else float(type_match)

    confidence = completeness * 0.7 + type_match * 0.3
    return round(float(np.clip(confidence, 0.0, 1.0)), 3)


# ============================================================
# MASTER SCORING FUNCTION
# ============================================================

def score_all_events(features_df: pd.DataFrame = None) -> pd.DataFrame:
    """Apply the full rule engine to every event and return a results DataFrame."""
    if features_df is None:
        features_df = build_features()

    results = []
    for _, row in features_df.iterrows():
        severity_score = compute_severity_score(row)
        population_impact = compute_population_impact(row, severity_score)
        infra_damage = compute_infra_damage(row, severity_score)
        resource_req = compute_resource_requirement(row, severity_score)
        confidence = compute_confidence_score(row)

        results.append({
            "event_id": row["event_id"],
            "disaster_type": row["disaster_type"],
            "location_name": row["location_name"],
            "ground_truth_severity": row["severity"],
            "severity_score": severity_score,
            "population_impact": population_impact,
            "infrastructure_damage": infra_damage,
            "resource_requirement": resource_req,
            "confidence_score": confidence,
        })

    return pd.DataFrame(results)


if __name__ == "__main__":
    results_df = score_all_events()
    pd.set_option("display.width", 160)
    print(f"Scored {len(results_df)} events\n")
    print(results_df[[
        "event_id", "disaster_type", "location_name",
        "ground_truth_severity", "severity_score",
        "population_impact", "infrastructure_damage", "confidence_score"
    ]].sort_values("severity_score", ascending=False).to_string(index=False))