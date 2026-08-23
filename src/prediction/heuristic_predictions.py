"""
Heuristic Prediction Engine — Phase 5, Step 2a

IMPORTANT CONTEXT (see trend_analysis.py results):
Linear-regression trend fitting on iot_sensors.water_level_m and
gps_traffic.congestion_pct returned mean R^2 of 0.016 and 0.080
respectively across all events — statistically indistinguishable from
random noise around a fixed mean. A genuine time-series forecasting model
(Prophet/ARIMA/regression) trained on this data would produce numbers that
LOOK like forecasts but carry no real predictive signal — the model would
just be fitting noise and presenting it with false confidence.

Given that finding, every "prediction" in this module is an explainable,
formula-based RISK/OUTLOOK score computed from the current snapshot of
multi-source data (current readings + severity + city context) — not a
statistical extrapolation of a trend that doesn't exist in the data. This
mirrors the design philosophy of src/severity/rule_engine.py: transparent,
auditable scoring rather than a model dressed up as more rigorous than the
underlying data supports.

This file (Part 1) covers the three targets computable from tables whose
schema was built in this project phase: flood expansion risk, fire spread
risk, and traffic congestion outlook. Hospital overload, shelter occupancy,
and rescue completion time (Part 2) require Phase 4's resource/hospital
tables and are implemented separately once their schema is confirmed.
"""

import sys
import os
import json

import numpy as np
import pandas as pd
from sqlalchemy import text

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.ingestion.database import engine
from src.severity.city_population import CITY_PROFILES

FLOOD_RISK_TIER_WEIGHT = {"high": 1.0, "medium": 0.6, "low": 0.3}

RISK_LABELS = ["low", "moderate", "high", "critical"]

# --- Part 2 assumptions (documented here since these are heuristic, not
# derived from any dataset — used in shelter/hospital/rescue-time formulas) ---

# Fraction of an event's estimated population_impact assumed displaced
# and needing shelter, by disaster type.
DISPLACEMENT_FRACTION = {
    "flood": 0.15, "earthquake": 0.10, "building_collapse": 0.05,
    "landslide": 0.08, "wildfire": 0.06, "chemical_leak": 0.03, "road_accident": 0.001,
}

# Assumed available shelter capacity as a fraction of a city's total population.
SHELTER_CAPACITY_FRACTION_OF_POPULATION = 0.005  # 0.5%

# Fraction of an event's population_impact assumed to require hospital care, by type.
INJURY_RATE_BY_TYPE = {
    "flood": 0.02, "earthquake": 0.05, "building_collapse": 0.15,
    "chemical_leak": 0.08, "wildfire": 0.02, "landslide": 0.05, "road_accident": 0.30,
}

# Baseline rescue-operation duration (hours) at moderate severity, by disaster type.
BASE_RESCUE_HOURS = {
    "earthquake": 24, "flood": 18, "building_collapse": 12,
    "chemical_leak": 8, "wildfire": 20, "landslide": 10, "road_accident": 1,
}


def _clip01(x):
    return float(np.clip(x, 0.0, 1.0))


def _safe(value, default=0.0):
    """Return `default` if value is None or NaN, else the value itself.
    (Fixes a bug where `nan or default` returns nan, not default, since
    NaN is truthy in Python.)"""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    return value


def _label_from_score(score_0_100) -> str:
    if score_0_100 is None or (isinstance(score_0_100, float) and np.isnan(score_0_100)):
        return "insufficient_data"
    if score_0_100 < 30:
        return "low"
    elif score_0_100 < 55:
        return "moderate"
    elif score_0_100 < 80:
        return "high"
    else:
        return "critical"


# ============================================================
# DATA LOADERS
# ============================================================

def _load_event_context() -> pd.DataFrame:
    """Events joined with their rule-engine severity scores."""
    query = """
        SELECT e.event_id, e.disaster_type, e.location_name,
               s.severity_score, s.confidence_score
        FROM events e
        LEFT JOIN severity_scores s ON e.event_id = s.event_id
    """
    return pd.read_sql(text(query), engine)


def _load_latest_sensor_snapshot() -> pd.DataFrame:
    """Most recent water_level_m + seismic_activity reading per event."""
    query = """
        SELECT s.event_id, s.water_level_m, s.seismic_activity, s.timestamp
        FROM iot_sensors s
        WHERE s.event_id IS NOT NULL
        ORDER BY s.event_id, s.timestamp DESC
    """
    df = pd.read_sql(text(query), engine, parse_dates=["timestamp"])
    return df.groupby("event_id").first().reset_index()


def _load_weather_snapshot() -> pd.DataFrame:
    """Most recent weather reading (rainfall, wind, humidity) per event, plus rolling max rainfall."""
    query = """
        SELECT w.event_id, w.rainfall_mm, w.wind_speed_kmh, w.humidity_pct, w.timestamp
        FROM weather w
        WHERE w.event_id IS NOT NULL
        ORDER BY w.event_id, w.timestamp
    """
    df = pd.read_sql(text(query), engine, parse_dates=["timestamp"])
    if df.empty:
        return df
    latest = df.groupby("event_id").last().reset_index()
    max_rain = df.groupby("event_id")["rainfall_mm"].max().reset_index().rename(columns={"rainfall_mm": "max_rainfall_mm"})
    return latest.merge(max_rain, on="event_id")


def _load_traffic_snapshot() -> pd.DataFrame:
    """Most recent congestion_pct reading per event."""
    query = """
        SELECT t.event_id, t.congestion_pct, t.avg_speed_kmh, t.timestamp
        FROM gps_traffic t
        WHERE t.event_id IS NOT NULL
        ORDER BY t.event_id, t.timestamp DESC
    """
    df = pd.read_sql(text(query), engine, parse_dates=["timestamp"])
    return df.groupby("event_id").first().reset_index()


# ============================================================
# FORMULA 1: FLOOD EXPANSION RISK
# ============================================================

def compute_flood_expansion_risk() -> pd.DataFrame:
    """
    Risk that an active flood/landslide event's impact area/depth expands,
    based on current water level, recent peak rainfall, the city's
    flood-risk tier, and the event's overall severity score.
    Explicitly NOT a time-series extrapolation (see module docstring).
    """
    events = _load_event_context()
    flood_events = events[events["disaster_type"].isin(["flood", "landslide"])].copy()

    sensors = _load_latest_sensor_snapshot()
    weather = _load_weather_snapshot()

    df = flood_events.merge(sensors, on="event_id", how="left")
    df = df.merge(weather, on="event_id", how="left")

    results = []
    for _, row in df.iterrows():
        water_score = _clip01(_safe(row.get("water_level_m")) / 5.0)
        rainfall_score = _clip01(_safe(row.get("max_rainfall_mm")) / 300.0)
        flood_tier = CITY_PROFILES.get(row["location_name"], {}).get("flood_risk", "medium")
        tier_score = FLOOD_RISK_TIER_WEIGHT[flood_tier]
        severity_score = _safe(row.get("severity_score"), 50) / 100.0

        # Track whether we actually had real sensor/weather data for this event,
        # so a missing-data case is flagged rather than silently defaulted.
        has_sensor_data = pd.notna(row.get("water_level_m")) or pd.notna(row.get("max_rainfall_mm"))

        risk = (water_score * 0.35) + (rainfall_score * 0.35) + (tier_score * 0.15) + (severity_score * 0.15)
        risk_100 = round(risk * 100, 2) if has_sensor_data else None

        results.append({
            "event_id": row["event_id"],
            "disaster_type": row["disaster_type"],
            "location_name": row["location_name"],
            "prediction_type": "flood_expansion_risk",
            "risk_score": risk_100,
            "risk_label": _label_from_score(risk_100),
            "inputs": {
                "current_water_level_m": row.get("water_level_m"),
                "recent_peak_rainfall_mm": row.get("max_rainfall_mm"),
                "city_flood_risk_tier": flood_tier,
                "severity_score": row.get("severity_score"),
            },
        })

    return pd.DataFrame(results)


# ============================================================
# FORMULA 2: FIRE SPREAD RISK
# ============================================================

def compute_fire_spread_risk() -> pd.DataFrame:
    """
    Risk that an active wildfire spreads further, based on wind speed,
    dryness (inverse humidity), and overall severity score. No wind-
    direction/terrain/fuel-load data exists, so this is an intentionally
    simplified formula rather than a real fire-spread simulation model.
    """
    events = _load_event_context()
    fire_events = events[events["disaster_type"] == "wildfire"].copy()

    weather = _load_weather_snapshot()
    df = fire_events.merge(weather, on="event_id", how="left")

    results = []
    for _, row in df.iterrows():
        wind_score = _clip01(_safe(row.get("wind_speed_kmh")) / 150.0)
        humidity = row.get("humidity_pct")
        dryness_score = _clip01((100 - humidity) / 100.0) if pd.notna(humidity) else 0.5
        severity_score = _safe(row.get("severity_score"), 50) / 100.0

        has_weather_data = pd.notna(row.get("wind_speed_kmh")) or pd.notna(humidity)

        risk = (wind_score * 0.40) + (dryness_score * 0.35) + (severity_score * 0.25)
        risk_100 = round(risk * 100, 2) if has_weather_data else None

        results.append({
            "event_id": row["event_id"],
            "disaster_type": row["disaster_type"],
            "location_name": row["location_name"],
            "prediction_type": "fire_spread_risk",
            "risk_score": risk_100,
            "risk_label": _label_from_score(risk_100),
            "inputs": {
                "wind_speed_kmh": row.get("wind_speed_kmh"),
                "humidity_pct": humidity,
                "severity_score": row.get("severity_score"),
            },
        })

    return pd.DataFrame(results)


# ============================================================
# FORMULA 3: TRAFFIC CONGESTION OUTLOOK
# ============================================================

def compute_traffic_congestion_outlook() -> pd.DataFrame:
    """
    Congestion PRESSURE index for all events (not a directional forecast,
    since no genuine time-trend exists in the data) — combines current
    congestion level with event severity (higher-severity events draw more
    emergency vehicle traffic, worsening local congestion).
    """
    events = _load_event_context()
    traffic = _load_traffic_snapshot()

    df = events.merge(traffic, on="event_id", how="left")
    df = df.dropna(subset=["congestion_pct"])

    results = []
    for _, row in df.iterrows():
        congestion_score = _clip01(_safe(row.get("congestion_pct")) / 100.0)
        severity_score = _safe(row.get("severity_score"), 50) / 100.0

        pressure = (congestion_score * 0.65) + (severity_score * 0.35)
        pressure_100 = round(pressure * 100, 2)

        results.append({
            "event_id": row["event_id"],
            "disaster_type": row["disaster_type"],
            "location_name": row["location_name"],
            "prediction_type": "traffic_congestion_outlook",
            "risk_score": pressure_100,
            "risk_label": _label_from_score(pressure_100),
            "inputs": {
                "current_congestion_pct": row.get("congestion_pct"),
                "severity_score": row.get("severity_score"),
            },
        })

    return pd.DataFrame(results)


# ============================================================
# DATA LOADERS — PART 2 (Phase 4 tables)
# ============================================================

def _load_severity_snapshot() -> pd.DataFrame:
    """Event-level severity outputs needed for shelter/hospital/rescue formulas."""
    query = """
        SELECT event_id, disaster_type, location_name, severity_score,
               population_impact, resource_requirement_json
        FROM severity_scores
    """
    return pd.read_sql(text(query), engine)


def _load_top_hospital_recommendation() -> pd.DataFrame:
    """Rank-1 (best) hospital recommendation per event, joined with live hospital capacity."""
    query = """
        SELECT r.event_id, r.hospital_id, r.hospital_name, r.distance_km, r.eta_minutes,
               h.city, h.total_beds, h.occupied_beds, h.occupancy_pct, h.status
        FROM hospital_recommendations r
        JOIN hospitals h ON r.hospital_id = h.hospital_id
        WHERE r.rank = 1
    """
    return pd.read_sql(text(query), engine)


def _load_hospital_count_per_city() -> dict:
    """
    Number of hospitals in each city, used to spread an event's estimated
    incoming casualties across the citywide hospital network rather than
    assuming they all arrive at a single hospital (unrealistic and causes
    the overload formula to saturate at its ceiling for almost every event).
    """
    query = "SELECT city, COUNT(*) AS hospital_count FROM hospitals GROUP BY city"
    df = pd.read_sql(text(query), engine)
    return dict(zip(df["city"], df["hospital_count"]))


def _load_allocation_summary() -> pd.DataFrame:
    """Per-event count of assigned units and their average ETA, from resource_allocations."""
    query = """
        SELECT event_id, COUNT(*) AS assigned_unit_count, AVG(eta_minutes) AS avg_eta_minutes
        FROM resource_allocations
        GROUP BY event_id
    """
    return pd.read_sql(text(query), engine)


# ============================================================
# FORMULA 4: SHELTER OCCUPANCY ESTIMATE
# ============================================================

def compute_shelter_occupancy_estimate() -> pd.DataFrame:
    """
    Estimated shelter demand vs. an assumed city shelter capacity
    (SHELTER_CAPACITY_FRACTION_OF_POPULATION of city population).
    Fully heuristic — no real shelter-capacity dataset exists, so this is
    an explicitly documented planning assumption, not a measured figure.
    """
    severity = _load_severity_snapshot()

    results = []
    for _, row in severity.iterrows():
        disaster_type = row["disaster_type"]
        population_impact = _safe(row.get("population_impact"), 0)
        city_population = CITY_PROFILES.get(row["location_name"], {}).get("population", 500_000)

        displaced = population_impact * DISPLACEMENT_FRACTION.get(disaster_type, 0.05)
        shelter_capacity = city_population * SHELTER_CAPACITY_FRACTION_OF_POPULATION
        occupancy_pct = round(min(999.0, (displaced / shelter_capacity) * 100), 2) if shelter_capacity > 0 else None

        if occupancy_pct is None:
            label = "insufficient_data"
        elif occupancy_pct < 50:
            label = "low"
        elif occupancy_pct < 85:
            label = "moderate"
        elif occupancy_pct <= 100:
            label = "high"
        else:
            label = "critical"

        results.append({
            "event_id": row["event_id"],
            "disaster_type": disaster_type,
            "location_name": row["location_name"],
            "prediction_type": "shelter_occupancy_estimate",
            "risk_score": occupancy_pct,
            "risk_label": label,
            "inputs": {
                "estimated_displaced_population": round(displaced),
                "assumed_shelter_capacity": round(shelter_capacity),
                "displacement_fraction_used": DISPLACEMENT_FRACTION.get(disaster_type, 0.05),
            },
        })

    return pd.DataFrame(results)


# ============================================================
# FORMULA 5: HOSPITAL OVERLOAD RISK
# ============================================================

def compute_hospital_overload_risk() -> pd.DataFrame:
    """
    Projected occupancy of each event's top-recommended hospital after
    absorbing an estimated incoming casualty count (population_impact x
    injury rate by disaster type). Uses Phase 4's actual hospital
    recommendation + live capacity data, not a synthetic assumption.
    """
    severity = _load_severity_snapshot()
    hospitals = _load_top_hospital_recommendation()
    hospital_counts_by_city = _load_hospital_count_per_city()

    df = severity.merge(hospitals, on="event_id", how="left")

    results = []
    for _, row in df.iterrows():
        has_hospital = pd.notna(row.get("hospital_id"))
        if not has_hospital:
            results.append({
                "event_id": row["event_id"],
                "disaster_type": row["disaster_type"],
                "location_name": row["location_name"],
                "prediction_type": "hospital_overload_risk",
                "risk_score": None,
                "risk_label": "insufficient_data",
                "inputs": {"reason": "no hospital recommendation found for this event"},
            })
            continue

        disaster_type = row["disaster_type"]
        population_impact = _safe(row.get("population_impact"), 0)
        citywide_casualties = population_impact * INJURY_RATE_BY_TYPE.get(disaster_type, 0.05)

        # Spread citywide casualties across all hospitals in that city, since
        # real emergency response distributes patients rather than sending
        # everyone to one facility. The top-recommended hospital (nearest/
        # best-suited) is assumed to absorb a somewhat larger-than-average
        # share (1.4x) of that citywide load.
        city_hospital_count = hospital_counts_by_city.get(row.get("city"), 1)
        incoming_casualties = (citywide_casualties / city_hospital_count) * 1.4

        total_beds = _safe(row.get("total_beds"), 1)
        occupied_beds = _safe(row.get("occupied_beds"), 0)
        projected_occupied = min(occupied_beds + incoming_casualties, total_beds * 2)  # cap to avoid absurd numbers
        projected_occupancy_pct = round((projected_occupied / total_beds) * 100, 2) if total_beds > 0 else None

        if projected_occupancy_pct is None:
            label = "insufficient_data"
        elif projected_occupancy_pct < 70:
            label = "low"
        elif projected_occupancy_pct < 85:
            label = "moderate"
        elif projected_occupancy_pct <= 100:
            label = "high"
        else:
            label = "critical"

        results.append({
            "event_id": row["event_id"],
            "disaster_type": disaster_type,
            "location_name": row["location_name"],
            "prediction_type": "hospital_overload_risk",
            "risk_score": projected_occupancy_pct,
            "risk_label": label,
            "inputs": {
                "hospital_name": row.get("hospital_name"),
                "current_occupancy_pct": row.get("occupancy_pct"),
                "estimated_incoming_casualties": round(incoming_casualties, 1),
                "total_beds": row.get("total_beds"),
            },
        })

    return pd.DataFrame(results)


# ============================================================
# FORMULA 6: RESCUE COMPLETION TIME
# ============================================================

def compute_rescue_completion_time() -> pd.DataFrame:
    """
    Estimated hours to complete rescue operations, combining a disaster-type
    baseline duration, severity-driven scaling, average ETA of assigned
    units (Phase 4), and a penalty if fewer units were assigned than the
    severity engine's resource_requirement called for.
    """
    severity = _load_severity_snapshot()
    allocations = _load_allocation_summary()

    df = severity.merge(allocations, on="event_id", how="left")

    results = []
    for _, row in df.iterrows():
        disaster_type = row["disaster_type"]
        severity_score = _safe(row.get("severity_score"), 50)
        base_hours = BASE_RESCUE_HOURS.get(disaster_type, 10)

        try:
            required = json.loads(row.get("resource_requirement_json") or "{}")
            total_required = sum(required.values()) if required else 0
        except (json.JSONDecodeError, TypeError):
            total_required = 0

        assigned_count = _safe(row.get("assigned_unit_count"), 0)
        avg_eta_minutes = _safe(row.get("avg_eta_minutes"), 30)

        adequacy_ratio = (assigned_count / total_required) if total_required > 0 else 1.0
        adequacy_ratio = min(adequacy_ratio, 1.5)  # extra units beyond requirement have diminishing benefit

        severity_factor = severity_score / 100
        estimated_hours = base_hours * (0.6 + 0.4 * severity_factor) + (avg_eta_minutes / 60)

        if adequacy_ratio < 1.0:
            estimated_hours *= (2.0 - adequacy_ratio)  # under-resourced -> longer completion time

        estimated_hours = round(estimated_hours, 2)
        has_allocation_data = pd.notna(row.get("assigned_unit_count"))

        results.append({
            "event_id": row["event_id"],
            "disaster_type": disaster_type,
            "location_name": row["location_name"],
            "prediction_type": "rescue_completion_time_hours",
            "risk_score": estimated_hours if has_allocation_data else None,
            "risk_label": "insufficient_data" if not has_allocation_data else (
                "fast" if estimated_hours < 6 else "moderate" if estimated_hours < 18 else "slow"
            ),
            "inputs": {
                "base_hours_for_type": base_hours,
                "severity_score": row.get("severity_score"),
                "assigned_units": row.get("assigned_unit_count"),
                "required_units": total_required,
                "avg_eta_minutes": row.get("avg_eta_minutes"),
            },
        })

    return pd.DataFrame(results)


if __name__ == "__main__":
    pd.set_option("display.width", 140)

    print("=" * 70)
    print("FLOOD EXPANSION RISK")
    print("=" * 70)
    flood_df = compute_flood_expansion_risk()
    print(flood_df[["event_id", "location_name", "risk_score", "risk_label"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("FIRE SPREAD RISK")
    print("=" * 70)
    fire_df = compute_fire_spread_risk()
    print(fire_df[["event_id", "location_name", "risk_score", "risk_label"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("TRAFFIC CONGESTION OUTLOOK")
    print("=" * 70)
    traffic_df = compute_traffic_congestion_outlook()
    print(traffic_df[["event_id", "location_name", "risk_score", "risk_label"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("SHELTER OCCUPANCY ESTIMATE")
    print("=" * 70)
    shelter_df = compute_shelter_occupancy_estimate()
    print(shelter_df[["event_id", "location_name", "risk_score", "risk_label"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("HOSPITAL OVERLOAD RISK")
    print("=" * 70)
    hospital_df = compute_hospital_overload_risk()
    print(hospital_df[["event_id", "location_name", "risk_score", "risk_label"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("RESCUE COMPLETION TIME (hours)")
    print("=" * 70)
    rescue_df = compute_rescue_completion_time()
    print(rescue_df[["event_id", "location_name", "risk_score", "risk_label"]].to_string(index=False))

    print(f"\nTotal predictions: flood={len(flood_df)}, fire={len(fire_df)}, traffic={len(traffic_df)}, "
          f"shelter={len(shelter_df)}, hospital={len(hospital_df)}, rescue={len(rescue_df)}")