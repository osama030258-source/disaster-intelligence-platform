"""
Feature Builder — Phase 3 (Severity Assessment Engine)

Joins the four available multi-source signals per disaster event:
  - IoT sensor readings (water level, seismic activity)
  - Weather readings (rainfall, wind, humidity)
  - GPS/traffic readings (congestion, speed)
  - NLP predictions (urgency level, confidence, disaster-type agreement)

CV predictions are intentionally excluded (Option A — CV kept as a
standalone/decoupled verification module, not wired into severity scoring,
since there's no image-to-event mapping stored in the DB).

Output: one row per event in `events`, with raw aggregated features +
city profile multipliers (from city_population.py) + original event
metadata. This DataFrame is the direct input to rule_engine.py.
"""

import sys
import os

import pandas as pd
from sqlalchemy import text

# Allow running this file directly (python src/severity/feature_builder.py)
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.ingestion.database import engine
from src.severity.city_population import (
    get_city_profile,
    get_density_multiplier,
    get_infra_vulnerability_multiplier,
    get_hospital_capacity_score,
)


# ============================================================
# RAW EVENT LOADER
# ============================================================

def load_events() -> pd.DataFrame:
    """Load all ground-truth disaster events."""
    query = "SELECT * FROM events"
    return pd.read_sql(text(query), engine)


# ============================================================
# PER-SOURCE AGGREGATION (grouped by event_id)
# ============================================================

def aggregate_sensors() -> pd.DataFrame:
    """Aggregate IoT sensor readings per event_id."""
    query = """
        SELECT
            event_id,
            COUNT(*) AS sensor_reading_count,
            MAX(water_level_m) AS max_water_level_m,
            AVG(water_level_m) AS avg_water_level_m,
            MAX(seismic_activity) AS max_seismic_activity,
            AVG(seismic_activity) AS avg_seismic_activity
        FROM iot_sensors
        WHERE event_id IS NOT NULL
        GROUP BY event_id
    """
    return pd.read_sql(text(query), engine)


def aggregate_weather() -> pd.DataFrame:
    """Aggregate weather readings per event_id."""
    query = """
        SELECT
            event_id,
            COUNT(*) AS weather_reading_count,
            MAX(rainfall_mm) AS max_rainfall_mm,
            AVG(rainfall_mm) AS avg_rainfall_mm,
            MAX(wind_speed_kmh) AS max_wind_speed_kmh,
            AVG(wind_speed_kmh) AS avg_wind_speed_kmh,
            AVG(humidity_pct) AS avg_humidity_pct
        FROM weather
        WHERE event_id IS NOT NULL
        GROUP BY event_id
    """
    return pd.read_sql(text(query), engine)


def aggregate_gps_traffic() -> pd.DataFrame:
    """Aggregate GPS/traffic readings per event_id."""
    query = """
        SELECT
            event_id,
            COUNT(*) AS traffic_reading_count,
            AVG(congestion_pct) AS avg_congestion_pct,
            MAX(congestion_pct) AS max_congestion_pct,
            AVG(avg_speed_kmh) AS avg_speed_kmh,
            MIN(avg_speed_kmh) AS min_speed_kmh
        FROM gps_traffic
        WHERE event_id IS NOT NULL
        GROUP BY event_id
    """
    return pd.read_sql(text(query), engine)


def aggregate_nlp() -> pd.DataFrame:
    """
    Aggregate NLP predictions per event_id.
    urgency_level is mapped to a numeric score (low=1 ... critical=4) so it
    can be averaged; pct_high_urgency captures the share of high/critical calls.
    pct_type_match measures how often the NLP-predicted disaster_type agrees
    with the event's actual ground-truth disaster_type (data reliability signal).
    """
    query = """
        SELECT
            n.event_id,
            COUNT(*) AS nlp_prediction_count,
            AVG(n.confidence) AS avg_nlp_confidence,
            SUM(CASE WHEN n.urgency_level IN ('high', 'critical') THEN 1 ELSE 0 END) AS high_urgency_count,
            SUM(CASE WHEN n.predicted_disaster_type = e.disaster_type THEN 1 ELSE 0 END) AS type_match_count
        FROM nlp_predictions n
        JOIN events e ON n.event_id = e.event_id
        WHERE n.event_id IS NOT NULL
        GROUP BY n.event_id
    """
    df = pd.read_sql(text(query), engine)
    if not df.empty:
        df["pct_high_urgency"] = df["high_urgency_count"] / df["nlp_prediction_count"]
        df["pct_type_match"] = df["type_match_count"] / df["nlp_prediction_count"]
    return df


# ============================================================
# CITY PROFILE FEATURES
# ============================================================

def attach_city_features(events_df: pd.DataFrame) -> pd.DataFrame:
    """Attach population/density/infra/hospital multipliers per event's location_name."""
    events_df = events_df.copy()

    events_df["city_population"] = events_df["location_name"].apply(
        lambda c: get_city_profile(c)["population"]
    )
    events_df["density_multiplier"] = events_df["location_name"].apply(get_density_multiplier)
    events_df["infra_vulnerability_multiplier"] = events_df["location_name"].apply(
        get_infra_vulnerability_multiplier
    )
    events_df["hospital_capacity_score"] = events_df["location_name"].apply(
        get_hospital_capacity_score
    )
    events_df["flood_risk"] = events_df["location_name"].apply(
        lambda c: get_city_profile(c)["flood_risk"]
    )
    return events_df


# ============================================================
# MASTER BUILD FUNCTION
# ============================================================

def build_features() -> pd.DataFrame:
    """
    Build the full per-event feature table by joining all sources.
    Events with no matching rows in a given source get NaN for that
    source's columns (handled/filled downstream in rule_engine.py).
    """
    events_df = load_events()
    events_df = attach_city_features(events_df)

    sensors_df = aggregate_sensors()
    weather_df = aggregate_weather()
    traffic_df = aggregate_gps_traffic()
    nlp_df = aggregate_nlp()

    features = events_df.merge(sensors_df, on="event_id", how="left")
    features = features.merge(weather_df, on="event_id", how="left")
    features = features.merge(traffic_df, on="event_id", how="left")
    features = features.merge(nlp_df, on="event_id", how="left")

    # Data completeness signal: how many of the 4 sources actually reported for this event
    source_present_cols = [
        "sensor_reading_count",
        "weather_reading_count",
        "traffic_reading_count",
        "nlp_prediction_count",
    ]
    features["sources_available"] = features[source_present_cols].notna().sum(axis=1)
    features["data_completeness"] = features["sources_available"] / len(source_present_cols)

    return features


if __name__ == "__main__":
    df = build_features()
    print(f"Built feature table: {df.shape[0]} events x {df.shape[1]} columns\n")
    print(df[[
        "event_id", "disaster_type", "location_name", "severity",
        "sources_available", "data_completeness"
    ]].to_string(index=False))