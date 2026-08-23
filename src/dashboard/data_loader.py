"""
Dashboard Data Loader — Phase 6.

Reads directly from disaster_platform.db (all Phase 1-5 tables) into
pandas DataFrames for the Streamlit dashboard. Kept separate from app.py
so the data layer can be tested/reused independently of the UI.
"""
import os
import sqlite3
import json

import pandas as pd

_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "ingestion", "disaster_platform.db")


def _connect():
    return sqlite3.connect(_DB_PATH)


def load_events_with_severity() -> pd.DataFrame:
    """Events joined with their Phase 3 severity scores."""
    conn = _connect()
    df = pd.read_sql_query("""
        SELECT e.event_id, e.disaster_type, e.location_name, e.province,
               e.lat, e.lon, e.severity AS ground_truth_severity,
               e.start_time, e.end_time, e.population_impact_estimate,
               s.severity_score, s.population_impact, s.infrastructure_damage,
               s.resource_requirement_json, s.confidence_score
        FROM events e
        LEFT JOIN severity_scores s ON e.event_id = s.event_id
        ORDER BY s.severity_score DESC
    """, conn)
    conn.close()

    def _parse_req(x):
        try:
            return json.loads(x) if x else {}
        except (json.JSONDecodeError, TypeError):
            return {}

    df["resource_requirement"] = df["resource_requirement_json"].apply(_parse_req)
    return df


def load_resource_units() -> pd.DataFrame:
    conn = _connect()
    df = pd.read_sql_query("SELECT * FROM resource_units", conn)
    conn.close()
    return df


def load_hospitals() -> pd.DataFrame:
    conn = _connect()
    df = pd.read_sql_query("SELECT * FROM hospitals", conn)
    conn.close()
    return df


def load_allocations() -> pd.DataFrame:
    conn = _connect()
    df = pd.read_sql_query("SELECT * FROM resource_allocations", conn)
    conn.close()
    return df


def load_hospital_recommendations() -> pd.DataFrame:
    conn = _connect()
    df = pd.read_sql_query("SELECT * FROM hospital_recommendations", conn)
    conn.close()
    return df


def load_predictions() -> pd.DataFrame:
    conn = _connect()
    try:
        df = pd.read_sql_query("SELECT * FROM predictions", conn)
    except pd.errors.DatabaseError:
        df = pd.DataFrame()
    conn.close()
    return df


def load_nlp_predictions() -> pd.DataFrame:
    conn = _connect()
    df = pd.read_sql_query("SELECT * FROM nlp_predictions", conn)
    conn.close()
    return df


def get_summary_kpis() -> dict:
    """High-level numbers for the top KPI row."""
    events = load_events_with_severity()
    units = load_resource_units()
    hospitals = load_hospitals()

    return {
        "total_events": len(events),
        "critical_events": int((events["severity_score"] >= 0.75).sum()) if "severity_score" in events else 0,
        "avg_severity": round(events["severity_score"].mean(), 3) if "severity_score" in events and len(events) else 0,
        "available_units": int((units["status"] == "available").sum()) if len(units) else 0,
        "total_units": len(units),
        "hospitals_overwhelmed": int((hospitals["status"] == "overwhelmed").sum()) if len(hospitals) else 0,
        "hospitals_near_capacity": int((hospitals["status"] == "near_capacity").sum()) if len(hospitals) else 0,
        "total_hospitals": len(hospitals),
    }


if __name__ == "__main__":
    kpis = get_summary_kpis()
    print("KPI summary:", kpis)

    events = load_events_with_severity()
    print(f"\nEvents loaded: {len(events)}")
    print(events[["event_id", "disaster_type", "location_name", "severity_score"]].head())