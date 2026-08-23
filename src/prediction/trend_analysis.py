"""
Trend Verification — Phase 5, Step 1

Before building any forecasting model, we need to confirm the underlying
simulated time-series data (water_level_m per flood event, congestion_pct
per event location) actually has a meaningful trend over time rather than
being pure random noise around a fixed mean. Fitting a regression model to
noise would produce a forecast that looks legitimate but carries no real
signal.

Method: for each event, pull its associated readings ordered by timestamp,
fit a simple linear regression (time -> value), and report the slope and
R^2. A meaningfully non-flat, well-fit trend shows R^2 noticeably above 0
and a non-trivial slope; a trend indistinguishable from noise shows R^2
close to 0 regardless of slope sign.
"""

import sys
import os

import numpy as np
import pandas as pd
from sqlalchemy import text

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.ingestion.database import engine


def _fit_linear_trend(df: pd.DataFrame, value_col: str):
    """
    Fit value ~ time (in minutes since first reading) via least squares.
    Returns (slope_per_hour, r_squared, n_points).
    """
    if len(df) < 3:
        return None, None, len(df)

    t0 = df["timestamp"].min()
    x = (df["timestamp"] - t0).dt.total_seconds().to_numpy() / 3600.0  # hours
    y = df[value_col].to_numpy()

    if np.allclose(x, x[0]):  # all readings at the same timestamp, can't fit
        return None, None, len(df)

    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return round(float(slope), 4), round(float(r_squared), 3), len(df)


def analyze_flood_sensor_trends() -> pd.DataFrame:
    """Per flood/landslide event, fit a trend to water_level_m readings over time."""
    query = """
        SELECT s.event_id, s.timestamp, s.water_level_m
        FROM iot_sensors s
        JOIN events e ON s.event_id = e.event_id
        WHERE s.event_id IS NOT NULL AND e.disaster_type IN ('flood', 'landslide')
        ORDER BY s.event_id, s.timestamp
    """
    df = pd.read_sql(text(query), engine, parse_dates=["timestamp"])

    results = []
    for event_id, group in df.groupby("event_id"):
        slope, r2, n = _fit_linear_trend(group, "water_level_m")
        results.append({"event_id": event_id, "n_readings": n, "slope_m_per_hr": slope, "r_squared": r2})

    return pd.DataFrame(results)


def analyze_traffic_trends() -> pd.DataFrame:
    """Per event, fit a trend to gps_traffic congestion_pct readings over time."""
    query = """
        SELECT t.event_id, t.timestamp, t.congestion_pct
        FROM gps_traffic t
        WHERE t.event_id IS NOT NULL
        ORDER BY t.event_id, t.timestamp
    """
    df = pd.read_sql(text(query), engine, parse_dates=["timestamp"])

    results = []
    for event_id, group in df.groupby("event_id"):
        slope, r2, n = _fit_linear_trend(group, "congestion_pct")
        results.append({"event_id": event_id, "n_readings": n, "slope_pct_per_hr": slope, "r_squared": r2})

    return pd.DataFrame(results)


if __name__ == "__main__":
    pd.set_option("display.width", 140)

    print("=" * 70)
    print("FLOOD/LANDSLIDE SENSOR TREND CHECK (water_level_m over time)")
    print("=" * 70)
    flood_trends = analyze_flood_sensor_trends()
    print(flood_trends.to_string(index=False))
    valid = flood_trends.dropna(subset=["r_squared"])
    print(f"\nEvents with >=3 readings: {len(valid)}/{len(flood_trends)}")
    print(f"Mean R^2: {valid['r_squared'].mean():.3f} | Events with R^2 > 0.3: {(valid['r_squared'] > 0.3).sum()}")

    print("\n" + "=" * 70)
    print("TRAFFIC CONGESTION TREND CHECK (congestion_pct over time)")
    print("=" * 70)
    traffic_trends = analyze_traffic_trends()
    print(traffic_trends.to_string(index=False))
    valid_t = traffic_trends.dropna(subset=["r_squared"])
    print(f"\nEvents with >=3 readings: {len(valid_t)}/{len(traffic_trends)}")
    print(f"Mean R^2: {valid_t['r_squared'].mean():.3f} | Events with R^2 > 0.3: {(valid_t['r_squared'] > 0.3).sum()}")