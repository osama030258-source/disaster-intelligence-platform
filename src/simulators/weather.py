"""
Simulates weather station readings per location. Rainfall spikes align
with flood events; low humidity + high temp aligns with wildfire events.
"""
import random
import uuid
from datetime import timedelta

import pandas as pd

from config import LOCATIONS

random.seed(45)
READING_INTERVAL_HOURS = 3


def generate_weather_readings(events_df: pd.DataFrame) -> pd.DataFrame:
    start = events_df["start_time"].min()
    end = events_df["end_time"].max()

    readings = []
    for loc in LOCATIONS:
        t = start
        while t <= end:
            active = events_df[
                (events_df["location_name"] == loc["name"])
                & (events_df["start_time"] <= t)
                & (events_df["end_time"] >= t)
                & (events_df["disaster_type"].isin(["flood", "wildfire"]))
            ]

            rainfall_mm = round(random.uniform(0, 5), 1)
            temperature_c = round(random.uniform(20, 38), 1)
            humidity_pct = random.randint(30, 70)
            wind_speed_kmh = round(random.uniform(5, 20), 1)
            event_id = None

            if not active.empty:
                event = active.iloc[0]
                severity_mult = {"low": 2, "moderate": 5, "high": 10, "critical": 20}[event["severity"]]
                event_id = event["event_id"]
                if event["disaster_type"] == "flood":
                    rainfall_mm = round(random.uniform(10, 30) * (severity_mult / 5), 1)
                    humidity_pct = random.randint(80, 100)
                elif event["disaster_type"] == "wildfire":
                    temperature_c = round(random.uniform(38, 46), 1)
                    humidity_pct = random.randint(5, 20)
                    wind_speed_kmh = round(random.uniform(20, 45), 1)

            readings.append({
                "reading_id": str(uuid.uuid4())[:8],
                "location_name": loc["name"],
                "lat": loc["lat"],
                "lon": loc["lon"],
                "timestamp": t,
                "rainfall_mm": rainfall_mm,
                "temperature_c": temperature_c,
                "humidity_pct": humidity_pct,
                "wind_speed_kmh": wind_speed_kmh,
                "event_id": event_id,
            })
            t += timedelta(hours=READING_INTERVAL_HOURS)

    df = pd.DataFrame(readings).sort_values("timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    from event_generator import generate_events
    events = generate_events()
    weather = generate_weather_readings(events)
    print(f"Generated {len(weather)} weather readings")
    weather.to_csv("../../data/raw_weather.csv", index=False)