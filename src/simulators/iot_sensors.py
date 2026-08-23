"""
Simulates IoT flood sensor readings and weather station data.
Sensors near an active flood/earthquake event show anomalous readings;
sensors elsewhere show normal baseline readings with small random noise.
"""
import random
import uuid
from datetime import timedelta

import pandas as pd

from config import LOCATIONS

random.seed(44)

# One sensor cluster per location
SENSORS_PER_LOCATION = 3
READING_INTERVAL_MINUTES = 30


def _baseline_water_level():
    return round(random.uniform(0.2, 1.0), 2)  # meters, normal river/drain level


def _baseline_seismic():
    return round(random.uniform(0.1, 0.5), 2)  # background seismic activity (magnitude-like)


def generate_iot_sensor_readings(events_df: pd.DataFrame) -> pd.DataFrame:
    start = events_df["start_time"].min()
    end = events_df["end_time"].max()

    readings = []
    for loc in LOCATIONS:
        for sensor_idx in range(SENSORS_PER_LOCATION):
            sensor_id = f"{loc['name'][:3].upper()}-{sensor_idx+1:02d}"
            t = start
            while t <= end:
                # check if an active flood or earthquake event covers this location/time
                active = events_df[
                    (events_df["location_name"] == loc["name"])
                    & (events_df["start_time"] <= t)
                    & (events_df["end_time"] >= t)
                    & (events_df["disaster_type"].isin(["flood", "earthquake"]))
                ]

                water_level = _baseline_water_level()
                seismic_activity = _baseline_seismic()
                event_id = None

                if not active.empty:
                    event = active.iloc[0]
                    severity_mult = {"low": 1.5, "moderate": 3, "high": 6, "critical": 12}[event["severity"]]
                    event_id = event["event_id"]
                    if event["disaster_type"] == "flood":
                        water_level = round(_baseline_water_level() * severity_mult, 2)
                    elif event["disaster_type"] == "earthquake":
                        seismic_activity = round(_baseline_seismic() * severity_mult, 2)

                readings.append({
                    "reading_id": str(uuid.uuid4())[:8],
                    "sensor_id": sensor_id,
                    "location_name": loc["name"],
                    "lat": loc["lat"],
                    "lon": loc["lon"],
                    "timestamp": t,
                    "water_level_m": water_level,
                    "seismic_activity": seismic_activity,
                    "battery_pct": random.randint(40, 100),
                    "event_id": event_id,
                })
                t += timedelta(minutes=READING_INTERVAL_MINUTES)

    df = pd.DataFrame(readings).sort_values("timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    from event_generator import generate_events
    events = generate_events()
    sensors = generate_iot_sensor_readings(events)
    print(f"Generated {len(sensors)} IoT sensor readings")
    sensors.to_csv("../../data/raw_iot_sensors.csv", index=False)