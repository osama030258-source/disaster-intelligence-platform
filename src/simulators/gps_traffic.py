"""
Simulates GPS/traffic congestion readings near disaster-affected areas.
Congestion increases near active events (evacuation/rescue traffic).
"""
import random
import uuid
from datetime import timedelta

import pandas as pd

from config import LOCATIONS

random.seed(47)
READING_INTERVAL_MINUTES = 20


def generate_gps_traffic(events_df: pd.DataFrame) -> pd.DataFrame:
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
            ]

            congestion_pct = random.randint(10, 40)  # baseline
            avg_speed_kmh = round(random.uniform(25, 50), 1)
            event_id = None

            if not active.empty:
                event = active.iloc[0]
                severity_mult = {"low": 1.3, "moderate": 1.8, "high": 2.5, "critical": 3.5}[event["severity"]]
                event_id = event["event_id"]
                congestion_pct = min(int(congestion_pct * severity_mult), 100)
                avg_speed_kmh = round(avg_speed_kmh / severity_mult, 1)

            readings.append({
                "reading_id": str(uuid.uuid4())[:8],
                "location_name": loc["name"],
                "lat": loc["lat"],
                "lon": loc["lon"],
                "timestamp": t,
                "congestion_pct": congestion_pct,
                "avg_speed_kmh": avg_speed_kmh,
                "active_gps_devices": random.randint(50, 2000),
                "event_id": event_id,
            })
            t += timedelta(minutes=READING_INTERVAL_MINUTES)

    df = pd.DataFrame(readings).sort_values("timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    from event_generator import generate_events
    events = generate_events()
    traffic = generate_gps_traffic(events)
    print(f"Generated {len(traffic)} GPS/traffic readings")
    traffic.to_csv("../../data/raw_gps_traffic.csv", index=False)