"""
Generates the ground-truth disaster event timeline. Every other simulator
(calls, sensors, weather, social media, GPS) reads this event list and
generates data correlated with active events plus background noise.

This is what makes the synthetic dataset useful for training detection
models later, instead of just random uncorrelated numbers.
"""
import random
import uuid
from datetime import datetime, timedelta

import pandas as pd

from config import (
    LOCATIONS,
    DISASTER_TYPES,
    DISASTER_TYPE_WEIGHTS,
    SEVERITY_LEVELS,
    SIMULATION_DAYS,
    EVENTS_PER_DAY_RANGE,
    RANDOM_SEED,
)

random.seed(RANDOM_SEED)


def _weighted_disaster_type():
    types = list(DISASTER_TYPE_WEIGHTS.keys())
    weights = list(DISASTER_TYPE_WEIGHTS.values())
    return random.choices(types, weights=weights, k=1)[0]


def _duration_hours(disaster_type: str) -> int:
    """Different disasters have different realistic durations."""
    ranges = {
        "flood": (24, 168),          # 1-7 days
        "earthquake": (1, 6),         # main shock + immediate aftermath window
        "wildfire": (12, 96),
        "building_collapse": (2, 24),
        "landslide": (2, 48),
        "road_accident": (1, 4),
        "chemical_leak": (4, 48),
    }
    lo, hi = ranges.get(disaster_type, (2, 24))
    return random.randint(lo, hi)


def _severity_for_location(location: dict, disaster_type: str) -> str:
    """Bias severity based on location's flood_risk for flood events."""
    if disaster_type == "flood":
        risk = location["flood_risk"]
        if risk == "high":
            return random.choices(SEVERITY_LEVELS, weights=[0.1, 0.2, 0.4, 0.3])[0]
        elif risk == "medium":
            return random.choices(SEVERITY_LEVELS, weights=[0.25, 0.35, 0.3, 0.1])[0]
        else:
            return random.choices(SEVERITY_LEVELS, weights=[0.5, 0.3, 0.15, 0.05])[0]
    return random.choices(SEVERITY_LEVELS, weights=[0.3, 0.35, 0.25, 0.1])[0]


def generate_events(start_date: datetime = None) -> pd.DataFrame:
    """
    Returns a DataFrame of ground-truth disaster events with columns:
    event_id, disaster_type, location_name, province, lat, lon,
    severity, start_time, end_time, population_impact_estimate
    """
    if start_date is None:
        start_date = datetime.now() - timedelta(days=SIMULATION_DAYS)

    events = []
    for day in range(SIMULATION_DAYS):
        day_start = start_date + timedelta(days=day)
        n_events = random.randint(*EVENTS_PER_DAY_RANGE)

        for _ in range(n_events):
            location = random.choice(LOCATIONS)
            disaster_type = _weighted_disaster_type()
            severity = _severity_for_location(location, disaster_type)
            duration_h = _duration_hours(disaster_type)

            event_start = day_start + timedelta(
                hours=random.randint(0, 23), minutes=random.randint(0, 59)
            )
            event_end = event_start + timedelta(hours=duration_h)

            severity_multiplier = {"low": 1, "moderate": 3, "high": 8, "critical": 20}[severity]
            population_impact = random.randint(50, 500) * severity_multiplier

            events.append({
                "event_id": str(uuid.uuid4())[:8],
                "disaster_type": disaster_type,
                "location_name": location["name"],
                "province": location["province"],
                "lat": location["lat"] + random.uniform(-0.05, 0.05),
                "lon": location["lon"] + random.uniform(-0.05, 0.05),
                "severity": severity,
                "start_time": event_start,
                "end_time": event_end,
                "population_impact_estimate": population_impact,
            })

    df = pd.DataFrame(events).sort_values("start_time").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_events()
    print(f"Generated {len(df)} ground-truth disaster events")
    print(df.head(10))
    df.to_csv("../../data/raw_events.csv", index=False)