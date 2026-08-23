"""
Simulates emergency call center (1122-style) records.
Most calls occur during active disaster events (correlated signal);
a smaller number are background noise (unrelated minor incidents).
"""
import random
import uuid
from datetime import timedelta

import pandas as pd
from faker import Faker

fake = Faker()
random.seed(43)

CALL_PHRASES = {
    "flood": ["water entering house", "road submerged", "people stranded on roof", "car stuck in flood water"],
    "earthquake": ["building shaking", "walls cracked", "ceiling collapsed", "aftershock felt"],
    "wildfire": ["smoke visible", "fire spreading near houses", "trees burning", "evacuation needed"],
    "building_collapse": ["building collapsed", "people trapped under rubble", "structure gave way"],
    "landslide": ["debris blocking road", "hillside collapsed", "houses buried"],
    "road_accident": ["multi-vehicle collision", "bus overturned", "injuries on highway"],
    "chemical_leak": ["strong chemical smell", "gas leak reported", "breathing difficulty in area"],
}

CALLER_STATES = ["panicked", "calm", "unclear/distressed", "third-party report"]


def _generate_calls_for_event(event: pd.Series) -> list:
    """Generate multiple correlated calls for a single disaster event."""
    n_calls = {"low": (1, 3), "moderate": (3, 8), "high": (8, 20), "critical": (20, 50)}[event["severity"]]
    n = random.randint(*n_calls)

    calls = []
    for _ in range(n):
        call_time = event["start_time"] + timedelta(
            minutes=random.randint(0, int((event["end_time"] - event["start_time"]).total_seconds() // 60) or 1)
        )
        phrase = random.choice(CALL_PHRASES.get(event["disaster_type"], ["emergency situation reported"]))
        calls.append({
            "call_id": str(uuid.uuid4())[:8],
            "event_id": event["event_id"],
            "timestamp": call_time,
            "caller_lat": event["lat"] + random.uniform(-0.02, 0.02),
            "caller_lon": event["lon"] + random.uniform(-0.02, 0.02),
            "location_name": event["location_name"],
            "transcript_summary": phrase,
            "caller_state": random.choice(CALLER_STATES),
            "duration_seconds": random.randint(20, 240),
            "is_noise": False,
        })
    return calls


def _generate_noise_calls(events_df: pd.DataFrame, n_noise: int = 150) -> list:
    """Background calls unrelated to any major disaster event (false alarms, minor issues)."""
    from config import LOCATIONS

    start = events_df["start_time"].min()
    end = events_df["end_time"].max()
    span_seconds = int((end - start).total_seconds())

    noise_phrases = ["minor traffic jam", "noise complaint", "small kitchen fire, contained",
                      "medical emergency, non-critical", "animal on road"]

    calls = []
    for _ in range(n_noise):
        loc = random.choice(LOCATIONS)
        call_time = start + timedelta(seconds=random.randint(0, max(span_seconds, 1)))
        calls.append({
            "call_id": str(uuid.uuid4())[:8],
            "event_id": None,
            "timestamp": call_time,
            "caller_lat": loc["lat"] + random.uniform(-0.05, 0.05),
            "caller_lon": loc["lon"] + random.uniform(-0.05, 0.05),
            "location_name": loc["name"],
            "transcript_summary": random.choice(noise_phrases),
            "caller_state": random.choice(CALLER_STATES),
            "duration_seconds": random.randint(15, 120),
            "is_noise": True,
        })
    return calls


def generate_emergency_calls(events_df: pd.DataFrame) -> pd.DataFrame:
    all_calls = []
    for _, event in events_df.iterrows():
        all_calls.extend(_generate_calls_for_event(event))
    all_calls.extend(_generate_noise_calls(events_df))

    df = pd.DataFrame(all_calls).sort_values("timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    from event_generator import generate_events
    events = generate_events()
    calls = generate_emergency_calls(events)
    print(f"Generated {len(calls)} emergency call records")
    calls.to_csv("../../data/raw_emergency_calls.csv", index=False)