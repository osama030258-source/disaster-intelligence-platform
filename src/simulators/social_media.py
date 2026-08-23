"""
Simulates social media posts (Twitter/Facebook-style) during disaster events.
Post volume and urgency scale with event severity; noise posts are unrelated.
"""
import random
import uuid
from datetime import timedelta

import pandas as pd
from faker import Faker

fake = Faker()
random.seed(46)

POST_TEMPLATES = {
    "flood": ["Water level rising fast in {loc}, please help #flood #{loc}",
              "Roads completely submerged near {loc}, avoid the area",
              "Families stuck on rooftops in {loc}, need rescue boats"],
    "earthquake": ["Felt strong tremors in {loc} just now #earthquake",
                   "Buildings cracked in {loc}, people evacuating",
                   "Aftershocks continuing in {loc}, scary situation"],
    "wildfire": ["Fire spreading fast near {loc}, smoke everywhere #wildfire",
                "Evacuation underway in parts of {loc}",
                "Visibility very low due to smoke in {loc}"],
    "building_collapse": ["Building collapsed in {loc}, rescue teams needed urgently",
                          "Heard a loud crash, structure down near {loc}"],
    "landslide": ["Landslide blocked the main road to {loc}",
                 "Hillside collapsed near {loc}, houses at risk"],
    "road_accident": ["Major accident on highway near {loc}, traffic jam",
                      "Multiple vehicles involved in crash near {loc}"],
    "chemical_leak": ["Strange smell reported near {loc}, possible gas leak",
                      "Residents advised to stay indoors in {loc} due to leak"],
}

NOISE_POSTS = [
    "Beautiful sunset today in {loc}", "Traffic is a bit slow near {loc} this morning",
    "New restaurant opened in {loc}, great food!", "Weather feels nice in {loc} today",
]


def _sentiment_for_severity(severity: str) -> str:
    return {"low": "concerned", "moderate": "worried", "high": "panicked", "critical": "urgent/distress"}[severity]


def _generate_posts_for_event(event: pd.Series) -> list:
    n_posts = {"low": (2, 5), "moderate": (5, 15), "high": (15, 40), "critical": (40, 100)}[event["severity"]]
    n = random.randint(*n_posts)

    templates = POST_TEMPLATES.get(event["disaster_type"], ["Emergency situation reported near {loc}"])
    posts = []
    duration_minutes = max(int((event["end_time"] - event["start_time"]).total_seconds() // 60), 1)

    for _ in range(n):
        post_time = event["start_time"] + timedelta(minutes=random.randint(0, duration_minutes))
        text = random.choice(templates).format(loc=event["location_name"])
        posts.append({
            "post_id": str(uuid.uuid4())[:8],
            "event_id": event["event_id"],
            "timestamp": post_time,
            "location_name": event["location_name"],
            "lat": event["lat"] + random.uniform(-0.03, 0.03),
            "lon": event["lon"] + random.uniform(-0.03, 0.03),
            "text": text,
            "sentiment": _sentiment_for_severity(event["severity"]),
            "likes": random.randint(0, 500),
            "shares": random.randint(0, 200),
            "is_noise": False,
        })
    return posts


def _generate_noise_posts(events_df: pd.DataFrame, n_noise: int = 200) -> list:
    from config import LOCATIONS

    start = events_df["start_time"].min()
    end = events_df["end_time"].max()
    span_seconds = int((end - start).total_seconds())

    posts = []
    for _ in range(n_noise):
        loc = random.choice(LOCATIONS)
        post_time = start + timedelta(seconds=random.randint(0, max(span_seconds, 1)))
        posts.append({
            "post_id": str(uuid.uuid4())[:8],
            "event_id": None,
            "timestamp": post_time,
            "location_name": loc["name"],
            "lat": loc["lat"] + random.uniform(-0.05, 0.05),
            "lon": loc["lon"] + random.uniform(-0.05, 0.05),
            "text": random.choice(NOISE_POSTS).format(loc=loc["name"]),
            "sentiment": "neutral",
            "likes": random.randint(0, 50),
            "shares": random.randint(0, 10),
            "is_noise": True,
        })
    return posts


def generate_social_media_posts(events_df: pd.DataFrame) -> pd.DataFrame:
    all_posts = []
    for _, event in events_df.iterrows():
        all_posts.extend(_generate_posts_for_event(event))
    all_posts.extend(_generate_noise_posts(events_df))

    df = pd.DataFrame(all_posts).sort_values("timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    from event_generator import generate_events
    events = generate_events()
    posts = generate_social_media_posts(events)
    print(f"Generated {len(posts)} social media posts")
    posts.to_csv("../../data/raw_social_media.csv", index=False)