"""
Master script — run this to generate the full synthetic multi-source
dataset for Phase 1. Produces one ground-truth events file plus five
correlated source files, all saved to ../../data/raw/
"""
import os

from event_generator import generate_events
from emergency_calls import generate_emergency_calls
from iot_sensors import generate_iot_sensor_readings
from weather import generate_weather_readings
from social_media import generate_social_media_posts
from gps_traffic import generate_gps_traffic

OUTPUT_DIR = os.path.join("..", "..", "data", "raw")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Generating ground-truth disaster events...")
    events = generate_events()
    events.to_csv(os.path.join(OUTPUT_DIR, "events.csv"), index=False)
    print(f"  -> {len(events)} events saved")

    print("Generating emergency call records...")
    calls = generate_emergency_calls(events)
    calls.to_csv(os.path.join(OUTPUT_DIR, "emergency_calls.csv"), index=False)
    print(f"  -> {len(calls)} calls saved")

    print("Generating IoT sensor readings...")
    sensors = generate_iot_sensor_readings(events)
    sensors.to_csv(os.path.join(OUTPUT_DIR, "iot_sensors.csv"), index=False)
    print(f"  -> {len(sensors)} readings saved")

    print("Generating weather station readings...")
    weather = generate_weather_readings(events)
    weather.to_csv(os.path.join(OUTPUT_DIR, "weather.csv"), index=False)
    print(f"  -> {len(weather)} readings saved")

    print("Generating social media posts...")
    posts = generate_social_media_posts(events)
    posts.to_csv(os.path.join(OUTPUT_DIR, "social_media.csv"), index=False)
    print(f"  -> {len(posts)} posts saved")

    print("Generating GPS/traffic readings...")
    traffic = generate_gps_traffic(events)
    traffic.to_csv(os.path.join(OUTPUT_DIR, "gps_traffic.csv"), index=False)
    print(f"  -> {len(traffic)} readings saved")

    print("\nAll Phase 1 data generated successfully in data/raw/")
    print(f"Event types: {events['disaster_type'].value_counts().to_dict()}")
    print(f"Severity distribution: {events['severity'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()