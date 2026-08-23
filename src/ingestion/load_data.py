"""
Loads the CSVs generated in data/raw/ into the SQLite database.
Run this once after generate_all.py, and again anytime you regenerate data.
"""
import os
import pandas as pd

from database import (
    engine, init_db, SessionLocal,
    DisasterEvent, EmergencyCall, IoTSensorReading,
    WeatherReading, SocialMediaPost, GPSTrafficReading,
)

DATA_DIR = os.path.join("..", "..", "data", "raw")


def load_csv_to_table(csv_name: str, model, date_cols: list):
    path = os.path.join(DATA_DIR, csv_name)
    df = pd.read_csv(path, parse_dates=date_cols)
    df = df.where(pd.notnull(df), None)  # NaN -> None for nullable columns

    session = SessionLocal()
    session.query(model).delete()

    records = df.to_dict(orient="records")
    session.bulk_insert_mappings(model, records)
    session.commit()
    session.close()
    print(f"  -> loaded {len(records)} rows into {model.__tablename__}")


def main():
    print("Initializing database schema...")
    init_db()

    print("Loading events.csv...")
    load_csv_to_table("events.csv", DisasterEvent, ["start_time", "end_time"])

    print("Loading emergency_calls.csv...")
    load_csv_to_table("emergency_calls.csv", EmergencyCall, ["timestamp"])

    print("Loading iot_sensors.csv...")
    load_csv_to_table("iot_sensors.csv", IoTSensorReading, ["timestamp"])

    print("Loading weather.csv...")
    load_csv_to_table("weather.csv", WeatherReading, ["timestamp"])

    print("Loading social_media.csv...")
    load_csv_to_table("social_media.csv", SocialMediaPost, ["timestamp"])

    print("Loading gps_traffic.csv...")
    load_csv_to_table("gps_traffic.csv", GPSTrafficReading, ["timestamp"])

    print("\nAll data loaded into disaster_platform.db")


if __name__ == "__main__":
    main()