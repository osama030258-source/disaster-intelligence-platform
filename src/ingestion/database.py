"""
SQLAlchemy models for the ingestion layer.
Uses local SQLite for simplicity.
Swap DATABASE_URL for PostgreSQL + PostGIS later without changing model code much.
"""

import os

from sqlalchemy import (
    create_engine,
    Column,
    String,
    Float,
    DateTime,
    Boolean,
    Integer
)
from sqlalchemy.orm import declarative_base, sessionmaker


# ============================================================
# DATABASE CONFIGURATION
# ============================================================

_DB_DIR = os.path.dirname(os.path.abspath(__file__))
_DB_PATH = os.path.join(_DB_DIR, "disaster_platform.db")

DATABASE_URL = f"sqlite:///{_DB_PATH}"


# ============================================================
# DATABASE ENGINE
# ============================================================

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)


# ============================================================
# DATABASE SESSION
# ============================================================

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


# ============================================================
# BASE MODEL
# ============================================================

Base = declarative_base()


# ============================================================
# DISASTER EVENTS
# ============================================================

class DisasterEvent(Base):
    __tablename__ = "events"

    event_id = Column(String, primary_key=True)
    disaster_type = Column(String, index=True)
    location_name = Column(String, index=True)
    province = Column(String)

    lat = Column(Float)
    lon = Column(Float)

    severity = Column(String)

    start_time = Column(DateTime, index=True)
    end_time = Column(DateTime)

    population_impact_estimate = Column(Integer)


# ============================================================
# EMERGENCY CALLS
# ============================================================

class EmergencyCall(Base):
    __tablename__ = "emergency_calls"

    call_id = Column(String, primary_key=True)

    event_id = Column(
        String,
        index=True,
        nullable=True
    )

    timestamp = Column(
        DateTime,
        index=True
    )

    caller_lat = Column(Float)
    caller_lon = Column(Float)

    location_name = Column(String)

    transcript_summary = Column(String)

    caller_state = Column(String)

    duration_seconds = Column(Integer)

    is_noise = Column(Boolean)


# ============================================================
# IOT SENSOR READINGS
# ============================================================

class IoTSensorReading(Base):
    __tablename__ = "iot_sensors"

    reading_id = Column(
        String,
        primary_key=True
    )

    sensor_id = Column(
        String,
        index=True
    )

    location_name = Column(String)

    lat = Column(Float)
    lon = Column(Float)

    timestamp = Column(
        DateTime,
        index=True
    )

    water_level_m = Column(Float)

    seismic_activity = Column(Float)

    battery_pct = Column(Integer)

    event_id = Column(
        String,
        nullable=True
    )


# ============================================================
# WEATHER READINGS
# ============================================================

class WeatherReading(Base):
    __tablename__ = "weather"

    reading_id = Column(
        String,
        primary_key=True
    )

    location_name = Column(String)

    lat = Column(Float)
    lon = Column(Float)

    timestamp = Column(
        DateTime,
        index=True
    )

    rainfall_mm = Column(Float)

    temperature_c = Column(Float)

    humidity_pct = Column(Integer)

    wind_speed_kmh = Column(Float)

    event_id = Column(
        String,
        nullable=True
    )


# ============================================================
# SOCIAL MEDIA POSTS
# ============================================================

class SocialMediaPost(Base):
    __tablename__ = "social_media"

    post_id = Column(
        String,
        primary_key=True
    )

    event_id = Column(
        String,
        index=True,
        nullable=True
    )

    timestamp = Column(
        DateTime,
        index=True
    )

    location_name = Column(String)

    lat = Column(Float)
    lon = Column(Float)

    text = Column(String)

    sentiment = Column(String)

    likes = Column(Integer)

    shares = Column(Integer)

    is_noise = Column(Boolean)


# ============================================================
# GPS TRAFFIC READINGS
# ============================================================

class GPSTrafficReading(Base):
    __tablename__ = "gps_traffic"

    reading_id = Column(
        String,
        primary_key=True
    )

    location_name = Column(String)

    lat = Column(Float)
    lon = Column(Float)

    timestamp = Column(
        DateTime,
        index=True
    )

    congestion_pct = Column(Integer)

    avg_speed_kmh = Column(Float)

    active_gps_devices = Column(Integer)

    event_id = Column(
        String,
        nullable=True
    )


# ============================================================
# NLP PREDICTIONS
# ============================================================

class NLPPrediction(Base):
    __tablename__ = "nlp_predictions"

    prediction_id = Column(
        String,
        primary_key=True
    )

    # "call" or "social_post"
    source_type = Column(
        String,
        index=True
    )

    # call_id or post_id
    source_id = Column(
        String,
        index=True
    )

    # Ground truth event, if any
    event_id = Column(
        String,
        nullable=True
    )

    # Original text
    text = Column(String)

    # NLP model prediction
    predicted_disaster_type = Column(String)

    # Actual disaster type, if available
    ground_truth_disaster_type = Column(
        String,
        nullable=True
    )

    # Predicted urgency level
    urgency_level = Column(String)

    # NLP model confidence
    confidence = Column(Float)

    # AI model reasoning
    reasoning = Column(String)

    # Whether the prediction was correct
    is_correct = Column(
        Boolean,
        nullable=True
    )


# ============================================================
# INITIALIZE DATABASE
# ============================================================

def init_db():
    Base.metadata.create_all(bind=engine)


# ============================================================
# DATABASE SESSION DEPENDENCY
# ============================================================

def get_db():
    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()