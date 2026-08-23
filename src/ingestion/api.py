"""
FastAPI ingestion layer — exposes the multi-source disaster data as REST

endpoints, simulating what a real ingestion API would look like in front

of live emergency calls / sensors / weather / social media / GPS feeds.

Run with: uvicorn api:app --reload --port 8000

Then open: http://127.0.0.1:8000/docs
"""

import os
import sys
import io
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, Depends, Query, UploadFile, File
from sqlalchemy.orm import Session
from sqlalchemy import asc
from PIL import Image

from database import (
    get_db, DisasterEvent, EmergencyCall, IoTSensorReading,
    WeatherReading, SocialMediaPost, GPSTrafficReading,
)

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "detection"))
from inference import predict_image  # noqa: E402

# Project root added so package-style imports (src.severity.*, src.resources.*,
# src.prediction.*) resolve regardless of the current working directory
# this file is launched from.
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.severity.severity_api import router as severity_router  # noqa: E402
from src.resources.allocation_api import router as allocation_router  # noqa: E402
from src.prediction.prediction_api import router as prediction_router  # noqa: E402

app = FastAPI(
    title="Disaster Intelligence Platform - Ingestion API",
    description="Phase 1: Multi-source data ingestion for AI-024",
    version="0.1.0",
)

app.include_router(severity_router)
app.include_router(allocation_router)
app.include_router(prediction_router)


def _serialize(rows):
    return [
        {c.name: getattr(row, c.name) for c in row.__table__.columns}
        for row in rows
    ]


@app.get("/")
def root():
    return {"status": "ok", "service": "disaster-intelligence-ingestion-api"}


@app.get("/events")
def get_events(
    disaster_type: Optional[str] = None,
    severity: Optional[str] = None,
    limit: int = Query(50, le=500),
    db: Session = Depends(get_db),
):
    q = db.query(DisasterEvent)
    if disaster_type:
        q = q.filter(DisasterEvent.disaster_type == disaster_type)
    if severity:
        q = q.filter(DisasterEvent.severity == severity)
    rows = q.order_by(asc(DisasterEvent.start_time)).limit(limit).all()
    return _serialize(rows)


@app.get("/events/{event_id}")
def get_event_detail(event_id: str, db: Session = Depends(get_db)):
    event = db.query(DisasterEvent).filter(DisasterEvent.event_id == event_id).first()
    if not event:
        return {"error": "event not found"}
    return {
        "event": _serialize([event])[0],
        "calls": _serialize(db.query(EmergencyCall).filter(EmergencyCall.event_id == event_id).all()),
        "sensor_readings": _serialize(db.query(IoTSensorReading).filter(IoTSensorReading.event_id == event_id).all()),
        "weather": _serialize(db.query(WeatherReading).filter(WeatherReading.event_id == event_id).all()),
        "social_posts": _serialize(db.query(SocialMediaPost).filter(SocialMediaPost.event_id == event_id).all()),
        "traffic": _serialize(db.query(GPSTrafficReading).filter(GPSTrafficReading.event_id == event_id).all()),
    }


@app.get("/ingest/calls")
def get_calls(
    since: Optional[datetime] = None,
    limit: int = Query(50, le=1000),
    db: Session = Depends(get_db),
):
    q = db.query(EmergencyCall)
    if since:
        q = q.filter(EmergencyCall.timestamp >= since)
    rows = q.order_by(asc(EmergencyCall.timestamp)).limit(limit).all()
    return _serialize(rows)


@app.get("/ingest/sensors")
def get_sensors(
    since: Optional[datetime] = None,
    limit: int = Query(50, le=1000),
    db: Session = Depends(get_db),
):
    q = db.query(IoTSensorReading)
    if since:
        q = q.filter(IoTSensorReading.timestamp >= since)
    rows = q.order_by(asc(IoTSensorReading.timestamp)).limit(limit).all()
    return _serialize(rows)


@app.get("/ingest/weather")
def get_weather(
    since: Optional[datetime] = None,
    limit: int = Query(50, le=1000),
    db: Session = Depends(get_db),
):
    q = db.query(WeatherReading)
    if since:
        q = q.filter(WeatherReading.timestamp >= since)
    rows = q.order_by(asc(WeatherReading.timestamp)).limit(limit).all()
    return _serialize(rows)


@app.get("/ingest/social")
def get_social(
    since: Optional[datetime] = None,
    limit: int = Query(50, le=1000),
    db: Session = Depends(get_db),
):
    q = db.query(SocialMediaPost)
    if since:
        q = q.filter(SocialMediaPost.timestamp >= since)
    rows = q.order_by(asc(SocialMediaPost.timestamp)).limit(limit).all()
    return _serialize(rows)


@app.get("/ingest/traffic")
def get_traffic(
    since: Optional[datetime] = None,
    limit: int = Query(50, le=1000),
    db: Session = Depends(get_db),
):
    q = db.query(GPSTrafficReading)
    if since:
        q = q.filter(GPSTrafficReading.timestamp >= since)
    rows = q.order_by(asc(GPSTrafficReading.timestamp)).limit(limit).all()
    return _serialize(rows)


@app.post("/detect/image")
async def detect_disaster_image(file: UploadFile = File(...)):
    """
    Accepts an uploaded image and returns the predicted disaster type
    (Cyclone / Earthquake / Flood / Wildfire) with confidence scores.
    """
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents))
    except Exception:
        return {"error": "Could not read uploaded file as an image"}

    result = predict_image(image)
    result["filename"] = file.filename
    return result


@app.get("/stats/summary")
def get_summary(db: Session = Depends(get_db)):
    from sqlalchemy import func

    type_counts = dict(
        db.query(DisasterEvent.disaster_type, func.count(DisasterEvent.event_id))
        .group_by(DisasterEvent.disaster_type).all()
    )

    severity_counts = dict(
        db.query(DisasterEvent.severity, func.count(DisasterEvent.event_id))
        .group_by(DisasterEvent.severity).all()
    )

    return {
        "total_events": db.query(DisasterEvent).count(),
        "total_calls": db.query(EmergencyCall).count(),
        "total_sensor_readings": db.query(IoTSensorReading).count(),
        "total_weather_readings": db.query(WeatherReading).count(),
        "total_social_posts": db.query(SocialMediaPost).count(),
        "total_traffic_readings": db.query(GPSTrafficReading).count(),
        "events_by_type": type_counts,
        "events_by_severity": severity_counts,
    }