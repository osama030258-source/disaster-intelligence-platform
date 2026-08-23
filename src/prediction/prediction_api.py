"""
FastAPI endpoints for the AI Prediction Engine — Phase 5, Step 4.

Endpoints:
    GET  /predictions/{event_id}          -> all 6 prediction types for one event
    GET  /predictions                     -> all predictions, filterable by type/label
    GET  /predictions/type/{pred_type}    -> all events for one prediction type, sorted by risk
    POST /predictions/refresh             -> recompute all 6 formulas from current DB data
"""

import sys
import os
import json

from fastapi import APIRouter, HTTPException, Query

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.ingestion.database import SessionLocal
from src.prediction.prediction_db import Prediction, save_predictions_to_db


router = APIRouter(prefix="/predictions", tags=["Prediction Engine"])

VALID_TYPES = [
    "flood_expansion_risk", "fire_spread_risk", "traffic_congestion_outlook",
    "shelter_occupancy_estimate", "hospital_overload_risk", "rescue_completion_time_hours",
]


def _serialize(record: Prediction) -> dict:
    return {
        "prediction_id": record.prediction_id,
        "event_id": record.event_id,
        "disaster_type": record.disaster_type,
        "location_name": record.location_name,
        "prediction_type": record.prediction_type,
        "risk_score": record.risk_score,
        "risk_label": record.risk_label,
        "inputs": json.loads(record.inputs_json) if record.inputs_json else {},
        "computed_at": record.computed_at.isoformat() if record.computed_at else None,
    }


@router.get("/{event_id}")
def get_event_predictions(event_id: str):
    """All applicable prediction types (flood/fire/traffic/shelter/hospital/rescue) for a single event."""
    db = SessionLocal()
    try:
        records = db.query(Prediction).filter(Prediction.event_id == event_id).all()
        if not records:
            raise HTTPException(status_code=404, detail=f"No predictions found for event_id={event_id}")
        return {
            "event_id": event_id,
            "count": len(records),
            "predictions": [_serialize(r) for r in records],
        }
    finally:
        db.close()


@router.get("")
def list_predictions(
    prediction_type: str = Query(None, enum=VALID_TYPES),
    risk_label: str = Query(None, enum=["low", "moderate", "high", "critical", "fast", "slow", "insufficient_data"]),
):
    """List all predictions, optionally filtered by prediction_type and/or risk_label."""
    db = SessionLocal()
    try:
        query = db.query(Prediction)
        if prediction_type:
            query = query.filter(Prediction.prediction_type == prediction_type)
        if risk_label:
            query = query.filter(Prediction.risk_label == risk_label)
        records = query.all()
        return {"count": len(records), "results": [_serialize(r) for r in records]}
    finally:
        db.close()


@router.get("/type/{pred_type}")
def get_predictions_by_type(pred_type: str):
    """All events for a single prediction type, sorted by risk_score descending (nulls last)."""
    if pred_type not in VALID_TYPES:
        raise HTTPException(status_code=400, detail=f"Invalid prediction_type. Must be one of: {VALID_TYPES}")

    db = SessionLocal()
    try:
        records = (
            db.query(Prediction)
            .filter(Prediction.prediction_type == pred_type)
            .all()
        )
        # Sort with NULL risk_score (insufficient_data) last
        records.sort(key=lambda r: (r.risk_score is None, -(r.risk_score or 0)))
        return {
            "prediction_type": pred_type,
            "count": len(records),
            "results": [_serialize(r) for r in records],
        }
    finally:
        db.close()


@router.post("/refresh")
def refresh_predictions():
    """Recompute all 6 heuristic prediction formulas from current DB data and resave."""
    try:
        df = save_predictions_to_db()
        return {
            "status": "ok",
            "message": f"Recomputed {len(df)} predictions across 6 formula types.",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))