"""
FastAPI endpoints for the Severity Assessment Engine — Phase 3, Step 4.

Endpoints:
    GET /severity/{event_id}   -> single event's severity assessment
    GET /severity              -> all events, optionally sorted/filtered
    POST /severity/refresh     -> recompute + resave all scores from current DB data

This router is meant to be included into the main FastAPI app (the same
one from src/ingestion/api.py) via app.include_router(...).
"""

import sys
import os
import json

from fastapi import APIRouter, HTTPException, Query

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.ingestion.database import SessionLocal
from src.severity.severity_db import SeverityScore, save_scores_to_db
from src.severity.ml_explainer import explain_event


router = APIRouter(prefix="/severity", tags=["Severity Assessment"])


def _serialize(record: SeverityScore) -> dict:
    return {
        "event_id": record.event_id,
        "disaster_type": record.disaster_type,
        "location_name": record.location_name,
        "ground_truth_severity": record.ground_truth_severity,
        "severity_score": record.severity_score,
        "population_impact": record.population_impact,
        "infrastructure_damage": record.infrastructure_damage,
        "resource_requirement": json.loads(record.resource_requirement_json),
        "confidence_score": record.confidence_score,
        "computed_at": record.computed_at.isoformat() if record.computed_at else None,
    }


@router.get("/{event_id}")
def get_severity(event_id: str):
    """Get the severity assessment for a single event."""
    db = SessionLocal()
    try:
        record = db.query(SeverityScore).filter(SeverityScore.event_id == event_id).first()
        if record is None:
            raise HTTPException(status_code=404, detail=f"No severity score found for event_id={event_id}")
        return _serialize(record)
    finally:
        db.close()


@router.get("")
def list_severity(
    sort_by: str = Query("severity_score", enum=["severity_score", "population_impact", "confidence_score"]),
    descending: bool = True,
    min_severity: float = Query(0.0, ge=0.0, le=100.0),
):
    """List severity assessments for all events, sorted and optionally filtered by minimum severity."""
    db = SessionLocal()
    try:
        query = db.query(SeverityScore).filter(SeverityScore.severity_score >= min_severity)
        sort_col = getattr(SeverityScore, sort_by)
        query = query.order_by(sort_col.desc() if descending else sort_col.asc())
        records = query.all()
        return {
            "count": len(records),
            "results": [_serialize(r) for r in records],
        }
    finally:
        db.close()


@router.post("/refresh")
def refresh_severity_scores():
    """Recompute severity scores for all events from current sensor/weather/GPS/NLP data and resave."""
    try:
        save_scores_to_db()
        return {"status": "ok", "message": "Severity scores recomputed and saved."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/explain/{event_id}")
def get_severity_explanation(event_id: str):
    """
    SHAP-based feature contribution breakdown for a single event's severity
    score, via the XGBoost surrogate model trained on the rule engine's output.
    Requires the surrogate model to have been trained first
    (python src/severity/ml_explainer.py).
    """
    try:
        return explain_event(event_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))