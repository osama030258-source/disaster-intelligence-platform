"""
Resource Allocation API — Phase 4, Step 6.

Exposes the LP allocation results (resource_allocations,
hospital_recommendations tables) as REST endpoints, and provides a
/allocation/refresh endpoint to recompute everything from live data
(same pattern as severity_api.py's /severity/refresh).

Mount this router into the main FastAPI app (src/ingestion/api.py):
    from src.resources.allocation_api import router as allocation_router
    app.include_router(allocation_router)
"""
import os
import sys
from typing import Optional

from fastapi import APIRouter, Query
from sqlalchemy import func

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from allocation_engine import (
    run_allocation, ResourceAllocation, HospitalRecommendation, init_allocation_tables,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.ingestion.database import SessionLocal

router = APIRouter(prefix="/allocation", tags=["Resource Allocation"])


def _serialize(rows):
    return [
        {c.name: getattr(row, c.name) for c in row.__table__.columns}
        for row in rows
    ]


@router.get("")
def get_all_allocations(
    event_id: Optional[str] = None,
    unit_type: Optional[str] = None,
    limit: int = Query(100, le=1000),
):
    """Returns resource unit assignments, optionally filtered by event or unit type."""
    db = SessionLocal()
    try:
        q = db.query(ResourceAllocation)
        if event_id:
            q = q.filter(ResourceAllocation.event_id == event_id)
        if unit_type:
            q = q.filter(ResourceAllocation.unit_type == unit_type)
        rows = q.limit(limit).all()
        return _serialize(rows)
    finally:
        db.close()


@router.get("/{event_id}")
def get_event_allocation(event_id: str):
    """
    Full allocation picture for one event: assigned resource units +
    ranked hospital recommendations.
    """
    db = SessionLocal()
    try:
        allocations = db.query(ResourceAllocation).filter(
            ResourceAllocation.event_id == event_id
        ).all()
        hospitals = db.query(HospitalRecommendation).filter(
            HospitalRecommendation.event_id == event_id
        ).order_by(HospitalRecommendation.rank).all()

        if not allocations and not hospitals:
            return {"error": "No allocation data found for this event_id. "
                              "Has /allocation/refresh been run since this event's severity score was computed?"}

        return {
            "event_id": event_id,
            "resource_units_assigned": _serialize(allocations),
            "hospital_recommendations": _serialize(hospitals),
        }
    finally:
        db.close()


@router.get("/hospitals/{event_id}")
def get_hospital_recommendations(event_id: str):
    """Just the ranked hospital recommendations for one event."""
    db = SessionLocal()
    try:
        rows = db.query(HospitalRecommendation).filter(
            HospitalRecommendation.event_id == event_id
        ).order_by(HospitalRecommendation.rank).all()
        return _serialize(rows)
    finally:
        db.close()


@router.post("/refresh")
def refresh_allocations():
    """
    Recomputes the full LP allocation + hospital recommendations from
    current live data (events, severity_scores, resource_units, hospitals,
    gps_traffic) and overwrites the stored results.
    """
    assignments, recommendations = run_allocation()
    return {
        "status": "ok",
        "units_assigned": len(assignments),
        "hospital_recommendations": len(recommendations),
    }


@router.get("/stats/summary")
def allocation_summary():
    """Quick health-check view: how many units/events are covered, by type."""
    db = SessionLocal()
    try:
        total_assignments = db.query(ResourceAllocation).count()
        by_type = dict(
            db.query(ResourceAllocation.unit_type, func.count(ResourceAllocation.allocation_id))
            .group_by(ResourceAllocation.unit_type).all()
        )
        events_covered = db.query(func.count(func.distinct(ResourceAllocation.event_id))).scalar()
        total_hospital_recs = db.query(HospitalRecommendation).count()

        return {
            "total_unit_assignments": total_assignments,
            "assignments_by_unit_type": by_type,
            "events_with_assignments": events_covered,
            "total_hospital_recommendations": total_hospital_recs,
        }
    finally:
        db.close()