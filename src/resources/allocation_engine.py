"""
Resource Allocation Engine — Phase 4, Step 5.

Uses PuLP (linear programming, CBC solver) to find the assignment of
available resource units to disaster events that MAXIMIZES total utility,
subject to:
  - each unit can only be assigned to one event
  - each event's per-type allocation is capped by its resource_requirement
    (from Phase 3's severity_scores.resource_requirement_json)

Hospitals aren't part of the hard LP assignment (patients aren't dispatched
like vehicles — many events can reasonably route casualties to the same
hospital as long as it has capacity). Instead, each event gets a ranked
top-N hospital recommendation based on utility_scoring.compute_hospital_utility.

Why LP over pure greedy heuristic: with multiple simultaneous events
competing for the same nearby units, a greedy "closest first" approach
can leave a high-severity event with no good options because a
lower-severity event grabbed the best units first. LP finds the
globally optimal assignment across all events at once.
"""
import os
import sys
import json
import uuid
from datetime import datetime, timezone

import pulp

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from distance_utils import haversine_distance_km, estimate_travel_time_minutes
from utility_scoring import compute_resource_utility, compute_hospital_utility

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.ingestion.database import Base, engine, SessionLocal, DisasterEvent, GPSTrafficReading
from src.severity.severity_db import SeverityScore
from src.resources.resource_pool import ResourceUnit
from src.resources.hospital_capacity import Hospital

from sqlalchemy import Column, String, Float, Integer, DateTime

# Maps resource_units.unit_type (singular) -> resource_requirement_json key (plural),
# matching the pattern used when Phase 3's rule_engine.py generated requirements.
UNIT_TYPE_TO_REQUIREMENT_KEY = {
    "ambulance": "ambulances",
    "fire_unit": "fire_units",
    "rescue_team": "rescue_teams",
    "helicopter": "helicopters",
    "medical_team": "medical_teams",
}

# Units farther than this are excluded from consideration entirely — keeps the
# LP problem size sane and reflects that a unit 500+ km away is never realistically
# going to be dispatched to an event regardless of what the optimizer says.
MAX_CONSIDERED_DISTANCE_KM = 400.0

TOP_N_HOSPITALS_PER_EVENT = 3


# ============================================================
# DB MODELS FOR ALLOCATION RESULTS
# ============================================================

class ResourceAllocation(Base):
    __tablename__ = "resource_allocations"

    allocation_id = Column(String, primary_key=True)
    event_id = Column(String, index=True)
    unit_id = Column(String, index=True)
    unit_type = Column(String)
    distance_km = Column(Float)
    eta_minutes = Column(Float)
    utility_score = Column(Float)
    computed_at = Column(DateTime)


class HospitalRecommendation(Base):
    __tablename__ = "hospital_recommendations"

    recommendation_id = Column(String, primary_key=True)
    event_id = Column(String, index=True)
    hospital_id = Column(String, index=True)
    hospital_name = Column(String)
    distance_km = Column(Float)
    eta_minutes = Column(Float)
    utility_score = Column(Float)
    rank = Column(Integer)
    computed_at = Column(DateTime)


def init_allocation_tables():
    Base.metadata.create_all(bind=engine, tables=[
        ResourceAllocation.__table__, HospitalRecommendation.__table__,
    ])


# ============================================================
# DATA LOADING
# ============================================================

def _load_events_with_severity(db):
    """Join events with their severity scores. Skips events with no score yet."""
    events = db.query(DisasterEvent).all()
    scores = {s.event_id: s for s in db.query(SeverityScore).all()}

    combined = []
    for e in events:
        score = scores.get(e.event_id)
        if score is None:
            continue
        try:
            requirement = json.loads(score.resource_requirement_json)
        except (json.JSONDecodeError, TypeError):
            requirement = {}
        combined.append({
            "event_id": e.event_id,
            "disaster_type": e.disaster_type,
            "location_name": e.location_name,
            "lat": e.lat,
            "lon": e.lon,
            "severity_score": score.severity_score,
            "resource_requirement": requirement,
        })
    return combined


def _avg_congestion_for_location(db, location_name: str) -> float:
    """Average congestion_pct for a location, used as a proxy for current traffic conditions."""
    readings = db.query(GPSTrafficReading).filter(
        GPSTrafficReading.location_name == location_name
    ).all()
    if not readings:
        return 30.0  # neutral default if no traffic data exists for this location
    return sum(r.congestion_pct for r in readings) / len(readings)


# ============================================================
# STEP 1: BUILD UTILITY MATRIX FOR RESOURCE UNITS
# ============================================================

def _build_resource_utility_matrix(db, events: list) -> list:
    """
    Returns a flat list of candidate (event, unit, utility, distance, eta) tuples
    for every available unit within MAX_CONSIDERED_DISTANCE_KM of each event.
    """
    available_units = db.query(ResourceUnit).filter(ResourceUnit.status == "available").all()
    candidates = []

    for event in events:
        congestion = _avg_congestion_for_location(db, event["location_name"])

        for unit in available_units:
            dist = haversine_distance_km(event["lat"], event["lon"], unit.lat, unit.lon)
            if dist > MAX_CONSIDERED_DISTANCE_KM:
                continue

            eta = estimate_travel_time_minutes(dist, congestion)
            utility = compute_resource_utility(
                disaster_type=event["disaster_type"],
                severity_score=event["severity_score"],
                unit_type=unit.unit_type,
                distance_km=dist,
                eta_minutes=eta,
                unit_status=unit.status,
            )
            if utility <= 0:
                continue

            candidates.append({
                "event_id": event["event_id"],
                "unit_id": unit.unit_id,
                "unit_type": unit.unit_type,
                "distance_km": round(dist, 2),
                "eta_minutes": eta,
                "utility": utility,
            })

    return candidates


# ============================================================
# STEP 2: SOLVE THE LP ASSIGNMENT PROBLEM
# ============================================================

def _solve_allocation(events: list, candidates: list) -> list:
    """
    Builds and solves the LP: maximize total utility of assignments, subject to
    each unit assigned at most once, and each event's per-type count capped by
    its resource_requirement.
    """
    if not candidates:
        return []

    prob = pulp.LpProblem("ResourceAllocation", pulp.LpMaximize)

    # decision variables: x[(event_id, unit_id)] = 1 if assigned
    x = {
        (c["event_id"], c["unit_id"]): pulp.LpVariable(
            f"x_{c['event_id']}_{c['unit_id']}", cat="Binary"
        )
        for c in candidates
    }

    # objective: maximize total utility
    prob += pulp.lpSum(
        c["utility"] * x[(c["event_id"], c["unit_id"])] for c in candidates
    )

    # constraint 1: each unit assigned to at most one event
    units_seen = set(c["unit_id"] for c in candidates)
    for unit_id in units_seen:
        relevant = [c for c in candidates if c["unit_id"] == unit_id]
        prob += pulp.lpSum(x[(c["event_id"], c["unit_id"])] for c in relevant) <= 1

    # constraint 2: each event's per-type assignments capped by resource_requirement
    event_lookup = {e["event_id"]: e for e in events}
    for event_id, event in event_lookup.items():
        requirement = event["resource_requirement"]
        for unit_type, req_key in UNIT_TYPE_TO_REQUIREMENT_KEY.items():
            cap = requirement.get(req_key, 0)
            relevant = [
                c for c in candidates
                if c["event_id"] == event_id and c["unit_type"] == unit_type
            ]
            if relevant:
                prob += pulp.lpSum(
                    x[(c["event_id"], c["unit_id"])] for c in relevant
                ) <= cap

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    assignments = []
    for c in candidates:
        var = x[(c["event_id"], c["unit_id"])]
        if var.value() == 1:
            assignments.append(c)

    return assignments


# ============================================================
# STEP 3: HOSPITAL RECOMMENDATIONS (ranked, not exclusive)
# ============================================================

def _build_hospital_recommendations(db, events: list) -> list:
    hospitals = db.query(Hospital).all()
    recommendations = []

    for event in events:
        congestion = _avg_congestion_for_location(db, event["location_name"])
        scored = []

        for h in hospitals:
            dist = haversine_distance_km(event["lat"], event["lon"], h.lat, h.lon)
            eta = estimate_travel_time_minutes(dist, congestion)
            utility = compute_hospital_utility(
                severity_score=event["severity_score"],
                distance_km=dist,
                eta_minutes=eta,
                total_beds=h.total_beds,
                occupied_beds=h.occupied_beds,
                icu_beds=h.icu_beds,
                occupancy_pct=h.occupancy_pct,
            )
            if utility <= 0:
                continue
            scored.append({
                "event_id": event["event_id"],
                "hospital_id": h.hospital_id,
                "hospital_name": h.name,
                "distance_km": round(dist, 2),
                "eta_minutes": eta,
                "utility": utility,
            })

        scored.sort(key=lambda s: s["utility"], reverse=True)
        for rank, s in enumerate(scored[:TOP_N_HOSPITALS_PER_EVENT], start=1):
            s["rank"] = rank
            recommendations.append(s)

    return recommendations


# ============================================================
# ORCHESTRATION + SAVE
# ============================================================

def run_allocation():
    init_allocation_tables()
    db = SessionLocal()

    try:
        events = _load_events_with_severity(db)
        print(f"Loaded {len(events)} events with severity scores")

        candidates = _build_resource_utility_matrix(db, events)
        print(f"Built {len(candidates)} viable event-unit candidate pairs")

        assignments = _solve_allocation(events, candidates)
        print(f"LP solver assigned {len(assignments)} units")

        recommendations = _build_hospital_recommendations(db, events)
        print(f"Built {len(recommendations)} hospital recommendations")

        now = datetime.now(timezone.utc)

        db.query(ResourceAllocation).delete()
        for a in assignments:
            db.add(ResourceAllocation(
                allocation_id=str(uuid.uuid4()),
                event_id=a["event_id"],
                unit_id=a["unit_id"],
                unit_type=a["unit_type"],
                distance_km=a["distance_km"],
                eta_minutes=a["eta_minutes"],
                utility_score=a["utility"],
                computed_at=now,
            ))

        db.query(HospitalRecommendation).delete()
        for r in recommendations:
            db.add(HospitalRecommendation(
                recommendation_id=str(uuid.uuid4()),
                event_id=r["event_id"],
                hospital_id=r["hospital_id"],
                hospital_name=r["hospital_name"],
                distance_km=r["distance_km"],
                eta_minutes=r["eta_minutes"],
                utility_score=r["utility"],
                rank=r["rank"],
                computed_at=now,
            ))

        db.commit()
        print("\nSaved allocations + hospital recommendations to DB.")

        return assignments, recommendations

    finally:
        db.close()


if __name__ == "__main__":
    assignments, recommendations = run_allocation()

    print(f"\n=== Sample assignments (first 10) ===")
    for a in assignments[:10]:
        print(f"  {a['event_id']} <- {a['unit_type']:12s} {a['unit_id']:12s} "
              f"({a['distance_km']:.1f} km, ETA {a['eta_minutes']:.0f} min, utility={a['utility']:.3f})")

    print(f"\n=== Sample hospital recommendations (first event) ===")
    if recommendations:
        first_event = recommendations[0]["event_id"]
        for r in [r for r in recommendations if r["event_id"] == first_event]:
            print(f"  #{r['rank']} {r['hospital_name']:30s} "
                  f"({r['distance_km']:.1f} km, ETA {r['eta_minutes']:.0f} min, utility={r['utility']:.3f})")