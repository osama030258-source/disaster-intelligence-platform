"""
Command Center — Phase 7.

Provides the "human-in-the-loop" operational layer on top of Phases 1-6:
  - Manual resource assignment (override/supplement the Phase 4 LP allocation)
  - Emergency broadcasts (simulated public/agency alerts)
  - Inter-agency communication log
  - Decision history (audit trail of every action taken on an event)
  - Incident timeline (auto-assembled from every phase's timestamped data)

All actions are logged to decision_log, so the timeline and audit trail
are always reconstructable — important for a public-safety system where
"who decided what, and when" needs to be answerable.
"""
import os
import sys
import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, String, Float, DateTime

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.ingestion.database import Base, engine, SessionLocal, DisasterEvent
from src.severity.severity_db import SeverityScore
from src.resources.resource_pool import ResourceUnit
from src.resources.allocation_engine import ResourceAllocation, HospitalRecommendation

AGENCIES = [
    "1122 Emergency Response", "NDMA", "Provincial Disaster Authority",
    "Pakistan Army Corps", "Edhi Foundation", "Red Crescent Society",
    "Local Police", "Fire Brigade HQ",
]

BROADCAST_CHANNELS = ["SMS Alert", "Radio", "TV Emergency Banner", "Social Media", "Siren/PA System"]


# ============================================================
# DB MODELS
# ============================================================

class Broadcast(Base):
    __tablename__ = "broadcasts"

    broadcast_id = Column(String, primary_key=True)
    event_id = Column(String, index=True)
    message = Column(String)
    channel = Column(String)
    sent_by = Column(String)
    sent_at = Column(DateTime)


class AgencyMessage(Base):
    __tablename__ = "agency_messages"

    message_id = Column(String, primary_key=True)
    event_id = Column(String, index=True)
    agency_name = Column(String)
    message = Column(String)
    sent_at = Column(DateTime)


class DecisionLog(Base):
    __tablename__ = "decision_log"

    decision_id = Column(String, primary_key=True)
    event_id = Column(String, index=True)
    action_type = Column(String)  # "manual_assignment", "broadcast_sent", "agency_message", "allocation_refresh"
    description = Column(String)
    actor = Column(String)
    logged_at = Column(DateTime)


class ManualAssignment(Base):
    __tablename__ = "manual_assignments"

    assignment_id = Column(String, primary_key=True)
    event_id = Column(String, index=True)
    unit_id = Column(String, index=True)
    unit_type = Column(String)
    assigned_by = Column(String)
    note = Column(String)
    assigned_at = Column(DateTime)


def init_command_center_tables():
    Base.metadata.create_all(bind=engine, tables=[
        Broadcast.__table__, AgencyMessage.__table__,
        DecisionLog.__table__, ManualAssignment.__table__,
    ])


# ============================================================
# ACTIONS (all writes go through these + auto-log to decision_log)
# ============================================================

def log_decision(db, event_id: str, action_type: str, description: str, actor: str = "Operator"):
    entry = DecisionLog(
        decision_id=str(uuid.uuid4()),
        event_id=event_id,
        action_type=action_type,
        description=description,
        actor=actor,
        logged_at=datetime.now(timezone.utc),
    )
    db.add(entry)
    return entry


def send_broadcast(event_id: str, message: str, channel: str, sent_by: str = "Operator") -> dict:
    init_command_center_tables()
    db = SessionLocal()
    try:
        broadcast_id = str(uuid.uuid4())
        sent_at = datetime.now(timezone.utc)
        broadcast = Broadcast(
            broadcast_id=broadcast_id, event_id=event_id, message=message,
            channel=channel, sent_by=sent_by, sent_at=sent_at,
        )
        db.add(broadcast)
        log_decision(db, event_id, "broadcast_sent",
                     f"Broadcast sent via {channel}: \"{message[:60]}...\"" if len(message) > 60 else
                     f"Broadcast sent via {channel}: \"{message}\"", sent_by)
        db.commit()
        return {"broadcast_id": broadcast_id, "event_id": event_id, "message": message,
                "channel": channel, "sent_by": sent_by, "sent_at": sent_at}
    finally:
        db.close()


def send_agency_message(event_id: str, agency_name: str, message: str) -> dict:
    init_command_center_tables()
    db = SessionLocal()
    try:
        message_id = str(uuid.uuid4())
        sent_at = datetime.now(timezone.utc)
        msg = AgencyMessage(
            message_id=message_id, event_id=event_id, agency_name=agency_name,
            message=message, sent_at=sent_at,
        )
        db.add(msg)
        log_decision(db, event_id, "agency_message",
                     f"{agency_name}: \"{message[:60]}...\"" if len(message) > 60 else
                     f"{agency_name}: \"{message}\"", agency_name)
        db.commit()
        return {"message_id": message_id, "event_id": event_id, "agency_name": agency_name,
                "message": message, "sent_at": sent_at}
    finally:
        db.close()


def manual_assign_unit(event_id: str, unit_id: str, note: str = "", assigned_by: str = "Operator"):
    """
    Manually assigns a unit to an event, overriding/supplementing the LP
    allocation. Checks the unit exists and isn't already committed elsewhere
    in resource_allocations for a *different* event before assigning.
    """
    init_command_center_tables()
    db = SessionLocal()
    try:
        unit = db.query(ResourceUnit).filter(ResourceUnit.unit_id == unit_id).first()
        if not unit:
            return {"error": f"Unit {unit_id} not found"}

        existing = db.query(ResourceAllocation).filter(
            ResourceAllocation.unit_id == unit_id
        ).first()
        if existing and existing.event_id != event_id:
            return {"error": f"Unit {unit_id} is already allocated to event {existing.event_id}. "
                              "Reassigning may leave that event under-resourced — confirm before overriding."}

        assignment = ManualAssignment(
            assignment_id=str(uuid.uuid4()), event_id=event_id, unit_id=unit_id,
            unit_type=unit.unit_type, assigned_by=assigned_by, note=note,
            assigned_at=datetime.now(timezone.utc),
        )
        db.add(assignment)
        log_decision(db, event_id, "manual_assignment",
                     f"Manually assigned {unit.unit_type} ({unit_id}) — {note}" if note else
                     f"Manually assigned {unit.unit_type} ({unit_id})", assigned_by)
        db.commit()
        return {"status": "ok", "assignment_id": assignment.assignment_id}
    finally:
        db.close()


# ============================================================
# READ / TIMELINE ASSEMBLY
# ============================================================

def get_incident_timeline(event_id: str) -> list:
    """
    Assembles a chronological timeline for one event from every phase's
    timestamped tables: event creation, severity computation, resource
    allocation, hospital recommendation, manual assignments, broadcasts,
    agency messages, and decisions.
    """
    init_command_center_tables()
    db = SessionLocal()
    try:
        timeline = []

        event = db.query(DisasterEvent).filter(DisasterEvent.event_id == event_id).first()
        if event:
            timeline.append({
                "timestamp": event.start_time, "type": "event_detected",
                "actor": "System", "description": f"{event.disaster_type} detected in {event.location_name}",
            })

        severity = db.query(SeverityScore).filter(SeverityScore.event_id == event_id).first()
        if severity and severity.computed_at:
            timeline.append({
                "timestamp": severity.computed_at, "type": "severity_assessed",
                "actor": "Severity Engine", "description": f"Severity score computed: {severity.severity_score:.2f}",
            })

        allocations = db.query(ResourceAllocation).filter(ResourceAllocation.event_id == event_id).all()
        if allocations:
            first_alloc_time = min(a.computed_at for a in allocations if a.computed_at)
            timeline.append({
                "timestamp": first_alloc_time, "type": "resources_allocated",
                "actor": "Allocation Engine", "description": f"{len(allocations)} resource units allocated (LP optimizer)",
            })

        manual = db.query(ManualAssignment).filter(ManualAssignment.event_id == event_id).all()
        for m in manual:
            timeline.append({
                "timestamp": m.assigned_at, "type": "manual_assignment",
                "actor": m.assigned_by, "description": f"Manually assigned {m.unit_type} ({m.unit_id})",
            })

        broadcasts = db.query(Broadcast).filter(Broadcast.event_id == event_id).all()
        for b in broadcasts:
            timeline.append({
                "timestamp": b.sent_at, "type": "broadcast",
                "actor": b.sent_by, "description": f"[{b.channel}] {b.message}",
            })

        messages = db.query(AgencyMessage).filter(AgencyMessage.event_id == event_id).all()
        for msg in messages:
            timeline.append({
                "timestamp": msg.sent_at, "type": "agency_message",
                "actor": msg.agency_name, "description": msg.message,
            })

        timeline.sort(key=lambda x: x["timestamp"] or datetime.min)
        return timeline
    finally:
        db.close()


def get_decision_history(event_id: str = None, limit: int = 100) -> list:
    """Global or per-event decision audit log, most recent first."""
    db = SessionLocal()
    try:
        init_command_center_tables()
        q = db.query(DecisionLog)
        if event_id:
            q = q.filter(DecisionLog.event_id == event_id)
        rows = q.order_by(DecisionLog.logged_at.desc()).limit(limit).all()
        return [
            {"decision_id": r.decision_id, "event_id": r.event_id, "action_type": r.action_type,
             "description": r.description, "actor": r.actor, "logged_at": r.logged_at}
            for r in rows
        ]
    finally:
        db.close()


if __name__ == "__main__":
    init_command_center_tables()
    print("Command Center tables created: broadcasts, agency_messages, decision_log, manual_assignments")