"""
Database model + persistence layer for severity scores — Phase 3, Step 4.

Adds a `severity_scores` table to the existing SQLite DB (same engine/Base
as src/ingestion/database.py) and provides a function to compute + store
scores for all events.
"""

import sys
import os
import json
from datetime import datetime, timezone


from sqlalchemy import Column, String, Float, Integer, DateTime
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.ingestion.database import Base, engine, SessionLocal
from src.severity.rule_engine import score_all_events


# ============================================================
# SEVERITY SCORES TABLE
# ============================================================

class SeverityScore(Base):
    __tablename__ = "severity_scores"

    event_id = Column(String, primary_key=True)

    disaster_type = Column(String, index=True)
    location_name = Column(String, index=True)

    ground_truth_severity = Column(String)
    severity_score = Column(Float)

    population_impact = Column(Integer)
    infrastructure_damage = Column(String)

    # Stored as JSON string: {"ambulances": n, "fire_units": n, ...}
    resource_requirement_json = Column(String)

    confidence_score = Column(Float)

    computed_at = Column(DateTime)


def init_severity_table():
    """Create the severity_scores table if it doesn't already exist."""
    Base.metadata.create_all(bind=engine, tables=[SeverityScore.__table__])


# ============================================================
# SAVE / REFRESH SCORES
# ============================================================

def save_scores_to_db(results_df: pd.DataFrame = None):
    """
    Compute (if not provided) and upsert severity scores for all events
    into the severity_scores table. Re-running this fully refreshes scores
    (delete + reinsert) so it's safe to call again after upstream data changes.
    """
    if results_df is None:
        results_df = score_all_events()

    init_severity_table()
    db = SessionLocal()
    now = datetime.now(timezone.utc)

    try:
        # Clear existing scores so re-runs don't leave stale duplicates
        db.query(SeverityScore).delete()

        for _, row in results_df.iterrows():
            record = SeverityScore(
                event_id=row["event_id"],
                disaster_type=row["disaster_type"],
                location_name=row["location_name"],
                ground_truth_severity=row["ground_truth_severity"],
                severity_score=row["severity_score"],
                population_impact=int(row["population_impact"]),
                infrastructure_damage=row["infrastructure_damage"],
                resource_requirement_json=json.dumps(row["resource_requirement"]),
                confidence_score=row["confidence_score"],
                computed_at=now,
            )
            db.add(record)

        db.commit()
        print(f"Saved {len(results_df)} severity scores to DB (severity_scores table).")

    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    save_scores_to_db()