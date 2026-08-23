"""
Database storage for Phase 5 heuristic predictions — Step 3.

Uses a single unified `predictions` table (rather than 6 separate tables)
since all 6 targets share the same shape: event_id, a prediction type, a
0-100-ish risk/estimate score, a label, and a JSON blob of the inputs that
produced it (for explainability/audit, consistent with Phase 3's approach).
"""

import sys
import os
import json
from datetime import datetime, timezone

from sqlalchemy import Column, String, Float, DateTime
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.ingestion.database import Base, engine, SessionLocal
from src.prediction.heuristic_predictions import (
    compute_flood_expansion_risk,
    compute_fire_spread_risk,
    compute_traffic_congestion_outlook,
    compute_shelter_occupancy_estimate,
    compute_hospital_overload_risk,
    compute_rescue_completion_time,
)


class Prediction(Base):
    __tablename__ = "predictions"

    prediction_id = Column(String, primary_key=True)
    event_id = Column(String, index=True)
    disaster_type = Column(String)
    location_name = Column(String)

    prediction_type = Column(String, index=True)
    risk_score = Column(Float, nullable=True)
    risk_label = Column(String)

    inputs_json = Column(String)
    computed_at = Column(DateTime)


def init_predictions_table():
    Base.metadata.create_all(bind=engine, tables=[Prediction.__table__])


def _compute_all_predictions() -> pd.DataFrame:
    """Run all 6 heuristic formulas and concatenate into one long DataFrame."""
    frames = [
        compute_flood_expansion_risk(),
        compute_fire_spread_risk(),
        compute_traffic_congestion_outlook(),
        compute_shelter_occupancy_estimate(),
        compute_hospital_overload_risk(),
        compute_rescue_completion_time(),
    ]
    return pd.concat(frames, ignore_index=True)


def save_predictions_to_db():
    """Compute all 6 prediction types for all applicable events and (re)save to DB."""
    init_predictions_table()
    df = _compute_all_predictions()

    db = SessionLocal()
    now = datetime.now(timezone.utc)
    try:
        db.query(Prediction).delete()
        for i, row in df.iterrows():
            risk_score = row["risk_score"]
            db.add(Prediction(
                prediction_id=f"PRED-{row['event_id']}-{row['prediction_type']}",
                event_id=row["event_id"],
                disaster_type=row["disaster_type"],
                location_name=row["location_name"],
                prediction_type=row["prediction_type"],
                risk_score=None if pd.isna(risk_score) else float(risk_score),
                risk_label=row["risk_label"],
                inputs_json=json.dumps(row["inputs"], default=str),
                computed_at=now,
            ))
        db.commit()
        print(f"Saved {len(df)} predictions to DB (predictions table).")
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    return df


if __name__ == "__main__":
    df = save_predictions_to_db()
    print(f"\nBreakdown by prediction_type:")
    print(df["prediction_type"].value_counts().to_string())