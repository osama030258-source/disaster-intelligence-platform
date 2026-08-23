"""
Resource Pool Simulator — Phase 4, Step 1

Generates a synthetic fleet of emergency resource units (ambulances, fire
units, rescue teams, helicopters, medical teams) stationed across the 10
cities defined in src/simulators/config.py (LOCATIONS), scaled by each
city's population density (from city_population.py) so bigger/denser
cities realistically have larger fleets.

Each unit gets a home-base location (city center + small random jitter,
so units aren't all stacked on the exact same coordinate) and a status:
available / deployed / maintenance, matching what a live fleet-management
system would report.
"""

import sys
import os
import uuid
import random
from datetime import datetime, timezone

from sqlalchemy import Column, String, Float, DateTime

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.ingestion.database import Base, engine, SessionLocal
from src.severity.city_population import CITY_PROFILES, DENSITY_MULTIPLIER
from src.simulators.config import LOCATIONS

RANDOM_SEED = 42

# Baseline unit counts at "very_high" density (Karachi/Lahore tier).
# Scaled down for less dense cities via DENSITY_MULTIPLIER.
BASE_UNIT_COUNTS = {
    "ambulance": 14,
    "fire_unit": 8,
    "rescue_team": 6,
    "helicopter": 3,
    "medical_team": 10,
}

# Status distribution: most units available, some already deployed/in maintenance
STATUS_WEIGHTS = {"available": 0.75, "deployed": 0.18, "maintenance": 0.07}

# Small lat/lon jitter (~a few km) so units spread around the city center
JITTER_DEGREES = 0.05

# lat/lon lookup keyed by city name, built from the simulators' LOCATIONS list
CITY_COORDS = {loc["name"]: (loc["lat"], loc["lon"]) for loc in LOCATIONS}


# ============================================================
# DB MODEL
# ============================================================

class ResourceUnit(Base):
    __tablename__ = "resource_units"

    unit_id = Column(String, primary_key=True)
    unit_type = Column(String, index=True)  # ambulance / fire_unit / rescue_team / helicopter / medical_team
    home_city = Column(String, index=True)

    lat = Column(Float)
    lon = Column(Float)

    status = Column(String, index=True)  # available / deployed / maintenance

    updated_at = Column(DateTime)


def init_resource_table():
    Base.metadata.create_all(bind=engine, tables=[ResourceUnit.__table__])


# ============================================================
# GENERATION
# ============================================================

def _unit_count_for_city(unit_type: str, city_name: str) -> int:
    density_tier = CITY_PROFILES[city_name]["density_tier"]
    multiplier = DENSITY_MULTIPLIER[density_tier]
    base = BASE_UNIT_COUNTS[unit_type]
    return max(1, int(round(base * multiplier)))


def _sample_status(rng: random.Random) -> str:
    statuses = list(STATUS_WEIGHTS.keys())
    weights = list(STATUS_WEIGHTS.values())
    return rng.choices(statuses, weights=weights, k=1)[0]


def generate_resource_units() -> list:
    """Build the full synthetic fleet as a list of dicts."""
    rng = random.Random(RANDOM_SEED)
    units = []

    for city_name in CITY_PROFILES.keys():
        if city_name not in CITY_COORDS:
            continue  # safety guard, shouldn't happen since both lists share the same 10 cities
        base_lat, base_lon = CITY_COORDS[city_name]

        for unit_type in BASE_UNIT_COUNTS.keys():
            count = _unit_count_for_city(unit_type, city_name)
            for _ in range(count):
                units.append({
                    "unit_id": f"RU-{uuid.uuid4().hex[:10]}",
                    "unit_type": unit_type,
                    "home_city": city_name,
                    "lat": round(base_lat + rng.uniform(-JITTER_DEGREES, JITTER_DEGREES), 6),
                    "lon": round(base_lon + rng.uniform(-JITTER_DEGREES, JITTER_DEGREES), 6),
                    "status": _sample_status(rng),
                })

    return units


# ============================================================
# SAVE TO DB
# ============================================================

def save_resource_pool_to_db():
    """Generate the fleet and (re)save it into the resource_units table."""
    init_resource_table()
    units = generate_resource_units()

    db = SessionLocal()
    now = datetime.now(timezone.utc)
    try:
        db.query(ResourceUnit).delete()
        for u in units:
            db.add(ResourceUnit(
                unit_id=u["unit_id"],
                unit_type=u["unit_type"],
                home_city=u["home_city"],
                lat=u["lat"],
                lon=u["lon"],
                status=u["status"],
                updated_at=now,
            ))
        db.commit()
        print(f"Saved {len(units)} resource units to DB (resource_units table).")
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    return units


if __name__ == "__main__":
    units = save_resource_pool_to_db()

    # Summary breakdown for a sanity check
    import collections
    by_city_type = collections.Counter((u["home_city"], u["unit_type"]) for u in units)
    by_status = collections.Counter(u["status"] for u in units)

    print(f"\nTotal units: {len(units)}")
    print(f"\nBy status: {dict(by_status)}")
    print("\nBy city (ambulance counts, as a sample):")
    for city in CITY_PROFILES.keys():
        print(f"  {city:15s} ambulances={by_city_type[(city, 'ambulance')]:>3d}  "
              f"helicopters={by_city_type[(city, 'helicopter')]:>3d}")