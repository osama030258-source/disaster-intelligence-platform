"""
Hospital Capacity Simulator — Phase 4, Step 2.

Generates a realistic set of hospitals per city, scaled by the same
hospital_capacity tier + population profile already established in
src/severity/city_population.py, so the resource allocation engine
(Phase 4) and severity engine (Phase 3) stay consistent about what
"high/medium/low hospital capacity" means for a given city.

Each hospital gets total_beds, icu_beds, and a realistic current
occupancy so the allocation engine can see which hospitals have room
versus which are near capacity.
"""
import os
import sys
import random
import uuid
from datetime import datetime, timezone

from sqlalchemy import create_engine, Column, String, Float, Integer, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "severity"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "simulators"))
from city_population import CITY_PROFILES, HOSPITAL_CAPACITY_SCORE  # noqa: E402
from config import LOCATIONS  # noqa: E402

random.seed(48)

# ============================================================
# DB SETUP — reuses the same disaster_platform.db as everything else
# ============================================================
_DB_DIR = os.path.join(os.path.dirname(__file__), "..", "ingestion")
_DB_PATH = os.path.join(_DB_DIR, "disaster_platform.db")
DATABASE_URL = f"sqlite:///{_DB_PATH}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class Hospital(Base):
    __tablename__ = "hospitals"

    hospital_id = Column(String, primary_key=True)
    name = Column(String)
    city = Column(String, index=True)
    lat = Column(Float)
    lon = Column(Float)
    total_beds = Column(Integer)
    icu_beds = Column(Integer)
    occupied_beds = Column(Integer)
    occupancy_pct = Column(Float)
    status = Column(String)  # "operational", "near_capacity", "overwhelmed"
    updated_at = Column(DateTime)


def init_db():
    Base.metadata.create_all(bind=engine)


# ============================================================
# HOSPITAL COUNT & BED SIZING PER CITY
# ============================================================

HOSPITAL_COUNT_BY_TIER = {
    "high": (8, 14),
    "medium": (3, 6),
    "low": (1, 3),
}

BEDS_PER_HOSPITAL_BY_TIER = {
    "high": (150, 500),
    "medium": (60, 200),
    "low": (20, 80),
}

ICU_BED_FRACTION = 0.12  # rough real-world proxy: ~10-15% of beds are ICU

NAME_PREFIXES = ["Civil", "General", "District Headquarters", "Teaching", "Services",
                 "Combined Military", "Jinnah", "Allied", "Government", "City"]
NAME_SUFFIXES = ["Hospital", "Medical Complex", "Health Centre"]


def _location_lookup():
    return {loc["name"]: loc for loc in LOCATIONS}


def _generate_hospital_name(city: str, index: int) -> str:
    prefix = random.choice(NAME_PREFIXES)
    suffix = random.choice(NAME_SUFFIXES)
    return f"{city} {prefix} {suffix} {index + 1}"


def generate_hospitals() -> list:
    locations = _location_lookup()
    hospitals = []

    for city, profile in CITY_PROFILES.items():
        tier = profile["hospital_capacity"]
        loc = locations.get(city)
        if not loc:
            continue

        n_hospitals = random.randint(*HOSPITAL_COUNT_BY_TIER[tier])
        bed_range = BEDS_PER_HOSPITAL_BY_TIER[tier]

        for i in range(n_hospitals):
            total_beds = random.randint(*bed_range)
            icu_beds = max(2, int(total_beds * ICU_BED_FRACTION))

            occupancy_roll = random.random()
            if occupancy_roll < 0.10:
                occupancy_pct = round(random.uniform(90, 100), 1)
                status = "overwhelmed"
            elif occupancy_roll < 0.30:
                occupancy_pct = round(random.uniform(80, 90), 1)
                status = "near_capacity"
            else:
                occupancy_pct = round(random.uniform(45, 80), 1)
                status = "operational"

            occupied_beds = int(total_beds * occupancy_pct / 100)

            hospitals.append(Hospital(
                hospital_id=str(uuid.uuid4()),
                name=_generate_hospital_name(city, i),
                city=city,
                lat=loc["lat"] + random.uniform(-0.04, 0.04),
                lon=loc["lon"] + random.uniform(-0.04, 0.04),
                total_beds=total_beds,
                icu_beds=icu_beds,
                occupied_beds=occupied_beds,
                occupancy_pct=occupancy_pct,
                status=status,
                updated_at=datetime.now(timezone.utc),
            ))

    return hospitals


def save_hospitals(hospitals: list):
    init_db()
    session = SessionLocal()
    session.query(Hospital).delete()
    session.bulk_save_objects(hospitals)
    session.commit()
    session.close()


def main():
    hospitals = generate_hospitals()
    save_hospitals(hospitals)

    print(f"Generated {len(hospitals)} hospitals across {len(CITY_PROFILES)} cities\n")

    by_city = {}
    for h in hospitals:
        by_city.setdefault(h.city, []).append(h)

    for city, hlist in by_city.items():
        total_beds = sum(h.total_beds for h in hlist)
        total_icu = sum(h.icu_beds for h in hlist)
        avg_occ = sum(h.occupancy_pct for h in hlist) / len(hlist)
        print(f"{city:15s} | {len(hlist):2d} hospitals | {total_beds:5d} beds | "
              f"{total_icu:3d} ICU | avg occupancy={avg_occ:.1f}%")

    status_counts = {}
    for h in hospitals:
        status_counts[h.status] = status_counts.get(h.status, 0) + 1
    print(f"\nStatus distribution: {status_counts}")


if __name__ == "__main__":
    main()