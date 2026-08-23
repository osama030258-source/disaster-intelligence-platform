"""
Utility Scoring — Phase 4, Step 4.

Computes a 0-1 utility score for assigning a specific resource unit (or
hospital) to a specific disaster event. This score feeds into Step 5's
allocation algorithm as the "value" of each possible assignment.
"""
from distance_utils import estimate_travel_time_minutes

RESOURCE_TYPE_SUITABILITY = {
    "flood": {
        "rescue_team": 1.0, "ambulance": 0.7, "medical_team": 0.6,
        "helicopter": 0.9, "fire_unit": 0.2,
    },
    "earthquake": {
        "rescue_team": 1.0, "ambulance": 0.9, "medical_team": 0.8,
        "helicopter": 0.8, "fire_unit": 0.5,
    },
    "wildfire": {
        "fire_unit": 1.0, "helicopter": 0.8, "rescue_team": 0.4,
        "ambulance": 0.5, "medical_team": 0.4,
    },
    "building_collapse": {
        "rescue_team": 1.0, "ambulance": 0.8, "medical_team": 0.7,
        "fire_unit": 0.6, "helicopter": 0.4,
    },
    "landslide": {
        "rescue_team": 1.0, "helicopter": 0.9, "ambulance": 0.6,
        "medical_team": 0.5, "fire_unit": 0.2,
    },
    "road_accident": {
        "ambulance": 1.0, "medical_team": 0.7, "rescue_team": 0.6,
        "fire_unit": 0.5, "helicopter": 0.2,
    },
    "chemical_leak": {
        "fire_unit": 1.0, "medical_team": 0.8, "ambulance": 0.7,
        "rescue_team": 0.5, "helicopter": 0.3,
    },
}

MAX_MEANINGFUL_ETA_MINUTES = 120.0


def _proximity_score(eta_minutes: float) -> float:
    capped = min(eta_minutes, MAX_MEANINGFUL_ETA_MINUTES)
    return max(0.0, 1.0 - (capped / MAX_MEANINGFUL_ETA_MINUTES))


def compute_resource_utility(disaster_type: str, severity_score: float,
                              unit_type: str, distance_km: float,
                              eta_minutes: float, unit_status: str) -> float:
    if unit_status != "available":
        return 0.0

    suitability = RESOURCE_TYPE_SUITABILITY.get(disaster_type, {}).get(unit_type, 0.3)
    proximity = _proximity_score(eta_minutes)

    severity_weight = 0.5 + (0.5 * severity_score)

    utility = (0.5 * suitability) + (0.5 * proximity * severity_weight)
    return round(min(utility, 1.0), 4)


def compute_hospital_utility(severity_score: float, distance_km: float,
                              eta_minutes: float, total_beds: int,
                              occupied_beds: int, icu_beds: int,
                              occupancy_pct: float) -> float:
    if occupancy_pct >= 95:
        return 0.0

    free_beds = max(total_beds - occupied_beds, 0)
    capacity_score = min(free_beds / max(total_beds, 1), 1.0)
    proximity = _proximity_score(eta_minutes)

    icu_fraction = icu_beds / max(total_beds, 1)
    icu_weight = 0.3 if severity_score > 0.6 else 0.1

    utility = (
        (0.4 * capacity_score)
        + (0.4 * proximity)
        + (icu_weight * min(icu_fraction * 5, 1.0))
    )
    return round(min(utility, 1.0), 4)


if __name__ == "__main__":
    eta = estimate_travel_time_minutes(distance_km=15, congestion_pct=30)

    fire_score = compute_resource_utility(
        disaster_type="wildfire", severity_score=0.8, unit_type="fire_unit",
        distance_km=15, eta_minutes=eta, unit_status="available",
    )
    ambulance_score = compute_resource_utility(
        disaster_type="wildfire", severity_score=0.8, unit_type="ambulance",
        distance_km=15, eta_minutes=eta, unit_status="available",
    )
    unavailable_score = compute_resource_utility(
        disaster_type="wildfire", severity_score=0.8, unit_type="fire_unit",
        distance_km=2, eta_minutes=5, unit_status="deployed",
    )

    print(f"Wildfire event | fire_unit (15km, available):  utility={fire_score}")
    print(f"Wildfire event | ambulance (15km, available):  utility={ambulance_score}")
    print(f"Wildfire event | fire_unit (2km, DEPLOYED):     utility={unavailable_score} (should be 0.0)")

    near_overwhelmed = compute_hospital_utility(
        severity_score=0.7, distance_km=3, eta_minutes=8,
        total_beds=200, occupied_beds=195, icu_beds=24, occupancy_pct=97.5,
    )
    far_available = compute_hospital_utility(
        severity_score=0.7, distance_km=20, eta_minutes=35,
        total_beds=200, occupied_beds=100, icu_beds=24, occupancy_pct=50.0,
    )
    print(f"\nOverwhelmed hospital (3km, 97.5% full):  utility={near_overwhelmed} (should be ~0.0)")
    print(f"Available hospital (20km, 50% full):      utility={far_available} (should be higher)")