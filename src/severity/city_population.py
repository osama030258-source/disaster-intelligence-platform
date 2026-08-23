"""
City population & infrastructure profile lookup for the Severity Assessment Engine.

Maps the 10 locations defined in src/simulators (config.py -> LOCATIONS) to
realistic population, density, and infrastructure metadata. Used by
feature_builder.py to estimate population_impact and infrastructure_damage
for each disaster event based on its epicenter city.

Population figures are approximate (2023 census / recent estimates),
density_tier and infra_quality are simplified categorical judgments used
to weight the rule-based severity engine — not precise GIS figures.
"""

# density_tier: relative population density (affects how fast an area gets impacted)
#   "very_high" > "high" > "medium" > "low"
# infra_quality: general infrastructure resilience (affects damage multiplier)
#   "strong" = better building codes / newer infra, "weak" = older/informal infra
# hospital_capacity: rough proxy for available medical resources (beds, tier-1 hospitals)
#   "high" / "medium" / "low"

CITY_PROFILES = {
    "Karachi": {
        "province": "Sindh",
        "population": 16_800_000,
        "density_tier": "very_high",
        "infra_quality": "medium",
        "hospital_capacity": "high",
        "flood_risk": "high",
    },
    "Lahore": {
        "province": "Punjab",
        "population": 13_000_000,
        "density_tier": "very_high",
        "infra_quality": "strong",
        "hospital_capacity": "high",
        "flood_risk": "medium",
    },
    "Peshawar": {
        "province": "KPK",
        "population": 2_300_000,
        "density_tier": "high",
        "infra_quality": "medium",
        "hospital_capacity": "medium",
        "flood_risk": "medium",
    },
    "Islamabad": {
        "province": "Federal",
        "population": 1_200_000,
        "density_tier": "medium",
        "infra_quality": "strong",
        "hospital_capacity": "high",
        "flood_risk": "low",
    },
    "Quetta": {
        "province": "Balochistan",
        "population": 1_140_000,
        "density_tier": "medium",
        "infra_quality": "weak",
        "hospital_capacity": "low",
        "flood_risk": "low",
    },
    "Muzaffarabad": {
        "province": "AJK",
        "population": 180_000,
        "density_tier": "low",
        "infra_quality": "weak",
        "hospital_capacity": "low",
        "flood_risk": "medium",
    },
    "Swat": {
        "province": "KPK",
        "population": 300_000,
        "density_tier": "medium",
        "infra_quality": "weak",
        "hospital_capacity": "low",
        "flood_risk": "high",
    },
    "Multan": {
        "province": "Punjab",
        "population": 2_000_000,
        "density_tier": "high",
        "infra_quality": "medium",
        "hospital_capacity": "medium",
        "flood_risk": "high",
    },
    "Hyderabad": {
        "province": "Sindh",
        "population": 1_900_000,
        "density_tier": "high",
        "infra_quality": "weak",
        "hospital_capacity": "medium",
        "flood_risk": "high",
    },
    "Bajaur": {
        "province": "KPK",
        "population": 220_000,
        "density_tier": "low",
        "infra_quality": "weak",
        "hospital_capacity": "low",
        "flood_risk": "medium",
    },
}

# Numeric multipliers derived from categorical tiers, used directly by rule_engine.py
DENSITY_MULTIPLIER = {
    "very_high": 1.0,
    "high": 0.8,
    "medium": 0.55,
    "low": 0.3,
}

INFRA_VULNERABILITY_MULTIPLIER = {
    # weaker infra = higher vulnerability = higher damage multiplier
    "weak": 1.0,
    "medium": 0.65,
    "strong": 0.35,
}

HOSPITAL_CAPACITY_SCORE = {
    "high": 1.0,
    "medium": 0.6,
    "low": 0.3,
}


def get_city_profile(city_name: str) -> dict:
    """
    Return the profile dict for a given city name.
    Falls back to a conservative default profile if the city isn't found,
    so the pipeline never crashes on unexpected/typo'd location data.
    """
    if city_name in CITY_PROFILES:
        return CITY_PROFILES[city_name]

    return {
        "province": "Unknown",
        "population": 500_000,
        "density_tier": "medium",
        "infra_quality": "medium",
        "hospital_capacity": "medium",
        "flood_risk": "medium",
    }


def get_density_multiplier(city_name: str) -> float:
    profile = get_city_profile(city_name)
    return DENSITY_MULTIPLIER[profile["density_tier"]]


def get_infra_vulnerability_multiplier(city_name: str) -> float:
    profile = get_city_profile(city_name)
    return INFRA_VULNERABILITY_MULTIPLIER[profile["infra_quality"]]


def get_hospital_capacity_score(city_name: str) -> float:
    profile = get_city_profile(city_name)
    return HOSPITAL_CAPACITY_SCORE[profile["hospital_capacity"]]


if __name__ == "__main__":
    # Quick sanity check when run directly
    for city, profile in CITY_PROFILES.items():
        print(
            f"{city:15s} | pop={profile['population']:>10,} | "
            f"density={profile['density_tier']:10s} | infra={profile['infra_quality']:8s} | "
            f"hospitals={profile['hospital_capacity']:6s} | flood_risk={profile['flood_risk']}"
        )