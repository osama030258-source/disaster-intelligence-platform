"""
Shared configuration for the Disaster Intelligence Platform simulators.
Defines Pakistan-relevant locations, disaster types, and severity ranges
so all data sources (calls, sensors, weather, social media, GPS) stay
consistent with the same ground-truth events.
"""

# Major cities/regions with approximate lat/lon (used as event epicenters)
LOCATIONS = [
    {"name": "Karachi", "province": "Sindh", "lat": 24.8607, "lon": 67.0011, "flood_risk": "high"},
    {"name": "Lahore", "province": "Punjab", "lat": 31.5497, "lon": 74.3436, "flood_risk": "medium"},
    {"name": "Peshawar", "province": "KPK", "lat": 34.0151, "lon": 71.5249, "flood_risk": "medium"},
    {"name": "Islamabad", "province": "Federal", "lat": 33.6844, "lon": 73.0479, "flood_risk": "low"},
    {"name": "Quetta", "province": "Balochistan", "lat": 30.1798, "lon": 66.9750, "flood_risk": "low"},
    {"name": "Muzaffarabad", "province": "AJK", "lat": 34.3700, "lon": 73.4711, "flood_risk": "medium"},
    {"name": "Swat", "province": "KPK", "lat": 35.2227, "lon": 72.4258, "flood_risk": "high"},
    {"name": "Multan", "province": "Punjab", "lat": 30.1575, "lon": 71.5249, "flood_risk": "high"},
    {"name": "Hyderabad", "province": "Sindh", "lat": 25.3960, "lon": 68.3578, "flood_risk": "high"},
    {"name": "Bajaur", "province": "KPK", "lat": 34.6870, "lon": 71.5060, "flood_risk": "medium"},
]

DISASTER_TYPES = [
    "flood",
    "earthquake",
    "wildfire",
    "building_collapse",
    "landslide",
    "road_accident",
    "chemical_leak",
]

# Rough relative frequency weights per disaster type (higher = more common in Pakistan context)
DISASTER_TYPE_WEIGHTS = {
    "flood": 0.30,
    "earthquake": 0.15,
    "wildfire": 0.10,
    "building_collapse": 0.10,
    "landslide": 0.15,
    "road_accident": 0.15,
    "chemical_leak": 0.05,
}

SEVERITY_LEVELS = ["low", "moderate", "high", "critical"]

# Simulation window
SIMULATION_DAYS = 30
EVENTS_PER_DAY_RANGE = (0, 3)  # min/max new disaster events triggered per day

RANDOM_SEED = 42