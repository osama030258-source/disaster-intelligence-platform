"""
Distance & travel-time utilities — Phase 4, Step 3.

Provides:
  - haversine_distance_km(): great-circle distance between two lat/lon points
  - nearest_units(): sorts a list of resources/hospitals by distance to an event
  - estimate_travel_time_minutes(): distance + local traffic congestion (from
    Phase 1's gps_traffic data) -> a rough ETA, so the allocation engine
    doesn't just pick the geographically closest unit if it's stuck in
    heavy traffic.
"""
import math


EARTH_RADIUS_KM = 6371.0

BASE_SPEED_KMH = 40.0


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Great-circle distance between two points on Earth, in kilometers.
    """
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return EARTH_RADIUS_KM * c


def estimate_travel_time_minutes(distance_km: float, congestion_pct: float = 0) -> float:
    """
    Rough ETA given distance and local traffic congestion percentage (0-100).
    """
    congestion_pct = max(0.0, min(100.0, congestion_pct))
    speed_factor = 1.0 - (0.75 * congestion_pct / 100.0)
    effective_speed_kmh = max(BASE_SPEED_KMH * speed_factor, 5.0)

    travel_time_hours = distance_km / effective_speed_kmh
    return round(travel_time_hours * 60, 1)


def nearest_units(event_lat: float, event_lon: float, units: list, lat_key: str = "lat",
                   lon_key: str = "lon", congestion_pct: float = 0) -> list:
    """
    Given an event location and a list of dict-like objects each with lat/lon
    fields, returns the same list sorted by distance (closest first), with
    'distance_km' and 'eta_minutes' added to each entry.
    """
    def _get(obj, key):
        if isinstance(obj, dict):
            return obj[key]
        return getattr(obj, key)

    enriched = []
    for unit in units:
        lat = _get(unit, lat_key)
        lon = _get(unit, lon_key)
        dist = haversine_distance_km(event_lat, event_lon, lat, lon)
        eta = estimate_travel_time_minutes(dist, congestion_pct)

        enriched.append({
            "unit": unit,
            "distance_km": round(dist, 2),
            "eta_minutes": eta,
        })

    return sorted(enriched, key=lambda x: x["distance_km"])


if __name__ == "__main__":
    karachi = (24.8607, 67.0011)
    lahore = (31.5497, 74.3436)

    dist = haversine_distance_km(*karachi, *lahore)
    print(f"Karachi -> Lahore straight-line distance: {dist:.1f} km (expect ~1050-1100 km)")

    eta_clear = estimate_travel_time_minutes(dist, congestion_pct=0)
    eta_jammed = estimate_travel_time_minutes(dist, congestion_pct=90)
    print(f"ETA with no traffic: {eta_clear} min ({eta_clear/60:.1f} hours)")
    print(f"ETA with 90% congestion: {eta_jammed} min ({eta_jammed/60:.1f} hours)")

    p1 = (24.8607, 67.0011)
    p2 = (24.8750, 67.0300)
    local_dist = haversine_distance_km(*p1, *p2)
    print(f"\nLocal intra-city distance test: {local_dist:.2f} km (expect a few km)")