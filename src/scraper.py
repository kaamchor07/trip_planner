"""
Real data source interface — 100% free, no API key, no credit card needed.

Sources used:
  - Nominatim (OpenStreetMap)  : geocode a city name → bounding box
  - Overpass API (OpenStreetMap): pull tourist POIs inside that bounding box
  - Wikipedia REST API         : get a one-sentence description + thumbnail photo
                                 for each place (keyless, no billing account)

The old Google Places stubs are kept as comments for reference if you get a
billing-enabled key later. scraper.py's output shape is unchanged — same raw
dicts that tagger.py and the pipeline expect.
"""
import time
import re

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_HEADERS = {"User-Agent": "TripPlannerApp/1.0 (educational project)"}

# Per OSM tag → (est_duration_hours, cost_per_person_local_currency_approx)
# Cost is intentionally a rough bucket: 0 = free, 5/10/15/25 = USD-ish tiers.
# The caller (scrape_city.py) can scale these for a specific city/currency.
_OSM_HEURISTICS = {
    "museum":          (2.0,  10),
    "gallery":         (1.5,   8),
    "attraction":      (2.0,  10),
    "viewpoint":       (1.0,   0),
    "theme_park":      (4.0,  25),
    "zoo":             (3.0,  15),
    "aquarium":        (2.0,  15),
    "artwork":         (0.5,   0),
    "park":            (1.5,   0),
    "nature_reserve":  (3.0,   5),
    "garden":          (1.5,   5),
    "beach":           (2.5,   0),
    "restaurant":      (1.5,  20),
    "cafe":            (1.0,   8),
    "food_court":      (1.0,  10),
    "marketplace":     (1.5,  10),
    "castle":          (2.5,  12),
    "fort":            (2.0,  10),
    "ruins":           (2.0,   8),
    "historic":        (1.5,   5),
    "memorial":        (0.75,  0),
    "monument":        (0.75,  0),
    "peak":            (4.0,   0),
    "waterfall":       (2.0,   0),
    "cave_entrance":   (1.5,   5),
    "hot_spring":      (2.0,  10),
    "spa":             (2.0,  20),
}
_DEFAULT_HEURISTICS = (1.5, 5)


def _heuristics(category_raw: str):
    """Return (est_duration_hours, cost_per_person) for a given OSM category."""
    return _OSM_HEURISTICS.get(category_raw.lower(), _DEFAULT_HEURISTICS)


# ---------------------------------------------------------------------------
# Step 1: geocode city → bounding box via Nominatim
# ---------------------------------------------------------------------------

def geocode_city(city: str) -> dict:
    """
    Resolve a city name to lat/lon + bounding box using Nominatim (free, no key).
    Returns {"lat", "lon", "south", "north", "west", "east", "display_name"}.
    """
    import urllib.request, urllib.parse, json as _json
    params = urllib.parse.urlencode({
        "q": city,
        "format": "json",
        "limit": 1,
        "featuretype": "settlement",
    })
    url = f"https://nominatim.openstreetmap.org/search?{params}"
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=15) as resp:
        results = _json.loads(resp.read())
    if not results:
        raise ValueError(f"Nominatim could not geocode city: '{city}'")
    r = results[0]
    bbox = r.get("boundingbox", [])  # [south, north, west, east]
    if len(bbox) != 4:
        # fallback: build a ±0.15° box around the centre
        lat, lon = float(r["lat"]), float(r["lon"])
        bbox = [lat - 0.15, lat + 0.15, lon - 0.15, lon + 0.15]
    return {
        "lat": float(r["lat"]),
        "lon": float(r["lon"]),
        "south": float(bbox[0]),
        "north": float(bbox[1]),
        "west":  float(bbox[2]),
        "east":  float(bbox[3]),
        "display_name": r.get("display_name", city),
    }


# ---------------------------------------------------------------------------
# Step 2: pull POIs via Overpass API
# ---------------------------------------------------------------------------

_OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# OSM tags we care about — maps to the category_raw we store
_TOURISM_VALUES  = "attraction|museum|viewpoint|artwork|gallery|theme_park|zoo|aquarium"
_LEISURE_VALUES  = "park|nature_reserve|garden|beach_resort"
_AMENITY_VALUES  = "restaurant|cafe|food_court|marketplace"
_HISTORIC_VALUES = "castle|fort|ruins|memorial|monument|archaeological_site"
_NATURAL_VALUES  = "peak|waterfall|cave_entrance|hot_spring|beach"


def fetch_from_overpass(city: str, max_results: int = 60) -> list:
    """
    Pull tourist POIs for a city from OpenStreetMap via Overpass.
    Returns a list of raw dicts — same shape expected by tagger.tag_place_rule_based()
    and the scrape_city pipeline.

    No API key or credit card required.
    Nominatim ToS: 1 request/second for geocoding (we sleep 1 s before the
    Overpass call anyway, so we're well within limits).
    """
    import urllib.request, urllib.parse, json as _json

    geo = geocode_city(city)
    s, n, w, e = geo["south"], geo["north"], geo["west"], geo["east"]

    # Build Overpass QL query — union of several tag families
    bbox_str = f"{s},{w},{n},{e}"
    query = f"""
[out:json][timeout:30];
(
  node["tourism"~"{_TOURISM_VALUES}"]({bbox_str});
  way ["tourism"~"{_TOURISM_VALUES}"]({bbox_str});
  node["leisure"~"{_LEISURE_VALUES}"]({bbox_str});
  node["amenity"~"{_AMENITY_VALUES}"]({bbox_str});
  node["historic"~"{_HISTORIC_VALUES}"]({bbox_str});
  node["natural"~"{_NATURAL_VALUES}"]({bbox_str});
);
out body center {max_results * 3};
"""

    time.sleep(1)  # be polite — Overpass rate-limits aggressively
    data_enc = urllib.parse.urlencode({"data": query}).encode()
    req = urllib.request.Request(_OVERPASS_URL, data=data_enc, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=35) as resp:
        elements = _json.loads(resp.read()).get("elements", [])

    results = []
    seen_names = set()

    for el in elements:
        tags = el.get("tags", {})
        name = tags.get("name", "").strip()
        if not name or name in seen_names:
            continue
        seen_names.add(name)

        # Coordinates: nodes have lat/lon directly; ways have a computed centre
        if el["type"] == "node":
            lat, lon = el.get("lat"), el.get("lon")
        else:
            centre = el.get("center", {})
            lat, lon = centre.get("lat"), centre.get("lon")
        if lat is None or lon is None:
            continue

        # Pick the most meaningful OSM tag as our category_raw
        category_raw = (
            tags.get("tourism")
            or tags.get("leisure")
            or tags.get("amenity")
            or tags.get("historic")
            or tags.get("natural")
            or "attraction"
        )
        # Normalise underscored OSM values (e.g. "archaeological_site" → keep as-is)
        category_raw = category_raw.replace("-", "_")

        # OSM description tags, in priority order
        description = (
            tags.get("description:en")
            or tags.get("description")
            or ""
        ).strip()

        dur, cost = _heuristics(category_raw)

        results.append({
            "source": "openstreetmap",
            "osm_id": f"{el['type']}/{el['id']}",
            "name": name,
            "description": description,   # may be empty — fetcher will try Wikipedia
            "lat": lat,
            "lon": lon,
            "category_raw": category_raw,
            "rating": 4.0,               # OSM has no ratings; neutral default
            "est_duration_hours": dur,
            "cost_per_person": cost,
        })

        if len(results) >= max_results:
            break

    return results


# ---------------------------------------------------------------------------
# Step 3: Wikipedia — free description text + thumbnail
# ---------------------------------------------------------------------------

def fetch_wikimedia_data(place_name: str, city: str = "") -> dict:
    """
    Uses Wikipedia's public REST APIs (no key, no billing) to get:
      - A one-sentence plain-text description of the place
      - A thumbnail image URL

    Both may be empty strings if no matching article is found.
    Safe to call from any machine with normal internet access.
    """
    import urllib.request, urllib.parse, json as _json

    query = f"{place_name} {city}".strip()

    # ---- search for the best-matching article title --------------------
    search_params = urllib.parse.urlencode({
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "srlimit": 1,
    })
    search_url = f"https://en.wikipedia.org/w/api.php?{search_params}"
    try:
        req = urllib.request.Request(search_url, headers=_HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            search_data = _json.loads(resp.read())
        hits = search_data.get("query", {}).get("search", [])
        if not hits:
            return {"description": "", "photo_url": ""}
        title = hits[0]["title"]
    except Exception:
        return {"description": "", "photo_url": ""}

    # ---- fetch page summary (description + thumbnail) ------------------
    safe_title = urllib.parse.quote(title.replace(" ", "_"))
    summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{safe_title}"
    try:
        req2 = urllib.request.Request(summary_url, headers=_HEADERS)
        with urllib.request.urlopen(req2, timeout=10) as resp2:
            data = _json.loads(resp2.read())
    except Exception:
        return {"description": "", "photo_url": ""}

    # First sentence of the extract — enough for a trip-card blurb
    extract = data.get("extract", "")
    first_sentence = re.split(r"(?<=[.!?])\s", extract)[0] if extract else ""

    photo_url = data.get("thumbnail", {}).get("source", "")
    return {"description": first_sentence, "photo_url": photo_url}


# Backwards-compatible alias — old code called this name
def fetch_wikimedia_thumbnail(place_name: str, city: str = "") -> str:
    return fetch_wikimedia_data(place_name, city).get("photo_url", "")


# ---------------------------------------------------------------------------
# (Reference) Google Places stubs — kept for when you have an API key
# ---------------------------------------------------------------------------

def fetch_from_google_places(city: str, api_key: str = None, max_results: int = 60) -> list:
    """
    Needs GOOGLE_PLACES_API_KEY env var AND a billing-enabled GCP project.
    Kept as a reference; use fetch_from_overpass() if you have no credit card.
    """
    import os
    api_key = api_key or os.environ.get("GOOGLE_PLACES_API_KEY")
    if not api_key:
        raise RuntimeError(
            "No Google Places API key. Set GOOGLE_PLACES_API_KEY or use fetch_from_overpass()."
        )
    import urllib.request, urllib.parse, json as _json
    url = "https://maps.googleapis.com/maps/api/place/textsearch/json"
    params = urllib.parse.urlencode({"query": f"tourist attractions in {city}", "key": api_key})
    req = urllib.request.Request(f"{url}?{params}", headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = _json.loads(resp.read())
    results = []
    for r in data.get("results", [])[:max_results]:
        results.append({
            "source": "google_places",
            "place_id": r.get("place_id"),
            "name": r.get("name"),
            "description": r.get("formatted_address", ""),
            "lat": r["geometry"]["location"]["lat"],
            "lon": r["geometry"]["location"]["lng"],
            "category_raw": (r.get("types") or ["unknown"])[0],
            "rating": r.get("rating", 4.0),
            "price_level": r.get("price_level"),
        })
    return results
