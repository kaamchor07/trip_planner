"""
Loads real place data cached as JSON (see data/ooty_places_real.json) into Place
objects. This is the "real data" counterpart to mock_data.generate_places() --
same output shape, so solver/scorer/split_decision don't care which one fed them.

Why a cache file instead of a live call at runtime: this sandbox's network can't
reach Google Places or Wikipedia, so the real place list was pulled once via a
live place-search tool and hand-verified, then saved here. To refresh it (e.g. a
different city), rerun the same pull (scraper.py's fetch_from_google_places, once
you have a key) and regenerate a JSON file in this same shape.
"""
import json
from pathlib import Path

from .models import Place

DATA_DIR = Path(__file__).parent.parent / "data"


def load_places_from_json(path) -> list:
    path = Path(path)
    with open(path) as f:
        raw = json.load(f)
    return [
        Place(
            id=r["id"], name=r["name"], description=r["description"],
            lat=r["lat"], lon=r["lon"], category_raw=r["category_raw"],
            tags=r["tags"], est_duration_hours=r["est_duration_hours"],
            cost_per_person=r["cost_per_person"], rating=r.get("rating", 4.0),
            photo_url=r.get("photo_url", ""), source=r.get("source", "unknown"),
        )
        for r in raw
    ]


def load_ooty_places() -> list:
    return load_places_from_json(DATA_DIR / "ooty_places_real.json")
