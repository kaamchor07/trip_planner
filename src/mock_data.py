"""
Synthetic place generator standing in for the real data pull.

Why mock data at all: the sandbox this was built in can't reach the Google Places
or Wikivoyage APIs (network allowlist doesn't cover them), and this project needs
an actual API key regardless. `scraper.py` defines the real interface — this file
exists purely so the solver/scoring/split logic can be built and tested end-to-end
today. Swapping this out for `scraper.py`'s live implementation later does not
touch any other module.
"""
import random
from .models import Place, TAXONOMY

# A small set of archetype place "shapes" so generated data is at least plausible,
# not pure random noise -- e.g. a "museum" archetype is culture-heavy, a "trailhead"
# is adventure-heavy, etc. This mirrors what real LLM tagging output looks like.
ARCHETYPES = [
    ("Museum", "culture", {"culture": 0.75, "relax": 0.15, "food": 0.05, "adventure": 0.03, "nightlife": 0.02}),
    ("Historic Site", "culture", {"culture": 0.8, "relax": 0.1, "adventure": 0.05, "food": 0.03, "nightlife": 0.02}),
    ("Hiking Trail", "outdoor", {"adventure": 0.85, "relax": 0.1, "culture": 0.03, "food": 0.01, "nightlife": 0.01}),
    ("Adventure Park", "outdoor", {"adventure": 0.9, "relax": 0.03, "culture": 0.02, "food": 0.03, "nightlife": 0.02}),
    ("Beach", "outdoor", {"relax": 0.7, "adventure": 0.2, "culture": 0.03, "food": 0.05, "nightlife": 0.02}),
    ("Spa", "wellness", {"relax": 0.9, "culture": 0.02, "adventure": 0.01, "food": 0.03, "nightlife": 0.04}),
    ("Food Market", "food", {"food": 0.75, "culture": 0.15, "relax": 0.05, "adventure": 0.02, "nightlife": 0.03}),
    ("Fine Dining", "food", {"food": 0.85, "nightlife": 0.08, "culture": 0.04, "relax": 0.02, "adventure": 0.01}),
    ("Rooftop Bar", "nightlife", {"nightlife": 0.75, "food": 0.15, "relax": 0.05, "culture": 0.03, "adventure": 0.02}),
    ("Nightclub", "nightlife", {"nightlife": 0.9, "food": 0.03, "relax": 0.02, "culture": 0.03, "adventure": 0.02}),
    ("Park", "outdoor", {"relax": 0.5, "adventure": 0.3, "culture": 0.1, "food": 0.05, "nightlife": 0.05}),
    ("Viewpoint", "aesthetic", {"relax": 0.5, "culture": 0.2, "adventure": 0.25, "food": 0.02, "nightlife": 0.03}),
]


def generate_places(city_center_lat, city_center_lon, n=40, seed=42):
    rng = random.Random(seed)
    places = []
    for i in range(n):
        name, cat, tag_center = rng.choice(ARCHETYPES)
        # jitter tags a bit so not every "Museum" scores identically
        tags = {}
        for t in TAXONOMY:
            base = tag_center.get(t, 0.0)
            jitter = rng.uniform(-0.05, 0.05)
            tags[t] = max(0.0, base + jitter)
        # jitter location within roughly a 10km box around city center
        lat = city_center_lat + rng.uniform(-0.09, 0.09)
        lon = city_center_lon + rng.uniform(-0.09, 0.09)
        places.append(Place(
            id=f"place_{i:03d}",
            name=f"{name} #{i}",
            description=f"A {name.lower()} spot generated for testing.",
            lat=lat,
            lon=lon,
            category_raw=cat,
            tags=tags,
            est_duration_hours=round(rng.uniform(0.75, 3.0), 2),
            cost_per_person=round(rng.choice([0, 0, 5, 10, 15, 25, 40, 60]), 2),
            rating=round(rng.uniform(3.2, 5.0), 1),
        ))
    return places
