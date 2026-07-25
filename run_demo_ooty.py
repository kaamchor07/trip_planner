"""
Run with: python3 run_demo_ooty.py
Uses REAL Ooty place data (data/ooty_places_real.json -- pulled from live place
search, not the synthetic mock generator) to run the same split-decision pipeline.
"""
import sys
sys.path.insert(0, ".")

from src.real_data import load_ooty_places
from src.models import Person, TripConfig
from src.pipeline import run, format_report


def make_config():
    return TripConfig(num_days=2, hours_per_day=8.0)


def scenario_ooty_divergent():
    places = load_ooty_places()
    people = [
        Person("p1", "Rahul", {"adventure": 0.7, "relax": 0.2, "culture": 0.05, "food": 0.03, "nightlife": 0.02}, budget=2000),
        Person("p2", "Meera", {"adventure": 0.65, "relax": 0.25, "food": 0.05, "culture": 0.03, "nightlife": 0.02}, budget=1800),
        Person("p3", "Ananya", {"culture": 0.6, "food": 0.25, "relax": 0.1, "adventure": 0.03, "nightlife": 0.02}, budget=2500),
        Person("p4", "Karthik", {"culture": 0.55, "food": 0.3, "relax": 0.1, "adventure": 0.03, "nightlife": 0.02}, budget=2200),
    ]
    result = run(people, places, make_config())
    print(format_report(result, people, places, currency="\u20b9"))


if __name__ == "__main__":
    places = load_ooty_places()
    print(f"Loaded {len(places)} REAL places for Ooty (source: {places[0].source})\n")
    for p in places[:5]:
        print(f"  - {p.name}: {p.description}")
    print(f"  ... and {len(places) - 5} more\n")

    print("########## OOTY: DIVERGENT GROUP (adventure duo vs culture/food duo) ##########\n")
    scenario_ooty_divergent()
