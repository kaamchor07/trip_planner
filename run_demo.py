"""
Run with: python3 run_demo.py
Builds a mock city dataset, then runs two scenarios through the full pipeline:
  1. A group whose preferences genuinely diverge (half adventure, half culture) --
     should trigger a split recommendation.
  2. A group with aligned preferences -- should keep a shared itinerary.
"""
import sys
sys.path.insert(0, ".")

from src.mock_data import generate_places
from src.models import Person, TripConfig
from src.pipeline import run, format_report

CITY_LAT, CITY_LON = 48.8566, 2.3522  # Paris, arbitrary choice for mock coords


def make_config():
    return TripConfig(num_days=3, hours_per_day=8.0)


def scenario_divergent():
    places = generate_places(CITY_LAT, CITY_LON, n=40, seed=1)
    people = [
        Person("p1", "Alice", {"adventure": 0.8, "relax": 0.1, "culture": 0.05, "food": 0.03, "nightlife": 0.02}, budget=300),
        Person("p2", "Bob", {"adventure": 0.75, "relax": 0.15, "culture": 0.05, "food": 0.03, "nightlife": 0.02}, budget=280),
        Person("p3", "Carla", {"culture": 0.8, "relax": 0.1, "food": 0.05, "adventure": 0.03, "nightlife": 0.02}, budget=350),
        Person("p4", "Dev", {"culture": 0.75, "relax": 0.1, "food": 0.1, "adventure": 0.03, "nightlife": 0.02}, budget=320),
    ]
    result = run(people, places, make_config())
    print(format_report(result, people, places))


def scenario_aligned():
    places = generate_places(CITY_LAT, CITY_LON, n=40, seed=1)
    people = [
        Person("p1", "Alice", {"food": 0.5, "culture": 0.3, "relax": 0.15, "adventure": 0.03, "nightlife": 0.02}, budget=300),
        Person("p2", "Bob", {"food": 0.45, "culture": 0.35, "relax": 0.15, "adventure": 0.03, "nightlife": 0.02}, budget=280),
        Person("p3", "Carla", {"food": 0.5, "culture": 0.25, "relax": 0.2, "adventure": 0.03, "nightlife": 0.02}, budget=350),
        Person("p4", "Dev", {"food": 0.4, "culture": 0.35, "relax": 0.2, "adventure": 0.03, "nightlife": 0.02}, budget=320),
    ]
    result = run(people, places, make_config())
    print(format_report(result, people, places))


if __name__ == "__main__":
    print("\n########## SCENARIO 1: DIVERGENT PREFERENCES (expect split) ##########\n")
    scenario_divergent()
    print("\n\n########## SCENARIO 2: ALIGNED PREFERENCES (expect shared) ##########\n")
    scenario_aligned()
