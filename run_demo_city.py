"""
Generic trip planner demo — runs the full split-decision pipeline on any
city JSON produced by scrape_city.py.

Usage:
  python run_demo_city.py data/goa_places.json
  python run_demo_city.py data/jaipur_places.json --days 3 --budget 5000 --currency "₹"

Two scenarios are run automatically:
  1. Divergent group (adventure pair + culture/food pair)  → should recommend split
  2. Aligned group (everyone food/relax leaning)           → should keep shared plan
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.real_data import load_places_from_json
from src.models import Person, TripConfig
from src.pipeline import run, format_report


def make_people(budget: float):
    """Two standard test scenarios — divergent vs aligned preferences."""
    divergent = [
        Person("p1", "Alex",   {"adventure": 0.75, "relax": 0.15, "culture": 0.05, "food": 0.03, "nightlife": 0.02}, budget=budget),
        Person("p2", "Sam",    {"adventure": 0.70, "relax": 0.20, "culture": 0.05, "food": 0.03, "nightlife": 0.02}, budget=budget * 0.9),
        Person("p3", "Jordan", {"culture":   0.65, "food":  0.20, "relax": 0.10, "adventure": 0.03, "nightlife": 0.02}, budget=budget * 1.1),
        Person("p4", "Taylor", {"culture":   0.60, "food":  0.25, "relax": 0.10, "adventure": 0.03, "nightlife": 0.02}, budget=budget),
    ]
    aligned = [
        Person("p1", "Alice",  {"food": 0.50, "culture": 0.30, "relax": 0.15, "adventure": 0.03, "nightlife": 0.02}, budget=budget),
        Person("p2", "Ben",    {"food": 0.45, "culture": 0.35, "relax": 0.15, "adventure": 0.03, "nightlife": 0.02}, budget=budget * 0.9),
        Person("p3", "Cara",   {"food": 0.50, "culture": 0.25, "relax": 0.20, "adventure": 0.03, "nightlife": 0.02}, budget=budget * 1.1),
        Person("p4", "Dan",    {"food": 0.40, "culture": 0.35, "relax": 0.20, "adventure": 0.03, "nightlife": 0.02}, budget=budget),
    ]
    return divergent, aligned


def main():
    parser = argparse.ArgumentParser(
        description="Run the group trip planner on a scraped city JSON."
    )
    parser.add_argument("json_path", type=Path,
                        help="Path to a city places JSON (from scrape_city.py)")
    parser.add_argument("--days", type=int, default=2,
                        help="Number of trip days (default: 2)")
    parser.add_argument("--hours", type=float, default=8.0,
                        help="Itinerary hours per day (default: 8.0)")
    parser.add_argument("--budget", type=float, default=2000.0,
                        help="Budget per person in local currency (default: 2000)")
    parser.add_argument("--currency", default="$",
                        help="Currency symbol for display (default: $)")
    args = parser.parse_args()

    places = load_places_from_json(args.json_path)
    print(f"Loaded {len(places)} places from {args.json_path}")
    print(f"Sample: {', '.join(p.name for p in places[:5])}, ...")
    print()

    config = TripConfig(num_days=args.days, hours_per_day=args.hours)
    divergent, aligned = make_people(args.budget)

    print("=" * 70)
    print("SCENARIO 1: DIVERGENT PREFERENCES (adventure vs culture/food)")
    print("=" * 70)
    result = run(divergent, places, config)
    print(format_report(result, divergent, places, currency=args.currency))

    print("\n\n")
    print("=" * 70)
    print("SCENARIO 2: ALIGNED PREFERENCES (food + culture leaning group)")
    print("=" * 70)
    result = run(aligned, places, config)
    print(format_report(result, aligned, places, currency=args.currency))


if __name__ == "__main__":
    main()
