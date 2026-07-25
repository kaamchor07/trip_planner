"""
Scrape real place data for any city using 100% free APIs — no credit card, no API keys.

Sources used:
  Overpass API (OpenStreetMap) — place list + coordinates
  Wikipedia REST API           — one-sentence descriptions + thumbnail photos

Usage:
  python scrape_city.py "Goa"
  python scrape_city.py "Jaipur" --max 80 --out data/jaipur_places.json
  python scrape_city.py "Paris"  --no-photos

Output: a JSON file in data/ that can be loaded by src/real_data.load_places_from_json()
and fed to the pipeline exactly like data/ooty_places_real.json.
"""
import sys
import json
import time
import argparse
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.scraper import fetch_from_overpass, fetch_wikimedia_data
from src.tagger import tag_place_rule_based

# ---------------------------------------------------------------------------
# Cost scaling: Overpass gives us USD-bucket estimates (0/5/8/10/15/20/25).
# You can scale to local currency here — e.g. 1 USD ≈ 83 INR for India.
# Set to 1.0 to keep the raw USD buckets.
# ---------------------------------------------------------------------------
CURRENCY_SCALES = {
    "india":   83,   # INR
    "default": 1,    # keep USD
}


def slugify(text: str) -> str:
    """Turn a place name into a safe ID string."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")[:50]


def scrape(city: str, max_results: int = 60, fetch_photos: bool = True,
           currency_scale: float = 1.0, out_path: Path = None) -> list:
    """
    Full pipeline: Overpass pull → tag → Wikipedia description/photo → save JSON.
    Returns the list of place dicts written to disk.
    """
    print(f"\n[*] Geocoding '{city}' via Nominatim...")
    raw_places = fetch_from_overpass(city, max_results=max_results)
    if not raw_places:
        print("[!] Overpass returned 0 results. Try a different city spelling.")
        return []
    print(f"[OK] {len(raw_places)} unique named POIs fetched from OpenStreetMap\n")

    places = []
    for i, raw in enumerate(raw_places, 1):
        name         = raw["name"]
        category_raw = raw["category_raw"]
        osm_desc     = raw.get("description", "")
        lat, lon     = raw["lat"], raw["lon"]
        dur          = raw["est_duration_hours"]
        cost         = round(raw["cost_per_person"] * currency_scale, 2)

        # --- taxonomy tags (rule-based, OSM-tag-aware) ---
        tags = tag_place_rule_based(name, osm_desc, category_raw)

        # --- Wikipedia description + photo (optional but recommended) ---
        description = osm_desc
        photo_url   = ""
        if fetch_photos or not description:
            print(f"  [{i:02d}/{len(raw_places)}] Wikipedia lookup: {name!r}...")
            wiki = fetch_wikimedia_data(name, city)
            if not description and wiki["description"]:
                description = wiki["description"]
            photo_url = wiki["photo_url"]
            time.sleep(0.5)   # Wikipedia asks for ≤200 req/s per agent — well within limits

        # Final fallback description
        if not description:
            description = f"A {category_raw.replace('_', ' ')} in {city}."

        places.append({
            "id":                f"{slugify(city)}_{slugify(name)}",
            "name":              name,
            "description":       description,
            "lat":               lat,
            "lon":               lon,
            "category_raw":      category_raw,
            "tags":              tags,
            "est_duration_hours": dur,
            "cost_per_person":   cost,
            "rating":            raw.get("rating", 4.0),
            "photo_url":         photo_url,
            "source":            raw.get("source", "openstreetmap"),
        })

    # --- write JSON cache ---
    if out_path is None:
        data_dir = Path(__file__).parent / "data"
        data_dir.mkdir(exist_ok=True)
        out_path = data_dir / f"{slugify(city)}_places.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(places, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Saved {len(places)} places -> {out_path}")
    return places


def print_summary(places: list, currency_symbol: str = "$"):
    """Print a quick human-readable summary of what was scraped."""
    if not places:
        return
    print("\n--- Sample places ---")
    for p in places[:8]:
        tags_str = ", ".join(
            f"{k}:{v:.2f}" for k, v in sorted(p["tags"].items(), key=lambda x: -x[1])
            if v > 0.05
        )
        photo_flag = "[P]" if p.get("photo_url") else "   "
        print(f"  {photo_flag} {p['name']!r:35s}  [{p['category_raw']!s:18s}]"
              f"  {tags_str}")
    if len(places) > 8:
        print(f"  ... and {len(places) - 8} more")

    # Category breakdown
    from collections import Counter
    cats = Counter(p["category_raw"] for p in places)
    print("\n--- Category breakdown ---")
    for cat, n in cats.most_common():
        print(f"  {cat:30s} {n}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Scrape tourist POI data for a city using free APIs (OSM + Wikipedia)."
    )
    parser.add_argument("city", help="City name, e.g. 'Goa' or 'Paris'")
    parser.add_argument("--max", type=int, default=60, dest="max_results",
                        help="Max number of places to fetch (default: 60)")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output JSON path (default: data/<city>_places.json)")
    parser.add_argument("--no-photos", action="store_true",
                        help="Skip Wikipedia photo/description fetching (faster, offline-friendly)")
    parser.add_argument("--currency-scale", type=float, default=1.0,
                        help="Multiply raw USD cost estimates by this factor "
                             "(e.g. 83 to convert to INR). Default: 1.0")
    parser.add_argument("--currency-symbol", default="$",
                        help="Symbol used in the summary printout (default: $)")
    args = parser.parse_args()

    places = scrape(
        city=args.city,
        max_results=args.max_results,
        fetch_photos=not args.no_photos,
        currency_scale=args.currency_scale,
        out_path=args.out,
    )
    print_summary(places, currency_symbol=args.currency_symbol)

    out_path = args.out or Path("data") / f"{slugify(args.city)}_places.json"
    print(f"\n[>] Next step -- run the trip planner on these places:")
    print(f"    python run_demo_city.py {out_path}")


if __name__ == "__main__":
    main()
