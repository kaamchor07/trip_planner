"""
Classifies a raw scraped place into the fixed 5-dim preference taxonomy (see
LOGIC.md §2 for why this is soft/multi-label rather than one-hot).

Two paths:
  - tag_place_llm(): real path, calls Claude via the Anthropic API, requires
    ANTHROPIC_API_KEY. Not exercised without that key.
  - tag_place_rule_based(): the default path used everywhere in demos/tests.
    First checks _OSM_TAG_TAXONOMY for a direct OSM-category match (very
    accurate for Overpass-sourced data), then falls back to keyword scanning.
    Also doubles as a sanity baseline to compare LLM tags against in a real
    deployment.
"""
import json
from .models import TAXONOMY

_SYSTEM_PROMPT = f"""You are classifying tourist attractions into a fixed taxonomy
for a trip-planning app. Taxonomy dimensions: {TAXONOMY}.

Given a place's name, description, and source category, output ONLY a JSON object
mapping each taxonomy dimension to a weight in [0,1], summing to 1.0. A place can
score on multiple dimensions (e.g. a historic food market might be
{{"culture": 0.5, "food": 0.4, "relax": 0.1, "adventure": 0.0, "nightlife": 0.0}}).
Output nothing but the JSON object."""

# Direct OSM tag → taxonomy weights.  Used as the primary path for
# Overpass-sourced places where category_raw is a clean OSM value.
# Values are (relax, adventure, culture, food, nightlife) expressed as a
# weight dict summing to 1.
_OSM_TAG_TAXONOMY = {
    "museum":              {"culture": 0.80, "relax": 0.10, "food": 0.05, "adventure": 0.03, "nightlife": 0.02},
    "gallery":             {"culture": 0.85, "relax": 0.10, "food": 0.03, "adventure": 0.01, "nightlife": 0.01},
    "artwork":             {"culture": 0.80, "relax": 0.12, "adventure": 0.03, "food": 0.03, "nightlife": 0.02},
    "attraction":          {"culture": 0.35, "adventure": 0.30, "relax": 0.25, "food": 0.05, "nightlife": 0.05},
    "viewpoint":           {"relax": 0.50, "adventure": 0.30, "culture": 0.15, "food": 0.03, "nightlife": 0.02},
    "theme_park":          {"adventure": 0.80, "relax": 0.10, "food": 0.05, "culture": 0.03, "nightlife": 0.02},
    "zoo":                 {"culture": 0.40, "adventure": 0.35, "relax": 0.15, "food": 0.05, "nightlife": 0.05},
    "aquarium":            {"culture": 0.50, "adventure": 0.25, "relax": 0.20, "food": 0.03, "nightlife": 0.02},
    "park":                {"relax": 0.55, "adventure": 0.25, "culture": 0.10, "food": 0.05, "nightlife": 0.05},
    "nature_reserve":      {"adventure": 0.60, "relax": 0.30, "culture": 0.05, "food": 0.03, "nightlife": 0.02},
    "garden":              {"relax": 0.70, "culture": 0.15, "adventure": 0.10, "food": 0.03, "nightlife": 0.02},
    "beach":               {"relax": 0.65, "adventure": 0.25, "culture": 0.03, "food": 0.05, "nightlife": 0.02},
    "beach_resort":        {"relax": 0.60, "adventure": 0.20, "food": 0.10, "nightlife": 0.05, "culture": 0.05},
    "restaurant":          {"food": 0.80, "culture": 0.10, "relax": 0.05, "nightlife": 0.03, "adventure": 0.02},
    "cafe":                {"food": 0.70, "relax": 0.20, "culture": 0.05, "nightlife": 0.03, "adventure": 0.02},
    "food_court":          {"food": 0.80, "relax": 0.10, "culture": 0.05, "nightlife": 0.03, "adventure": 0.02},
    "marketplace":         {"food": 0.60, "culture": 0.25, "relax": 0.10, "adventure": 0.03, "nightlife": 0.02},
    "castle":              {"culture": 0.85, "adventure": 0.08, "relax": 0.05, "food": 0.01, "nightlife": 0.01},
    "fort":                {"culture": 0.80, "adventure": 0.12, "relax": 0.05, "food": 0.02, "nightlife": 0.01},
    "ruins":               {"culture": 0.80, "adventure": 0.12, "relax": 0.05, "food": 0.02, "nightlife": 0.01},
    "archaeological_site": {"culture": 0.85, "adventure": 0.08, "relax": 0.05, "food": 0.01, "nightlife": 0.01},
    "memorial":            {"culture": 0.80, "relax": 0.15, "adventure": 0.03, "food": 0.01, "nightlife": 0.01},
    "monument":            {"culture": 0.80, "relax": 0.12, "adventure": 0.05, "food": 0.02, "nightlife": 0.01},
    "historic":            {"culture": 0.80, "relax": 0.10, "adventure": 0.05, "food": 0.03, "nightlife": 0.02},
    "peak":                {"adventure": 0.80, "relax": 0.15, "culture": 0.03, "food": 0.01, "nightlife": 0.01},
    "waterfall":           {"adventure": 0.60, "relax": 0.30, "culture": 0.05, "food": 0.03, "nightlife": 0.02},
    "cave_entrance":       {"adventure": 0.75, "culture": 0.15, "relax": 0.07, "food": 0.02, "nightlife": 0.01},
    "hot_spring":          {"relax": 0.70, "adventure": 0.15, "culture": 0.08, "food": 0.05, "nightlife": 0.02},
    "spa":                 {"relax": 0.85, "food": 0.05, "culture": 0.04, "adventure": 0.03, "nightlife": 0.03},
    "botanical_garden":    {"relax": 0.60, "culture": 0.20, "adventure": 0.10, "food": 0.05, "nightlife": 0.05},
    "hindu_temple":        {"culture": 0.80, "relax": 0.15, "adventure": 0.03, "food": 0.01, "nightlife": 0.01},
    "church":              {"culture": 0.80, "relax": 0.15, "adventure": 0.02, "food": 0.02, "nightlife": 0.01},
    "mosque":              {"culture": 0.80, "relax": 0.15, "adventure": 0.02, "food": 0.02, "nightlife": 0.01},
    "temple":              {"culture": 0.80, "relax": 0.15, "adventure": 0.03, "food": 0.01, "nightlife": 0.01},
}

_KEYWORD_RULES = {
    "relax": ["spa", "beach", "park", "garden", "wellness", "resort", "lounge", "lake",
               "botanical", "hot spring"],
    "adventure": ["hike", "hiking", "trail", "climb", "adventure", "zipline", "kayak",
                   "surf", "raft", "bike", "outdoor", "trek", "peak", "summit", "waterfall",
                   "cave", "boat"],
    "culture": ["museum", "historic", "temple", "cathedral", "gallery", "monument",
                 "heritage", "landmark", "church", "palace", "ruins", "fort", "castle",
                 "memorial", "mosque", "shrine", "archaeological"],
    "food": ["restaurant", "market", "food", "dining", "cafe", "cuisine", "bakery",
              "brewery", "tea", "coffee", "bistro"],
    "nightlife": ["bar", "club", "nightlife", "pub", "lounge", "rooftop", "dj"],
}


def tag_place_llm(name: str, description: str, category_raw: str, api_key: str = None) -> dict:
    """Real path -- calls Claude to classify. Requires anthropic SDK + ANTHROPIC_API_KEY."""
    import os
    import anthropic
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("No ANTHROPIC_API_KEY configured for LLM tagging.")
    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=200,
        system=_SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"Name: {name}\nDescription: {description}\nSource category: {category_raw}",
        }],
    )
    text = msg.content[0].text.strip()
    tags = json.loads(text)
    total = sum(tags.get(t, 0.0) for t in TAXONOMY)
    if total <= 0:
        raise ValueError(f"LLM returned all-zero tags for '{name}'")
    return {t: tags.get(t, 0.0) / total for t in TAXONOMY}


def tag_place_rule_based(name: str, description: str, category_raw: str) -> dict:
    """
    Two-stage tagger (no external calls, deterministic):
      1. Direct OSM-tag lookup via _OSM_TAG_TAXONOMY — very accurate for
         Overpass-sourced data where category_raw is a clean OSM value.
      2. Keyword scan of name+description+category as a fallback.
    """
    # Stage 1: direct OSM tag match (normalise separators first)
    key = category_raw.lower().replace("-", "_").replace(" ", "_")
    if key in _OSM_TAG_TAXONOMY:
        raw = _OSM_TAG_TAXONOMY[key]
        # Normalise so weights sum to exactly 1.0 (they should, but be defensive)
        total = sum(raw.get(t, 0.0) for t in TAXONOMY)
        return {t: raw.get(t, 0.0) / total for t in TAXONOMY}

    # Stage 2: keyword scan over combined text
    text = f"{name} {description} {category_raw}".lower()
    scores = {t: 0.0 for t in TAXONOMY}
    for dim, keywords in _KEYWORD_RULES.items():
        for kw in keywords:
            if kw in text:
                scores[dim] += 1.0
    total = sum(scores.values())
    if total == 0:
        # no keyword hit — mild "relax" lean, since generic "attraction" listings
        # skew that way in practice
        return {**{t: 0.05 for t in TAXONOMY if t != "relax"}, "relax": 0.80}
    return {t: v / total for t, v in scores.items()}
