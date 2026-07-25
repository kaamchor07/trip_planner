# Smart Group Trip Planner

A backend system that takes a group of people with different travel preferences
and figures out the best itinerary for them — and whether they should even stick
together or split into subgroups.

Built as an SDE portfolio project. Every design decision has a named tradeoff.
**No paid APIs required** — runs entirely on free, keyless data sources.

---

## What it does

1. **Scrapes real places** for any city using OpenStreetMap + Wikipedia (free, no credit card)
2. **Tags each place** across 5 preference dimensions: `relax | adventure | culture | food | nightlife`
3. **Scores every (person, place) pair** using a weighted dot product + quality multiplier
4. **Solves a joint ILP** (integer linear program) to select the best places for each day,
   subject to time, budget, must-see, and must-skip constraints
5. **Decides split vs. shared** using a Rawlsian fairness metric — not just "does the average go up",
   but "does the worst-off person's outcome improve?"

```
Nominatim  →  Overpass  →  Wikipedia          (free data ingestion)
       ↓
  Two-stage tagger (OSM lookup + keyword)
       ↓
  PuLP/CBC ILP solver  (0/1 knapsack, joint over all days)
       ↓
  Split decision  (egalitarian + utilitarian metrics, Rawlsian rule)
       ↓
  Printed itinerary report
```

---

## Quick start

```bash
# Install dependencies (only PuLP and requests — no heavy ML libs)
pip install -r requirements.txt

# Scrape a city (free, no API key needed)
python scrape_city.py "Goa" --max 60 --currency-scale 83 --currency-symbol Rs

# Run the trip planner on the scraped data
python run_demo_city.py data/goa_places.json --days 3 --budget 5000 --currency Rs

# Or use the included Ooty dataset (no network needed)
python run_demo_ooty.py

# Or use fully synthetic data (no network, no files needed)
python run_demo.py

# Run all tests
pip install pytest
python -m pytest tests/ -q
```

---

## Example output

```
======================================================================
GROUP TRIP PLAN
======================================================================

Recommendation: SPLIT into two subgroups

Reasoning:
  - Splitting improves the worst-off person's satisfaction by 0.18
    (after a 0.05 coordination-cost penalty), clearing the 0.10 threshold,
    while the group average only drops -0.06 (within 0.03 tolerance).

Shared-plan metrics: utilitarian(mean)=0.887  egalitarian(min)=0.771
Split-plan metrics:  utilitarian(mean)=1.000  egalitarian(min)=1.000

--- Subgroup 1: Alex, Sam ---
  Day 1:  Arboretum (park, 1.5h)  |  Deer Park (attraction, 2.0h)
  Day 2:  Doddabetta Viewpoint    |  Doddabetta Peak (4.0h)

--- Subgroup 2: Jordan, Taylor ---
  Day 1:  Arboretum (park, 1.5h)  |  Wax Museum (2.0h)  |  Government Museum (2.0h)
  Day 2:  Doddabetta Viewpoint    |  Doddabetta Peak (4.0h)

Per-person satisfaction under split plan:
  Alex: 1.00  |  Sam: 1.00  |  Jordan: 1.00  |  Taylor: 1.00
```

---

## Architecture

### Data ingestion (no paid APIs)

| Source | What we get | Cost |
|---|---|---|
| **Nominatim** (OpenStreetMap) | City bounding box from city name | Free |
| **Overpass API** (OpenStreetMap) | Tourist POIs inside the bounding box | Free |
| **Wikipedia REST API** | One-sentence descriptions + thumbnail photos | Free |

```bash
# India cities: scale costs from USD buckets to INR
python scrape_city.py "Jaipur" --max 80 --currency-scale 83 --currency-symbol Rs

# International
python scrape_city.py "Paris" --max 60 --currency-symbol "$"
python scrape_city.py "Tokyo" --max 60 --currency-scale 150 --currency-symbol "¥"
```

### Taxonomy tagging

Each place is tagged across 5 soft dimensions (weights sum to 1.0):

```
relax | adventure | culture | food | nightlife
```

**Why soft, not one-hot?** A food market inside a heritage building is
`{food: 0.6, culture: 0.3, relax: 0.1}`. One-hot labelling as "food" means a
culture-lover scores it zero — losing real signal.

Two-stage rule-based tagger (no LLM needed):
1. **OSM-tag direct lookup** — 40+ hand-tuned weight vectors for clean OSM categories
   (`museum`, `viewpoint`, `peak`, `cafe`, etc.)
2. **Keyword scan fallback** — for unusual categories not in the dict

Optional LLM path exists (`tag_place_llm()` in `src/tagger.py`) using Claude via
the Anthropic API, but not required.

### Scoring

```
score(person P, place S) = (0.6 + 0.08 × S.rating) × Σ_dim(P.pref_weights[dim] × S.tags[dim])
```

The rating multiplier ranges from ×0.60 (0-star) to ×1.0 (5-star) — quality
nudges the score without dominating preference fit.

- **Must-see** places: score boosted by 1000 (large constant → ILP always includes them)
- **Must-skip** places: hard equality constraint `x=0` (not just a low score — a low
  score could still be picked if nothing else fits)

### Solver: joint ILP over all (place, day) pairs

Decision variable: `x[place, day] ∈ {0, 1}`

**Objective** (maximise):
```
Σ_{place, day}  x[place, day] × (group_score[place] − penalty_per_km × dist(place, day_centroid))
```

The geo-coherence penalty softly prefers days where places cluster geographically
(k-means on lat/lon → day centroids). Places can still be assigned to any day if
the score benefit outweighs the penalty.

**Constraints:**
- Each place appears at most once across the whole trip
- Per-day: `Σ_place x[place,day] × (duration + 0.4h overhead) ≤ hours_per_day`
- Budget: `Σ_{place,day} x[place,day] × cost ≤ min(person.budget for person in group)`
- Must-see forced in (hard equality)
- Must-skip forced out (hard equality)

Solved with **PuLP + CBC** — open source, ships with PuLP, no commercial license.
Solves optimally in <1 second at 60 places × 4 days = 240 binary variables.

**Why a joint ILP, not greedy day-by-day?** A greedy pass could burn a high-value
place on Day 1 that would've been a better fit for Day 2's budget or zone. The
joint solve finds the globally optimal assignment.

### Split decision: Rawlsian fairness

The key insight: maximising the group **average** satisfaction can hide someone
being sacrificed. The decision uses an **egalitarian** (min-satisfaction) metric as
the primary criterion.

**Step-by-step:**
1. Solve the shared plan → get `achieved_score[person]` for everyone
2. Solve each person's **solo-optimal** plan → get `solo_max[person]` (normalisation baseline)
3. Compute `satisfaction[person] = achieved_score / solo_max` (now in [0,1], comparable)
4. Compute `utilitarian = mean(satisfaction)` and `egalitarian = min(satisfaction)`
5. If group ≥ 4: cluster people k=2 by preference vectors (same k-means, now on 5-dim weights)
6. Solve each subgroup independently → compute satisfaction under the split plan
7. Apply a coordination-cost penalty (`split_penalty = 0.05`) — splitting has real logistical costs
8. Decision rule:
   ```
   recommend_split = (
       hard_conflict_detected
       OR (
           (egalitarian_split − penalty) > egalitarian_shared + 0.10   # worst-off improves
           AND
           (utilitarian_split − penalty) ≥ utilitarian_shared − 0.03   # average doesn't collapse
       )
   )
   ```

The 0.10 threshold and 0.03 tolerance are named constants in `TripConfig` —
not magic numbers buried in an `if` statement.

---

## Project structure

```
trip_planner/
├── scrape_city.py          CLI: scrape any city → data/<city>_places.json
├── run_demo.py             Demo: fully synthetic data, no network needed
├── run_demo_ooty.py        Demo: 24 hand-curated real Ooty places
├── run_demo_city.py        Demo: any city JSON from scrape_city.py
├── requirements.txt
├── LOGIC.md                Full architecture + interview-prep reference
├── data/
│   └── ooty_places_real.json     24 hand-curated Ooty places (reference)
│   └── <city>_places.json        auto-generated by scrape_city.py
└── src/
    ├── models.py           Place, Person, TripConfig dataclasses
    ├── scraper.py          Nominatim + Overpass + Wikipedia (free scraping)
    ├── tagger.py           Two-stage rule-based tagger
    ├── real_data.py        JSON → Place loader
    ├── mock_data.py        Synthetic place generator (offline dev/tests)
    ├── scorer.py           Scoring functions + conflict detection
    ├── geo.py              haversine_km + from-scratch k-means
    ├── solver.py           Joint ILP → ItineraryResult
    ├── split_decision.py   7-step decide() → SplitDecisionResult
    └── pipeline.py         Orchestration + report formatting
```

---

## Design decisions worth calling out

| Decision | Rationale |
|---|---|
| **Free scraping stack** | No credit card needed; Overpass + Nominatim + Wikipedia cover 90% of tourist destinations worldwide |
| **Soft taxonomy tags** (multi-label, sums to 1) | One-hot loses real signal for mixed-character places |
| **Joint ILP** (not greedy day-by-day) | Globally optimal across days; greedy can strand places on wrong days |
| **Egalitarian split criterion** | Prevents "average goes up while one person gets sacrificed" outcomes |
| **k-means from scratch** | 30 lines, explainable on a whiteboard, reused for both geo and preference clustering |
| **Named constants for all thresholds** | Every tunable assumption (`split_penalty`, `min_improvement`, `tolerance`) lives in `TripConfig` |
| **Finite must-skip penalty + hard constraint** | PuLP can't multiply LP variables by ∞; the constraint does the real exclusion, the finite score is a backstop |

---

## Intentional simplifications

- **Travel time**: flat `0.4h` per-hop overhead, not real routing. Full TSP-ILP is NP-hard and overkill at this scale.
- **Split into k=2 only**: k>2 via elbow-method k-means is straightforward future work.
- **Budget**: uses the tightest member's total budget (fairness choice — the shared itinerary must be affordable for everyone).
- **No real-time pricing**: cost estimates come from OSM heuristics (free vs. paid tier), not live booking APIs.

---

## Tests

```bash
python -m pytest tests/test_pipeline.py -v
```

15 tests covering:
- Split vs. shared on divergent/aligned preference groups
- Hard must-see/must-skip conflict detection + forced split
- Min-group-size floor (groups < 4 never split)
- Must-see/must-skip constraint enforcement in the ILP
- Budget and time constraint binding
- k-means separation on well-separated preference vectors
- Tagger output normalisation
- Preference weight normalisation

---

## Dependencies

```
PuLP==3.3.2    # ILP solver (includes CBC, open source, no license needed)
requests       # HTTP calls for the scraping pipeline
```

No NumPy, no scikit-learn, no pandas. Pure Python stdlib + PuLP.

---

## Possible extensions

- FastAPI / HTTP layer to expose the planner as an API
- Streamlit frontend for interactive group input
- LLM tagging path (already written in `tagger.py`, needs `ANTHROPIC_API_KEY`)
- k > 2 subgroup splits using elbow method
- Per-person, per-day budget tracking for split subgroups
- Real travel-time matrix via OSRM (free, self-hostable routing engine)
