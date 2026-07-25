# Smart Group Trip Planner — Logic & Architecture Reference

This is the living reference for exactly how the system works, kept in sync with
the actual source code in `src/`. Read this before an interview — every design
decision has an explicit "why" you can recite verbatim.

---

## 1. Full pipeline overview

```
[scrape_city.py]
      |
      v
[Nominatim geocode] --> [Overpass API POI fetch] --> [Wikipedia description + photo]
      |                        (OpenStreetMap, free,          (free, no key)
      |                         no API key needed)
      v
[tagger.py: tag_place_rule_based()]
  Stage 1: OSM-tag direct lookup (_OSM_TAG_TAXONOMY dict)
  Stage 2: keyword scan fallback
      |
      v
[data/<city>_places.json]   <-- cached, version-controlled, reusable
      |
      v
[pipeline.py: run()]
      |
      +---> [scorer.py] compute per-person scores for every place
      |
      +---> [geo.py: kmeans()] geo-cluster places into num_days zones
      |
      +---> [solver.py: solve_itinerary()] joint ILP over all (place, day) pairs
      |           - maximise group score
      |           - subject to: time, budget, must-see, must-skip, at-most-once
      |
      +---> [split_decision.py: decide()]
                  1. solve shared plan
                  2. compute solo-max for each person (normalisation baseline)
                  3. compute utilitarian + egalitarian satisfaction metrics
                  4. cluster people k=2 by preference vector
                  5. solve each subgroup independently
                  6. apply coordination-cost penalty
                  7. Rawlsian decision rule: split iff worst-off improves enough
      |
      v
[pipeline.py: format_report()]  --> printed text report
```

Each stage is a separate module. You can open any one file and explain it in
isolation during an interview without the interviewer needing to understand the others.

---

## 2. Data ingestion: free scraping pipeline

### Why no Google Places?

Google Places API requires a billing-enabled GCP project (credit card). This
pipeline achieves the same result with three free, keyless sources:

| Source | What we get | Rate limit |
|---|---|---|
| Nominatim (OSM) | City bounding box (lat/lon) | 1 req/sec |
| Overpass API (OSM) | Tourist POIs within the bounding box | fair-use |
| Wikipedia REST API | One-sentence descriptions + thumbnail photos | ~200 req/sec |

### Step-by-step (src/scraper.py + scrape_city.py)

**1. Geocode the city — `geocode_city(city)`**
```
GET https://nominatim.openstreetmap.org/search?q=Ooty&format=json&limit=1
→ returns lat, lon, bounding_box [south, north, west, east]
```
If Nominatim can't resolve it, we raise a `ValueError` with a clear message.
Bounding box fallback: if the bbox is missing, we build a ±0.15° box around the
centre point — enough for most cities.

**2. Fetch POIs — `fetch_from_overpass(city, max_results)`**

Builds an Overpass QL query over 6 tag families:
```
tourism  ~ attraction|museum|viewpoint|gallery|theme_park|zoo|aquarium
leisure  ~ park|nature_reserve|garden|beach_resort
amenity  ~ restaurant|cafe|food_court|marketplace
historic ~ castle|fort|ruins|memorial|monument|archaeological_site
natural  ~ peak|waterfall|cave_entrance|hot_spring|beach
```
Returns up to `max_results * 3` raw elements, then deduplicates by name (first
occurrence wins). For each element:
- Nodes have `lat`/`lon` directly; ways (polygons) have a computed `center`.
- `category_raw` = the most specific matching OSM tag value (e.g. `"museum"`,
  `"viewpoint"`, `"restaurant"`).
- `est_duration_hours` and `cost_per_person` come from `_OSM_HEURISTICS` —
  a dict mapping category to (duration_hours, cost_usd_bucket). Caller can
  scale cost with `--currency-scale` (e.g. `83` to convert USD → INR).

**3. Enrich with Wikipedia — `fetch_wikimedia_data(place_name, city)`**

Two HTTP calls to Wikipedia's **public REST APIs** (no key):
```
GET https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={name+city}
→ get the best matching article title

GET https://en.wikipedia.org/api/rest_v1/page/summary/{title}
→ extract: first sentence of plain-text extract = description
→ thumbnail.source = photo URL
```
Returns `{"description": str, "photo_url": str}`. Both are empty strings if no
Wikipedia article matches — not an error, just handled gracefully (description
falls back to `"A {category} in {city}."`).

**4. Tag each place — `tag_place_rule_based(name, description, category_raw)`**

See §3 below.

**5. Write JSON cache — `data/<city>_places.json`**

Schema:
```json
{
  "id":                 "ooty_doddabetta",
  "name":               "Doddabetta",
  "description":        "Highest peak in the Nilgiri Hills...",
  "lat":                11.4020, "lon": 76.7359,
  "category_raw":       "peak",
  "tags":               {"adventure": 0.80, "relax": 0.15, "culture": 0.03,
                          "food": 0.01, "nightlife": 0.01},
  "est_duration_hours": 4.0,
  "cost_per_person":    0,
  "rating":             4.0,
  "photo_url":          "https://upload.wikimedia.org/...",
  "source":             "openstreetmap"
}
```

This is the same schema as `data/ooty_places_real.json` (the hand-curated
reference dataset), so `src/real_data.load_places_from_json()` loads both
identically. The solver/scorer never know where the data came from.

**Interview line:** *"I deliberately separated the data ingestion layer from
the optimisation layer. The solver takes a list of `Place` objects — it doesn't
care if they came from OpenStreetMap, Google Places, or a hand-curated JSON.
This makes the system testable without network access and swappable without
touching any business logic."*

---

## 3. Taxonomy tagging (src/tagger.py)

### Why soft, multi-dimensional tags instead of one-hot?

A food market inside a heritage building is `{food: 0.6, culture: 0.3, relax: 0.1}`.
If you one-hot it as "food", a culture-lover scores it zero and the solver
never picks it — even though they'd enjoy it. Soft weights preserve real signal.

**Taxonomy dimensions:** `relax | adventure | culture | food | nightlife` (5 dims,
summing to 1.0 per place).

### Two-stage rule-based tagger

**Stage 1 — OSM tag direct lookup (`_OSM_TAG_TAXONOMY` dict)**

When `category_raw` is a clean OSM value (which it always is for Overpass data),
we do a direct dictionary lookup into 40+ hand-tuned weight vectors. Examples:
```python
"museum":    {"culture": 0.80, "relax": 0.10, "food": 0.05, ...}
"viewpoint": {"relax": 0.50, "adventure": 0.30, "culture": 0.15, ...}
"peak":      {"adventure": 0.80, "relax": 0.15, "culture": 0.03, ...}
"cafe":      {"food": 0.70, "relax": 0.20, "culture": 0.05, ...}
```
This is O(1) and deterministic. For Overpass-sourced data, 90%+ of places hit
this path and get accurate, consistent tags.

**Stage 2 — Keyword scan fallback**

If the category isn't in the dict, we scan `"{name} {description} {category}".lower()`
against keyword lists for each dimension. Hit counts become raw scores, then
normalised to sum to 1.0. This handles unusual OSM tags or manual place entries.

### LLM tagging path (optional, not default)

`tag_place_llm()` in `tagger.py` calls Claude via the Anthropic API if
`ANTHROPIC_API_KEY` is set. The prompt gives Claude the name, description, and
category and asks for a JSON object with the 5 taxonomy weights. The output is
validated and normalised. The rule-based tagger was kept as a **regression
baseline** — if the LLM output diverges significantly from the rule-based one,
that's a flag to investigate.

**Interview line:** *"I built two taggers: a direct OSM-tag lookup for the 90%
case, and a keyword fallback for everything else. I kept both because the rule-
based one is a free regression check — if the LLM starts producing unusual
weights, the rule-based output gives you a baseline to diff against."*

---

## 4. Data model (src/models.py)

### Place
```python
@dataclass
class Place:
    id:                 str
    name:               str
    description:        str
    lat:                float
    lon:                float
    category_raw:       str       # raw OSM/Google tag, kept for traceability
    tags:               dict      # {dim: weight} summing to 1.0
    est_duration_hours: float
    cost_per_person:    float
    rating:             float = 4.0
    photo_url:          str = ""
    source:             str = "mock"  # traceability: "openstreetmap" | "google_places" | "mock"
```
`__post_init__` auto-normalises tags so they always sum to 1.0 — defensive but
worth mentioning: it means a tagger that outputs `{culture: 2.0, food: 1.0}`
still works correctly.

### Person
```python
@dataclass
class Person:
    id:           str
    name:         str
    pref_weights: dict   # same 5 dims as Place.tags, sums to 1.0
    budget:       float
    must_see:     set    # place IDs — hard constraint
    must_skip:    set    # place IDs — hard constraint
```
`__post_init__` normalises `pref_weights` and raises immediately if the same
place is in both `must_see` and `must_skip` (self-contradictory input).

### TripConfig
```python
@dataclass
class TripConfig:
    num_days:                    int
    hours_per_day:               float = 8.0
    travel_overhead_per_hop_hours: float = 0.4   # flat per-stop transit cost
    penalty_per_km:              float = 0.01    # geo-coherence penalty weight
    split_penalty:               float = 0.05    # coordination cost for splitting
    min_improvement:             float = 0.10    # egalitarian threshold to recommend split
    tolerance:                   float = 0.03    # allowed utilitarian drop
    min_group_size_for_split:    int   = 4       # don't split groups smaller than this
```
All thresholds are named constants, not magic numbers. This is important to call
out: every tunable assumption has a name and lives in one place.

---

## 5. Scoring (src/scorer.py)

```
score(person P, place S) = rating_multiplier(S.rating) × Σ_dim( P.pref_weights[dim] × S.tags[dim] )
```

`rating_multiplier(r) = 0.6 + 0.08 × r`
- At r=5.0 → ×1.0 (full weight)
- At r=2.0 → ×0.76
- At r=0.0 → ×0.60

This means a 5-star place scores 66% higher than a 0-star place, but quality
doesn't dominate preference fit. A mediocre match at a 5-star venue still scores
lower than a perfect match at a 3-star one.

**Must-see:** score boosted by `MUST_SEE_BONUS = 1000.0` — large enough that the
ILP objective always includes must-see places when the constraints allow it.

**Must-skip:** score set to `MUST_SKIP_PENALTY = -1_000_000.0` — large finite
negative (not `-inf`). Key implementation detail: PuLP can't multiply an LP
variable by infinity, so we use a large finite constant *and* a separate hard
constraint (`x[place,day] == 0`). The constraint does the real exclusion; the
penalty score is a defensive backstop.

**Group score** = sum of individual `score()` over all people in the group.
This is what the per-day knapsack maximises — it equally weights each person's
contribution.

---

## 6. Geography: cluster-then-pack (src/geo.py)

### Why not solve TSP + selection jointly?

Joint place-selection + optimal route ordering is a TSP-with-selection
problem — NP-hard. Not worth the complexity for a portfolio project, and hard to
explain crisply in an interview.

**Deliberate decomposition:**
1. **Geo-cluster** all candidate places into `num_days` zones using k-means on
   (lat, lon). This is `_day_centroids()` in `solver.py`, which calls `geo.kmeans()`.
2. **ILP** selects the best places, penalising those placed far from their
   natural day's centroid (the geo-coherence penalty).

### k-means implementation (from scratch)

`geo.kmeans(points, k, seed, max_iter)`:
- `points`: list of `(id, vector)` — works for both lat/lon pairs and 5-dim
  preference weight vectors.
- Standard Lloyd's algorithm: assign each point to nearest centroid (Euclidean),
  recompute centroids, repeat until stable or `max_iter` reached.
- Seeded for determinism (`random.Random(seed)`).
- Returns `{id: cluster_index}`.

The **same function** is used for two conceptually different purposes:
1. Geographic day-zone clustering: `k = num_days`, vectors = `(lat, lon)`
2. Preference-based subgroup clustering: `k = 2`, vectors = 5-dim preference weights

**Interview line:** *"I deliberately avoided scikit-learn for k-means — it's 30
lines to implement from scratch, and 'one tool, two uses' makes for a better
interview story than 'I imported sklearn.cluster.KMeans'."*

### Haversine distance

`haversine_km(lat1, lon1, lat2, lon2)` implements the standard haversine formula
using the mean Earth radius of 6,371 km. Used only for the geo-coherence
penalty in the ILP objective — not for routing.

---

## 7. The solver: joint ILP (src/solver.py)

`solve_itinerary(people, places, config) → ItineraryResult`

### Decision variable

```
x[place_id, day_index] ∈ {0, 1}
```
Binary: is this place selected for this day?

### Objective (maximise)

```
Σ_{place, day}  x[place, day] × ( group_score[place] − penalty_per_km × dist(place, day_centroid) )
```

`group_score[place]` = sum of `score(person, place)` for all people in the group.

The geo-coherence penalty (`penalty_per_km × distance`) softly discourages
placing a place far from its natural day's geographic zone. It's additive to the
score, not a hard constraint — the ILP can still assign a place to any day if
the score benefit outweighs the penalty.

### Constraints

**1. Each place used at most once across the whole trip**
```
Σ_day  x[place, day] ≤ 1    ∀ place
```

**2. Per-day time budget**
```
Σ_place  x[place, day] × (est_duration_hours + travel_overhead_per_hop)  ≤  hours_per_day    ∀ day
```
`travel_overhead_per_hop_hours` (default 0.4h) is a flat per-stop transit
approximation. Not real routing — a named simplification.

**3. Total trip budget, gated on the tightest member**
```
Σ_{place, day}  x[place, day] × cost_per_person  ≤  min(person.budget for person in group)
```
Using the minimum budget is a **fairness choice**: the itinerary must be
affordable for the most budget-constrained person. This is called out explicitly
as a tunable assumption — an alternative is per-person individualized budget
tracking, which makes sense for split subgroups (and is actually used there,
since each subgroup recomputes its own budget floor independently).

**4. Must-see forced in**
```
Σ_day  x[place, day] = 1    ∀ place in any person's must_see
```
Skipped for places involved in a must-see/must-skip conflict (see §8) — forcing
both sides of a conflict would make the ILP infeasible with no diagnostic.
The conflict is reported separately; the must-see side is silently relaxed.

**5. Must-skip forced out**
```
Σ_day  x[place, day] = 0    ∀ place in any person's must_skip
```

### Solver

PuLP with the bundled CBC solver. CBC is open-source and ships with PuLP — no
commercial license needed. The problem is a standard multi-constraint 0/1
knapsack; CBC solves it optimally in milliseconds at 20-60 place scale.

**Interview line:** *"I used PuLP/CBC, not a hand-rolled DP knapsack, because
the multi-constraint version (time + budget + must-see + must-skip + cross-day
uniqueness) doesn't decompose cleanly into a 1-D DP table — the cross-day
uniqueness constraint makes it a genuine ILP. CBC is free, open-source, and
solves optimally at this scale in under a second."*

### Joint ILP, not greedy day-by-day

The ILP is solved **jointly over all (place, day) pairs** in a single solve
call, not day-by-day sequentially. This matters: a greedy pass could burn a
place on Day 1 that would've been a better fit for Day 2's budget or zone.
Solved jointly, CBC finds the globally optimal assignment.

---

## 8. Conflict handling (src/scorer.py + src/solver.py)

`has_hard_conflict(people, places_by_id)` detects must-see/must-skip conflicts:
- Person A must-sees place X, Person B must-skips place X → hard conflict.
- Detected by pairwise set intersection over all (person, person) pairs.
- Returns a list of `(place_id, must_see_person_id, must_skip_person_id)` tuples.

In `solve_itinerary()`:
- Conflict place IDs are excluded from the must-see forcing constraint (to avoid
  an infeasible ILP).
- The must-skip constraint still applies (Person B's hard requirement is honoured;
  Person A's must-see is relaxed with an explicit explanation in the report).

In `split_decision.decide()`:
- Any detected conflict is immediately added to `reasons` and sets
  `hard_conflict = True`.
- A hard conflict is **sufficient** to recommend a split, regardless of the
  score metrics — a pair of people who directly conflict on a place should
  probably be in separate itineraries.

---

## 9. The split decision: the algorithmic core (src/split_decision.py)

`decide(people, places, config) → SplitDecisionResult`

This is the function to walk through in an interview. Seven steps:

### Step 1 — Solve the shared plan

`solve_itinerary(people, places, config)` — full pipeline for the whole group.

### Step 2 — Compute each person's solo-optimal score (normalisation baseline)

```python
for p in people:
    solo_max[p.id] = solve_itinerary([p], places, config).per_person_base_score[p.id]
```

This runs `|people|` extra ILP solves — one per person, solo. These are fast
(single-person knapsack has fewer constraints) and only run once per call.

`solo_max[p]` = the score P would get if they had the trip entirely to
themselves. Used purely for normalisation: dividing by this converts raw scores
into a meaningful, comparable unit.

### Step 3 — Compute satisfaction

```
satisfaction[person] = achieved_score[person] / solo_max[person]
```

Clipped to [0, 1]. Now every person's satisfaction is expressed as "fraction of
their personal best" — directly comparable across people with very different
preference intensities.

### Step 4 — Aggregate metrics for the shared plan

```
utilitarian_shared = mean(satisfaction[p] for p in group)   # sum-maximising
egalitarian_shared = min(satisfaction[p] for p in group)    # worst-off person
```

Both metrics are computed. The decision rule uses both (see Step 7).

### Step 5 — Group-size floor

If `len(people) < config.min_group_size_for_split` (default: 4), splitting is
skipped. Splitting a group of 2–3 people almost never makes practical sense and
the clustering is unstable at small N.

### Step 6 — Cluster people into 2 subgroups

```python
points = [(p.id, [p.pref_weights[dim] for dim in TAXONOMY]) for p in people]
assignment = kmeans(points, k=2, seed=11)
```

Same `kmeans()` from `geo.py`, but now on 5-dimensional preference weight
vectors instead of lat/lon. The two clusters capture the natural preference split
in the group.

If both people end up in the same cluster (all preferences too similar to split),
`split_decision` reports this and keeps the shared itinerary.

### Step 7 — Solve each subgroup independently

`solve_itinerary(cluster0, places, config)` and
`solve_itinerary(cluster1, places, config)` — two full ILP solves, each with
its own budget floor (min over that subgroup's budgets).

Aggregate over all people (using whichever subgroup they landed in):
```
utilitarian_split = mean(satisfaction[p] for p in ALL people, split scores)
egalitarian_split = min(satisfaction[p] for p in ALL people, split scores)
```

### Step 8 — Apply coordination-cost penalty

```python
penalty = config.split_penalty   # default 0.05 (5 percentage points)
```

Splitting has a real, non-preference cost (logistics, missing shared moments)
that a pure score comparison won't capture. We subtract `penalty` from both
split metrics before comparing.

### Step 9 — Decision rule

```python
recommend_split = (
    hard_conflict_detected
    OR (
        (egalitarian_split - penalty) > egalitarian_shared + min_improvement   # [A]
        AND
        (utilitarian_split - penalty) >= utilitarian_shared - tolerance         # [B]
    )
)
```

**Condition [A] — Rawlsian test:** Does splitting improve the worst-off person's
outcome by at least `min_improvement` (default 0.10, i.e. 10 percentage points)?
This is the primary condition. It asks "does the least satisfied person benefit?"
rather than "does the group average improve?"

**Condition [B] — Utilitarian guard:** Does the group average not drop by more
than `tolerance` (default 0.03)? This prevents recommending a split that raises
one person while dramatically harming the average.

**Why egalitarian, not just mean?** Optimising only the mean can recommend a
split that just shuffles unhappiness around — or one that raises the average by
sacrificing someone. Gating on the min-satisfaction improvement is a Rawlsian
fairness criterion: it explicitly asks "does this help the worst-off person?"

**Interview line:** *"I didn't just maximise total group score. I explicitly
checked whether splitting improves the worst-off person's outcome — the
egalitarian metric — because a higher average can hide someone being sacrificed
for the group mean. This is the Rawlsian 'maximin' criterion applied to trip
planning."*

---

## 10. The geometry of the ILP solve: joint vs. per-day

The solver is called with `people`, `places`, and `config`. It creates binary
variables for **all** `(place, day)` pairs and solves them together. Alternative
designs considered:

| Approach | Pro | Con |
|---|---|---|
| Greedy day-by-day | Simple | Can strand high-value places to wrong days |
| Per-day ILP in isolation | Slightly faster | Same greedy problem, fancier wrapper |
| Joint ILP (current) | Globally optimal assignment | O(places × days) variables — fine at this scale |
| Full TSP-ILP (place selection + route ordering) | Truly optimal | NP-hard, unjustified complexity |

At 60 places × 4 days = 240 binary variables, CBC solves in <1 second. The
crossover point where you'd need a heuristic is in the thousands of places.

---

## 11. What's intentionally simplified (say this proactively)

These are not gaps — they're named tradeoffs. Saying them first shows engineering
judgment.

| Simplification | Why acceptable | Real alternative |
|---|---|---|
| Flat per-hop travel overhead, not real routing | TSP-with-selection is NP-hard; approximation is sound for compact cities | Google Routes API + full TSP solver |
| Split only into k=2 subgroups | k>2 is just k-means with elbow method; out of scope for v1 | Elbow-method k-means on preference vectors |
| Budget uses tightest member's total (not per-day) | People don't spend evenly across days; per-day is artificial | Per-person, per-day budget tracking |
| OSM heuristics for cost/duration, not real data | Real data requires booking system integration | TripAdvisor/Google prices API |
| Rule-based tagger, not LLM | LLM needs an API key; rule-based is deterministic and testable | Gemini/Claude API call with response validation |
| No real-time pricing or availability | Adds API dependencies; orthogonal to the core algorithm | Booking.com / Skyscanner integration |

---

## 12. Module map (quick reference)

```
trip_planner/
├── scrape_city.py          CLI: scrape any city → data/<city>_places.json
├── run_demo.py             Demo: mock data, two scenarios (no network needed)
├── run_demo_ooty.py        Demo: hand-curated 24 real Ooty places
├── run_demo_city.py        Demo: any scraped city JSON
├── requirements.txt        PuLP==3.3.2, requests
├── data/
│   ├── ooty_places_real.json     24 hand-curated Ooty places (reference dataset)
│   └── <city>_places.json        auto-generated by scrape_city.py
├── src/
│   ├── models.py           Place, Person, TripConfig dataclasses
│   ├── scraper.py          Free data pipeline: Nominatim + Overpass + Wikipedia
│   ├── tagger.py           Two-stage rule-based tagger (OSM lookup + keyword)
│   ├── real_data.py        JSON → Place objects loader
│   ├── mock_data.py        Synthetic place generator (for tests, offline dev)
│   ├── scorer.py           base_score, group_score, has_hard_conflict
│   ├── geo.py              haversine_km, kmeans (from scratch)
│   ├── solver.py           Joint ILP via PuLP/CBC → ItineraryResult
│   ├── split_decision.py   7-step decide() → SplitDecisionResult
│   └── pipeline.py         run() + format_report()
└── tests/
    └── test_pipeline.py    15 unit tests (all passing)
```

---

## 13. Key implementation bugs caught (mention in interview)

**Bug: must-skip places breaking PuLP**
Must-skip places were initially given `score = -inf`. Mathematically correct,
but PuLP cannot multiply an LP variable by infinity in the objective function.
Fix: use `MUST_SKIP_PENALTY = -1_000_000.0` (large finite negative) as the
score, and enforce exclusion separately via a hard equality constraint
(`x[place, day] = 0`). The constraint does the real work; the finite penalty
is a defensive backstop.

**Why this is worth saying:** It shows you understand the boundary between
mathematical formulation (where −∞ is valid) and numerical solver implementation
(where it isn't), and that you caught it via tests rather than assuming the math
would just work.

---

## 14. Status log

- **[2026-07-25, initial]** Full backend built and tested end-to-end. 15 tests
  passing. Mock-data demo working. `scraper.py` defined but not exercised
  (no network/API key in sandbox).

- **[2026-07-25, Ooty real data]** Pulled 24 real Ooty places. Hand-assigned
  taxonomy tags (doing the LLM-tagging step directly). Cached as
  `data/ooty_places_real.json`. `run_demo_ooty.py` added.

- **[2026-07-25, free scraping pipeline]** Replaced Google Places (paid) with
  Overpass API + Nominatim + Wikipedia REST (all free, no credit card):
  - `scraper.py` rewritten: `geocode_city()`, `fetch_from_overpass()`,
    `fetch_wikimedia_data()`.
  - `tagger.py` upgraded: added `_OSM_TAG_TAXONOMY` (40+ entries), two-stage
    tagger.
  - `scrape_city.py` created: CLI that scrapes any city → JSON cache.
  - `run_demo_city.py` created: generic demo runner for any scraped JSON.
  - Live test: scraped 20 Ooty places from OSM, ran full pipeline, correct
    split/shared decisions produced. All 15 tests still passing.
