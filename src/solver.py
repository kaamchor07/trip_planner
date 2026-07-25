"""
The core optimizer. See LOGIC.md §4-6.

solve_itinerary() takes a group of people + candidate places + trip config and
returns a day-by-day selection maximizing group score, subject to:
  - per-day time budget (duration + flat travel overhead per stop)
  - total trip budget (gated on the tightest member's budget)
  - must-see forced in / must-skip forced out (hard constraints)
  - each place used at most once across the whole trip

Formulated as a single ILP over all (place, day) pairs rather than solved day-by-day
in isolation -- this matters because a greedy day-by-day pass could burn a place on
day 1 that would've fit day 2's budget better; solving jointly avoids that.
"""
import pulp

from .geo import haversine_km, kmeans
from .scorer import group_score, score, base_score, has_hard_conflict


class ItineraryResult:
    def __init__(self, days, per_person_base_score, total_cost, feasible, conflicts, status):
        self.days = days  # {day_index: [place_id, ...]}
        self.per_person_base_score = per_person_base_score  # {person_id: float}
        self.total_cost = total_cost
        self.feasible = feasible
        self.conflicts = conflicts
        self.status = status

    @property
    def selected_ids(self):
        return {pid for places in self.days.values() for pid in places}

    def __repr__(self):
        n = len(self.selected_ids)
        return f"<ItineraryResult feasible={self.feasible} places={n} cost={self.total_cost:.2f}>"


def _day_centroids(places, num_days, seed=7):
    if not places:
        return {}
    points = [(p.id, (p.lat, p.lon)) for p in places]
    assignment = kmeans(points, k=min(num_days, len(places)), seed=seed)
    # compute centroid per cluster actually used
    from collections import defaultdict
    members = defaultdict(list)
    for p in places:
        members[assignment[p.id]].append(p)
    centroids = {}
    for cluster_idx, mems in members.items():
        centroids[cluster_idx] = (
            sum(m.lat for m in mems) / len(mems),
            sum(m.lon for m in mems) / len(mems),
        )
    # map every day index 0..num_days-1 to a centroid (cycle if fewer clusters than days)
    cluster_ids = list(centroids.keys())
    return {d: centroids[cluster_ids[d % len(cluster_ids)]] for d in range(num_days)}


def solve_itinerary(people, places, config) -> ItineraryResult:
    conflicts = has_hard_conflict(people, {p.id: p for p in places})

    if not places or not people:
        return ItineraryResult({}, {p.id: 0.0 for p in people}, 0.0, True, conflicts, "empty")

    day_centroids = _day_centroids(places, config.num_days)
    min_budget = min(p.budget for p in people)

    must_see_ids = set().union(*(p.must_see for p in people)) if people else set()
    must_skip_ids = set().union(*(p.must_skip for p in people)) if people else set()

    prob = pulp.LpProblem("itinerary", pulp.LpMaximize)
    days = range(config.num_days)
    x = {(pl.id, d): pulp.LpVariable(f"x_{pl.id}_{d}", cat="Binary") for pl in places for d in days}

    gscore = {pl.id: group_score(people, pl) for pl in places}

    objective_terms = []
    for pl in places:
        for d in days:
            cy, cx = day_centroids[d]
            dist = haversine_km(pl.lat, pl.lon, cy, cx)
            penalty = config.penalty_per_km * dist
            # clip the must-see bonus's effect on the geo penalty from dominating oddly;
            # not necessary mathematically but keeps the coefficient sane
            objective_terms.append((gscore[pl.id] - penalty) * x[(pl.id, d)])
    prob += pulp.lpSum(objective_terms)

    # each place used at most once across the whole trip
    for pl in places:
        prob += pulp.lpSum(x[(pl.id, d)] for d in days) <= 1

    # per-day time budget
    for d in days:
        prob += pulp.lpSum(
            x[(pl.id, d)] * (pl.est_duration_hours + config.travel_overhead_per_hop_hours)
            for pl in places
        ) <= config.hours_per_day

    # total trip budget, gated on tightest member
    prob += pulp.lpSum(
        x[(pl.id, d)] * pl.cost_per_person for pl in places for d in days
    ) <= min_budget

    # must-see forced in (skip ones already in must_skip -- that's a conflict, handled/reported
    # separately; forcing both would make the ILP infeasible with no diagnostic, so we drop the
    # must-see side of a direct conflict here and rely on `conflicts` for the explanation)
    conflicted_ids = {c[0] for c in conflicts}
    for pl in places:
        if pl.id in must_see_ids and pl.id not in conflicted_ids:
            prob += pulp.lpSum(x[(pl.id, d)] for d in days) == 1
        if pl.id in must_skip_ids:
            prob += pulp.lpSum(x[(pl.id, d)] for d in days) == 0

    solver = pulp.PULP_CBC_CMD(msg=0)
    prob.solve(solver)
    status = pulp.LpStatus[prob.status]

    day_result = {d: [] for d in days}
    for pl in places:
        for d in days:
            if pulp.value(x[(pl.id, d)]) and pulp.value(x[(pl.id, d)]) > 0.5:
                day_result[d].append(pl.id)

    selected_ids = {pid for lst in day_result.values() for pid in lst}
    selected_places = [pl for pl in places if pl.id in selected_ids]
    total_cost = sum(pl.cost_per_person for pl in selected_places)

    per_person_base = {}
    for p in people:
        per_person_base[p.id] = sum(base_score(p, pl) for pl in selected_places)

    return ItineraryResult(
        days=day_result,
        per_person_base_score=per_person_base,
        total_cost=total_cost,
        feasible=(status == "Optimal"),
        conflicts=conflicts,
        status=status,
    )
