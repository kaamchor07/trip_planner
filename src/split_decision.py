"""
Decides whether the group should get one shared itinerary or split into two
subgroups with a later meeting point. This is the part worth walking through in
an interview -- see LOGIC.md §7 for the full reasoning, this is the implementation.
"""
from .geo import kmeans
from .models import TAXONOMY
from .solver import solve_itinerary


class SplitDecisionResult:
    def __init__(self, recommend_split, shared_result, split_results, satisfaction_shared,
                 satisfaction_split, utilitarian_shared, egalitarian_shared,
                 utilitarian_split, egalitarian_split, reasons, subgroup_assignment):
        self.recommend_split = recommend_split
        self.shared_result = shared_result
        self.split_results = split_results  # {cluster_idx: ItineraryResult} or None
        self.satisfaction_shared = satisfaction_shared  # {person_id: float}
        self.satisfaction_split = satisfaction_split  # {person_id: float} or None
        self.utilitarian_shared = utilitarian_shared
        self.egalitarian_shared = egalitarian_shared
        self.utilitarian_split = utilitarian_split
        self.egalitarian_split = egalitarian_split
        self.reasons = reasons
        self.subgroup_assignment = subgroup_assignment  # {person_id: cluster_idx} or None


def _solo_max_scores(people, places, config):
    """Each person's achievable score if they got their own personally-optimal
    itinerary, solo. Used purely to normalize scores into a comparable [0,1]
    'satisfaction' unit -- see LOGIC.md §7 step 2."""
    maxes = {}
    for p in people:
        solo = solve_itinerary([p], places, config)
        maxes[p.id] = solo.per_person_base_score.get(p.id, 0.0)
    return maxes


def _satisfaction(achieved: dict, solo_max: dict) -> dict:
    out = {}
    for pid, ach in achieved.items():
        mx = solo_max.get(pid, 0.0)
        if mx <= 0:
            out[pid] = 1.0 if ach >= 0 else 0.0
        else:
            out[pid] = max(0.0, min(1.0, ach / mx))
    return out


def decide(people, places, config) -> SplitDecisionResult:
    reasons = []
    solo_max = _solo_max_scores(people, places, config)

    shared_result = solve_itinerary(people, places, config)
    satisfaction_shared = _satisfaction(shared_result.per_person_base_score, solo_max)
    utilitarian_shared = sum(satisfaction_shared.values()) / len(people)
    egalitarian_shared = min(satisfaction_shared.values())

    hard_conflict = len(shared_result.conflicts) > 0
    if hard_conflict:
        for pid, seer, skipper in shared_result.conflicts:
            reasons.append(
                f"Hard conflict: person {seer} must-sees place {pid} which person {skipper} must-skip."
            )

    if len(people) < config.min_group_size_for_split and not hard_conflict:
        reasons.append(
            f"Group size ({len(people)}) is below the split-consideration floor "
            f"({config.min_group_size_for_split}); keeping shared itinerary."
        )
        return SplitDecisionResult(
            False, shared_result, None, satisfaction_shared, None,
            utilitarian_shared, egalitarian_shared, None, None, reasons, None,
        )

    # cluster people into 2 subgroups by preference vector
    points = [(p.id, [p.pref_weights[t] for t in TAXONOMY]) for p in people]
    assignment = kmeans(points, k=2, seed=11)
    people_by_id = {p.id: p for p in people}
    cluster0 = [people_by_id[pid] for pid, c in assignment.items() if c == 0]
    cluster1 = [people_by_id[pid] for pid, c in assignment.items() if c == 1]

    if not cluster0 or not cluster1:
        reasons.append("Preference clustering collapsed to one group; no meaningful split available.")
        return SplitDecisionResult(
            False, shared_result, None, satisfaction_shared, None,
            utilitarian_shared, egalitarian_shared, None, None, reasons, assignment,
        )

    split_results = {
        0: solve_itinerary(cluster0, places, config),
        1: solve_itinerary(cluster1, places, config),
    }

    achieved_split = {}
    achieved_split.update(split_results[0].per_person_base_score)
    achieved_split.update(split_results[1].per_person_base_score)
    satisfaction_split = _satisfaction(achieved_split, solo_max)
    utilitarian_split = sum(satisfaction_split.values()) / len(people)
    egalitarian_split = min(satisfaction_split.values())

    penalty = config.split_penalty
    egal_gain = (egalitarian_split - penalty) - egalitarian_shared
    util_drop = utilitarian_shared - (utilitarian_split - penalty)

    recommend = hard_conflict or (
        egal_gain > config.min_improvement and util_drop <= config.tolerance
    )

    if hard_conflict:
        reasons.append("Recommending split to resolve the must-see/must-skip conflict above.")
    elif recommend:
        reasons.append(
            f"Splitting improves the worst-off person's satisfaction by "
            f"{egal_gain:.2f} (after a {penalty:.2f} coordination-cost penalty), "
            f"clearing the {config.min_improvement:.2f} threshold, while the group "
            f"average only drops {util_drop:.2f} (within {config.tolerance:.2f} tolerance)."
        )
    else:
        reasons.append(
            f"Splitting does not clear the bar: worst-off gain was {egal_gain:.2f} "
            f"(need > {config.min_improvement:.2f}) or average drop was {util_drop:.2f} "
            f"(tolerance {config.tolerance:.2f}). Keeping shared itinerary."
        )

    return SplitDecisionResult(
        recommend, shared_result, split_results, satisfaction_shared, satisfaction_split,
        utilitarian_shared, egalitarian_shared, utilitarian_split, egalitarian_split,
        reasons, assignment,
    )
