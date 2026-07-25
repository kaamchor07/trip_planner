"""Scoring: how much does a given person want a given place. See LOGIC.md §3."""
from .models import TAXONOMY

MUST_SEE_BONUS = 1000.0  # large constant so the ILP always includes it when feasible
MUST_SKIP_PENALTY = -1_000_000.0  # large finite negative, not -inf (PuLP can't multiply
# variables by inf, and the hard exclusion constraint in solver.py does the real work
# anyway -- this is just a finite, clearly-negative defensive backstop)


def rating_multiplier(rating: float) -> float:
    return 0.6 + 0.08 * rating


def base_score(person, place) -> float:
    """Preference-fit score, ignoring must-see/must-skip overrides."""
    fit = sum(person.pref_weights[t] * place.tags[t] for t in TAXONOMY)
    return rating_multiplier(place.rating) * fit


def score(person, place) -> float:
    if place.id in person.must_skip:
        return MUST_SKIP_PENALTY
    s = base_score(person, place)
    if place.id in person.must_see:
        s += MUST_SEE_BONUS
    return s


def group_score(people, place) -> float:
    """Sum of individual scores across a group -- what the shared-itinerary knapsack
    maximizes per place. If ANY member must-skips it, the place is excluded for the
    whole group (hard constraint, enforced in solver.py, not just scored low here)."""
    return sum(score(p, place) for p in people)


def has_hard_conflict(people, places_by_id) -> list:
    """Detects direct must-see/must-skip conflicts within a group -- see LOGIC.md §6.
    Returns a list of (place_id, must_see_person_id, must_skip_person_id) tuples."""
    conflicts = []
    for i, p1 in enumerate(people):
        for p2 in people[i + 1:]:
            overlap = p1.must_see & p2.must_skip
            for pid in overlap:
                conflicts.append((pid, p1.id, p2.id))
            overlap2 = p2.must_see & p1.must_skip
            for pid in overlap2:
                conflicts.append((pid, p2.id, p1.id))
    return conflicts
