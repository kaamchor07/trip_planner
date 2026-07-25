import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.mock_data import generate_places
from src.models import Person, TripConfig
from src.split_decision import decide
from src.solver import solve_itinerary
from src.scorer import has_hard_conflict, score, MUST_SKIP_PENALTY
from src.geo import haversine_km, kmeans
from src.tagger import tag_place_rule_based

CITY = (48.8566, 2.3522)


def cfg(**overrides):
    base = dict(num_days=2, hours_per_day=8.0)
    base.update(overrides)
    return TripConfig(**base)


def test_small_group_does_not_split_even_if_divergent():
    places = generate_places(*CITY, n=30, seed=2)
    people = [
        Person("p1", "A", {"adventure": 0.9, "relax": 0.05, "culture": 0.02, "food": 0.02, "nightlife": 0.01}, budget=300),
        Person("p2", "B", {"culture": 0.9, "relax": 0.05, "adventure": 0.02, "food": 0.02, "nightlife": 0.01}, budget=300),
    ]
    result = decide(people, places, cfg(min_group_size_for_split=4))
    assert result.recommend_split is False
    assert result.split_results is None


def test_divergent_group_of_four_recommends_split():
    places = generate_places(*CITY, n=40, seed=1)
    people = [
        Person("p1", "A", {"adventure": 0.85, "relax": 0.1, "culture": 0.02, "food": 0.02, "nightlife": 0.01}, budget=300),
        Person("p2", "B", {"adventure": 0.8, "relax": 0.1, "culture": 0.05, "food": 0.03, "nightlife": 0.02}, budget=300),
        Person("p3", "C", {"culture": 0.85, "relax": 0.1, "adventure": 0.02, "food": 0.02, "nightlife": 0.01}, budget=300),
        Person("p4", "D", {"culture": 0.8, "relax": 0.1, "food": 0.05, "adventure": 0.03, "nightlife": 0.02}, budget=300),
    ]
    result = decide(people, places, cfg(num_days=3))
    assert result.recommend_split is True
    assert result.split_results is not None
    assert set(result.split_results.keys()) == {0, 1}


def test_aligned_group_keeps_shared_itinerary():
    places = generate_places(*CITY, n=40, seed=1)
    people = [
        Person("p1", "A", {"food": 0.5, "culture": 0.3, "relax": 0.15, "adventure": 0.03, "nightlife": 0.02}, budget=300),
        Person("p2", "B", {"food": 0.45, "culture": 0.35, "relax": 0.15, "adventure": 0.03, "nightlife": 0.02}, budget=300),
        Person("p3", "C", {"food": 0.5, "culture": 0.25, "relax": 0.2, "adventure": 0.03, "nightlife": 0.02}, budget=300),
        Person("p4", "D", {"food": 0.4, "culture": 0.35, "relax": 0.2, "adventure": 0.03, "nightlife": 0.02}, budget=300),
    ]
    result = decide(people, places, cfg(num_days=3))
    assert result.recommend_split is False


def test_hard_conflict_forces_split_regardless_of_size():
    places = generate_places(*CITY, n=20, seed=5)
    conflict_place = places[0].id
    people = [
        Person("p1", "A", {"relax": 0.5, "culture": 0.2, "food": 0.2, "adventure": 0.05, "nightlife": 0.05},
               budget=300, must_see={conflict_place}),
        Person("p2", "B", {"relax": 0.5, "culture": 0.2, "food": 0.2, "adventure": 0.05, "nightlife": 0.05},
               budget=300, must_skip={conflict_place}),
    ]
    result = decide(people, places, cfg(min_group_size_for_split=4))
    assert result.recommend_split is True
    assert any("Hard conflict" in r for r in result.reasons)


def test_must_see_place_is_forced_into_itinerary_when_feasible():
    places = generate_places(*CITY, n=25, seed=3)
    target = places[5].id
    people = [Person("p1", "A", {"relax": 0.2, "culture": 0.2, "food": 0.2, "adventure": 0.2, "nightlife": 0.2},
                      budget=1000, must_see={target})]
    result = solve_itinerary(people, places, cfg(num_days=3, hours_per_day=10))
    assert target in result.selected_ids


def test_must_skip_place_never_selected():
    places = generate_places(*CITY, n=25, seed=3)
    target = places[5].id
    people = [Person("p1", "A", {"relax": 0.2, "culture": 0.2, "food": 0.2, "adventure": 0.2, "nightlife": 0.2},
                      budget=1000, must_skip={target})]
    result = solve_itinerary(people, places, cfg(num_days=3, hours_per_day=10))
    assert target not in result.selected_ids


def test_budget_constraint_respected():
    places = generate_places(*CITY, n=30, seed=4)
    people = [Person("p1", "A", {"relax": 0.2, "culture": 0.2, "food": 0.2, "adventure": 0.2, "nightlife": 0.2},
                      budget=15)]  # very tight budget
    result = solve_itinerary(people, places, cfg(num_days=3, hours_per_day=24))
    assert result.total_cost <= 15


def test_time_constraint_respected_per_day():
    places = generate_places(*CITY, n=30, seed=4)
    people = [Person("p1", "A", {"relax": 0.2, "culture": 0.2, "food": 0.2, "adventure": 0.2, "nightlife": 0.2},
                      budget=10000)]
    config = cfg(num_days=2, hours_per_day=6.0)
    result = solve_itinerary(people, places, config)
    for day, place_ids in result.days.items():
        total_time = sum(
            pl.est_duration_hours + config.travel_overhead_per_hop_hours
            for pl in places if pl.id in place_ids
        )
        assert total_time <= config.hours_per_day + 1e-6


def test_person_and_place_weight_normalization():
    p = Person("p1", "A", {"relax": 2, "culture": 2}, budget=100)  # unnormalized, missing dims
    assert abs(sum(p.pref_weights.values()) - 1.0) < 1e-9


def test_conflicting_must_see_must_skip_same_person_raises():
    try:
        Person("p1", "A", {"relax": 1}, budget=100, must_see={"x"}, must_skip={"x"})
        assert False, "should have raised"
    except ValueError:
        pass


def test_empty_group_or_places_does_not_crash():
    places = generate_places(*CITY, n=10, seed=9)
    result = solve_itinerary([], places, cfg())
    assert result.feasible is True
    people = [Person("p1", "A", {"relax": 1}, budget=100)]
    result2 = solve_itinerary(people, [], cfg())
    assert result2.feasible is True


def test_haversine_zero_distance():
    assert haversine_km(48.85, 2.35, 48.85, 2.35) == 0


def test_kmeans_basic_separation():
    points = [("a", (0, 0)), ("b", (0, 1)), ("c", (10, 10)), ("d", (10, 11))]
    assignment = kmeans(points, k=2, seed=1)
    assert assignment["a"] == assignment["b"]
    assert assignment["c"] == assignment["d"]
    assert assignment["a"] != assignment["c"]


def test_rule_based_tagger_sums_to_one():
    tags = tag_place_rule_based("City Museum of Art", "A historic museum", "museum")
    assert abs(sum(tags.values()) - 1.0) < 1e-9
    assert tags["culture"] > tags["nightlife"]


def test_score_respects_must_skip_hard_exclusion():
    places = generate_places(*CITY, n=5, seed=1)
    target = places[0]
    person = Person("p1", "A", {"relax": 1}, budget=100, must_skip={target.id})
    assert score(person, target) == MUST_SKIP_PENALTY


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
