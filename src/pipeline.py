"""End-to-end orchestration: places + people + config -> a decision report."""
from .split_decision import decide


def run(people, places, config):
    result = decide(people, places, config)
    return result


def format_report(result, people, places, currency="$") -> str:
    places_by_id = {p.id: p for p in places}
    people_by_id = {p.id: p for p in people}
    lines = []
    lines.append("=" * 70)
    lines.append("GROUP TRIP PLAN")
    lines.append("=" * 70)
    lines.append(f"\nRecommendation: {'SPLIT into two subgroups' if result.recommend_split else 'ONE shared itinerary'}")
    lines.append("\nReasoning:")
    for r in result.reasons:
        lines.append(f"  - {r}")

    lines.append(f"\nShared-plan metrics: utilitarian(mean)={result.utilitarian_shared:.3f}  "
                  f"egalitarian(min)={result.egalitarian_shared:.3f}")
    if result.utilitarian_split is not None:
        lines.append(f"Split-plan metrics:  utilitarian(mean)={result.utilitarian_split:.3f}  "
                      f"egalitarian(min)={result.egalitarian_split:.3f}")

    def describe_itinerary(title, itin_result, member_ids):
        lines.append(f"\n--- {title} ---")
        lines.append(f"Members: {', '.join(people_by_id[m].name for m in member_ids)}")
        lines.append(f"Status: {itin_result.status}   Total cost/person pool: {currency}{itin_result.total_cost:.2f}")
        for d, place_ids in itin_result.days.items():
            if not place_ids:
                continue
            lines.append(f"  Day {d + 1}:")
            for pid in place_ids:
                pl = places_by_id[pid]
                lines.append(f"    - {pl.name} ({pl.category_raw}, {pl.est_duration_hours}h, {currency}{pl.cost_per_person})")

    if not result.recommend_split:
        describe_itinerary("Shared itinerary", result.shared_result, [p.id for p in people])
        lines.append("\nPer-person satisfaction (achieved / their own solo-optimal):")
        for pid, s in result.satisfaction_shared.items():
            lines.append(f"  {people_by_id[pid].name}: {s:.2f}")
    else:
        for cluster_idx, itin in result.split_results.items():
            member_ids = [pid for pid, c in result.subgroup_assignment.items() if c == cluster_idx]
            describe_itinerary(f"Subgroup {cluster_idx + 1}", itin, member_ids)
        lines.append("\nPer-person satisfaction under split plan:")
        for pid, s in result.satisfaction_split.items():
            lines.append(f"  {people_by_id[pid].name}: {s:.2f}")

    return "\n".join(lines)
