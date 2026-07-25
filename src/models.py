"""Core data models. See LOGIC.md sections 1-2 for the reasoning behind these shapes."""
from dataclasses import dataclass, field

TAXONOMY = ["relax", "adventure", "culture", "food", "nightlife"]


@dataclass
class Place:
    id: str
    name: str
    description: str
    lat: float
    lon: float
    category_raw: str
    tags: dict  # {relax: 0.1, adventure: 0.6, culture: 0.3, food: 0.0, nightlife: 0.0}
    est_duration_hours: float
    cost_per_person: float
    rating: float = 4.0  # 0-5
    photo_url: str = ""  # optional -- populated by the real data pipeline when available
    source: str = "mock"  # "mock" | "google_places" | "google_places+manual_tag" etc, for traceability

    def __post_init__(self):
        total = sum(self.tags.get(t, 0.0) for t in TAXONOMY)
        if total <= 0:
            raise ValueError(f"Place {self.id} has no non-zero tags")
        if abs(total - 1.0) > 1e-6:
            # normalize defensively rather than trust the caller/LLM output blindly
            self.tags = {t: self.tags.get(t, 0.0) / total for t in TAXONOMY}


@dataclass
class Person:
    id: str
    name: str
    pref_weights: dict  # over TAXONOMY, sums to 1
    budget: float
    must_see: set = field(default_factory=set)   # place ids
    must_skip: set = field(default_factory=set)  # place ids

    def __post_init__(self):
        total = sum(self.pref_weights.get(t, 0.0) for t in TAXONOMY)
        if total <= 0:
            raise ValueError(f"Person {self.id} has no non-zero preference weights")
        if abs(total - 1.0) > 1e-6:
            self.pref_weights = {t: self.pref_weights.get(t, 0.0) / total for t in TAXONOMY}
        overlap = self.must_see & self.must_skip
        if overlap:
            raise ValueError(f"Person {self.id} lists the same place(s) {overlap} as both must_see and must_skip")


@dataclass
class TripConfig:
    num_days: int
    hours_per_day: float = 8.0
    travel_overhead_per_hop_hours: float = 0.4  # flat per-additional-stop overhead
    penalty_per_km: float = 0.01  # score penalty for pulling a place away from its day's geo zone
    split_penalty: float = 0.05  # coordination cost subtracted from split satisfaction, see LOGIC.md §7
    min_improvement: float = 0.10  # required egalitarian gain to recommend split
    tolerance: float = 0.03  # allowed utilitarian drop to still recommend split
    min_group_size_for_split: int = 4
