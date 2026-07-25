"""
Haversine distance + a minimal from-scratch k-means. Deliberately not pulling in
scikit-learn for a 2-line algorithm -- also means it's trivial to explain/derive
on a whiteboard in an interview, which is the point.

Used for two distinct things (see LOGIC.md §4 and §7):
  1. geo-clustering places into day zones (k = num_days, on lat/lon)
  2. preference-clustering people into subgroups (k = 2, on pref_weights vectors)
Same `kmeans()` function, different input vectors -- worth pointing out that
reusing one primitive for two conceptually different clustering jobs is a nice
"one tool, two uses" story.
"""
import math
import random


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _euclid(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def kmeans(points: list, k: int, seed: int = 7, max_iter: int = 100):
    """
    points: list of tuples (id, vector) where vector is a list/tuple of floats.
    Returns: dict {id: cluster_index}
    Plain Euclidean k-means; fine for lat/lon at city scale and for small
    preference vectors -- no need for haversine-aware clustering at this scope.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    ids = [p[0] for p in points]
    vecs = [list(p[1]) for p in points]
    n = len(vecs)
    if k >= n:
        # trivial case: everyone/everything is its own cluster
        return {ids[i]: i for i in range(n)}

    rng = random.Random(seed)
    centroids = [vecs[i] for i in rng.sample(range(n), k)]
    assignment = [0] * n

    for _ in range(max_iter):
        changed = False
        for i, v in enumerate(vecs):
            dists = [_euclid(v, c) for c in centroids]
            best = dists.index(min(dists))
            if assignment[i] != best:
                changed = True
            assignment[i] = best
        # recompute centroids
        new_centroids = []
        dim = len(vecs[0])
        for c_idx in range(k):
            members = [vecs[i] for i in range(n) if assignment[i] == c_idx]
            if not members:
                new_centroids.append(centroids[c_idx])  # keep stale centroid, empty cluster
                continue
            new_centroids.append([sum(m[d] for m in members) / len(members) for d in range(dim)])
        centroids = new_centroids
        if not changed:
            break

    return {ids[i]: assignment[i] for i in range(n)}
