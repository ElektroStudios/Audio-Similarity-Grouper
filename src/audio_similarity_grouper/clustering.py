"""Feature normalization, K-Means clustering, Auto-K evaluation (Silhouette + Elbow) and ranking."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

NORMALIZATION_STANDARD = "standard"
NORMALIZATION_L2 = "l2"
ENGINE_MINIBATCH = "minibatch"
ENGINE_FULL = "full"
RANDOM_STATE = 42
SILHOUETTE_WORKING_MEMORY_MB = 256  # Caps scikit-learn's chunked distance matrix (default would be 1,024 MB).


class ClusteringCancelled(Exception):
    """Raised when Auto-K evaluation is cancelled before any candidate finished."""


def normalize_feature_matrix(X, method: str):
    """
    Normalizes the embedding matrix before clustering.
    - 'standard': StandardScaler (zero mean, unit variance per dimension).
    - 'l2': L2 unit-norm per row, so Euclidean K-Means behaves like cosine similarity.
    Returns (normalized_matrix, human_label).
    """
    if method == NORMALIZATION_L2:
        from sklearn.preprocessing import Normalizer
        return Normalizer(norm="l2").fit_transform(X), "L2 Normalizer (cosine similarity)"
    if method == NORMALIZATION_STANDARD:
        from sklearn.preprocessing import StandardScaler
        return StandardScaler().fit_transform(X), "StandardScaler (z-score)"
    raise ValueError(f"Unknown normalization method: {method!r}")


def build_candidates(min_k: int, max_k: int, step: int, total_valid: int) -> list[int]:
    """Builds the candidate K list, clamped so every K is in [2, total_valid - 1] and max_k is included."""
    if step < 1:
        raise ValueError("Auto-K step must be at least 1.")
    if min_k < 2:
        raise ValueError("Auto-K minimum must be at least 2.")
    if total_valid < 3:
        raise ValueError(f"Auto-K needs at least 3 analyzed files (found {total_valid:,}).")
    upper = min(max_k, total_valid - 1)
    if min_k > upper:
        raise ValueError(
            f"The Auto-K minimum ({min_k:,} folders) must be lower than the number of analyzed files "
            f"({total_valid:,})."
        )
    candidates = list(range(min_k, upper + 1, step))
    if candidates[-1] != upper:
        candidates.append(upper)
    return candidates


def compute_elbow_k(k_values: list[int], inertias: list[float]) -> int | None:
    """Elbow (diminishing returns) via maximum perpendicular distance to the first-last chord."""
    if len(k_values) < 3:
        return None
    pairs = sorted(zip(k_values, inertias))
    k_values = [p[0] for p in pairs]
    inertias = [p[1] for p in pairs]
    x0, y0 = float(k_values[0]), float(inertias[0])
    x1, y1 = float(k_values[-1]), float(inertias[-1])
    x_span, y_span = x1 - x0, y0 - y1
    if x_span <= 0 or y_span <= 0:
        return None
    pts = [((float(k) - x0) / x_span, (float(i) - y1) / y_span) for k, i in zip(k_values, inertias)]
    (sx, sy), (ex, ey) = pts[0], pts[-1]
    dx, dy = ex - sx, ey - sy
    line_len = math.hypot(dx, dy)
    if line_len <= 1e-12:
        return None
    best_idx, best_dist = 0, -1.0
    for idx, (px, py) in enumerate(pts):
        dist = abs(dy * px - dx * py + ex * sy - ey * sx) / line_len
        if dist > best_dist:
            best_idx, best_dist = idx, dist
    return k_values[best_idx]


@dataclass
class AutoKResult:
    k: int
    silhouette: float
    inertia: float
    seconds: float


@dataclass
class RankedK:
    rank: int
    k: int
    silhouette: float
    inertia: float
    seconds: float
    notes: list[str] = field(default_factory=list)

    @property
    def notes_text(self) -> str:
        return ", ".join(self.notes)


def rank_auto_k(results: list[AutoKResult]) -> tuple[list[RankedK], int | None]:
    """Ranks results by Silhouette (desc; ties -> smaller K) and annotates BEST / Top 3 / Elbow Point."""
    if not results:
        return [], None
    elbow_k = compute_elbow_k([r.k for r in results], [r.inertia for r in results])
    ordered = sorted(results, key=lambda r: (-r.silhouette, r.k))
    ranked: list[RankedK] = []
    for idx, r in enumerate(ordered, start=1):
        notes: list[str] = []
        if idx == 1:
            notes.append("BEST")
        elif idx <= 3:
            notes.append("Top 3")
        if elbow_k is not None and r.k == elbow_k:
            notes.append("Elbow Point")
        ranked.append(RankedK(idx, r.k, r.silhouette, r.inertia, r.seconds, notes))
    return ranked, elbow_k


def _make_model(k: int, engine: str, n_init: int, batch_size: int):
    from sklearn.cluster import KMeans, MiniBatchKMeans
    if engine == ENGINE_FULL:
        return KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=n_init)
    if engine == ENGINE_MINIBATCH:
        return MiniBatchKMeans(n_clusters=k, random_state=RANDOM_STATE, batch_size=batch_size, n_init=5)
    raise ValueError(f"Unknown Auto-K engine: {engine!r}")


def evaluate_k_range(
    X_scaled,
    candidates: list[int],
    engine: str = ENGINE_MINIBATCH,
    n_init: int = 10,
    batch_size: int = 1024,
    sample_size: int = 5000,
    should_continue: Callable[[], bool] | None = None,
    on_result: Callable[[int, int, AutoKResult], None] | None = None,
) -> list[AutoKResult]:
    """
    Fits a model for every candidate K and scores it with Silhouette (sampled, or exact when
    sample_size == 0 or >= number of rows). Stops early when should_continue() returns False;
    raises ClusteringCancelled only if cancelled before the first candidate completed.
    """
    from sklearn import config_context
    from sklearn.metrics import silhouette_score

    if n_init < 1:
        raise ValueError("Auto-K n_init must be a positive integer.")
    if batch_size < 1:
        raise ValueError("Auto-K batch size must be a positive integer.")
    if sample_size < 0:
        raise ValueError("Auto-K sample size must be 0 (exact) or a positive integer.")

    total_valid = int(X_scaled.shape[0])
    effective_sample = None if (sample_size == 0 or sample_size >= total_valid) else sample_size
    effective_batch = max(1, min(batch_size, total_valid))
    results: list[AutoKResult] = []
    for idx, k in enumerate(candidates, start=1):
        if should_continue is not None and not should_continue():
            break
        t0 = time.perf_counter()
        model = _make_model(k, engine, n_init, effective_batch)
        labels = model.fit_predict(X_scaled)
        unique = len(set(int(x) for x in labels))
        if unique < 2 or unique >= total_valid:
            sil = -1.0
        else:
            with config_context(working_memory=SILHOUETTE_WORKING_MEMORY_MB):
                sil = float(silhouette_score(X_scaled, labels, sample_size=effective_sample,
                                             random_state=RANDOM_STATE))
        res = AutoKResult(k, sil, float(model.inertia_), time.perf_counter() - t0)
        results.append(res)
        if on_result is not None:
            on_result(idx, len(candidates), res)
    if not results:
        raise ClusteringCancelled("Auto-K was cancelled before completing any candidate.")
    return results


def estimate_silhouette_memory(sample_size: int, total_songs: int, dimensions: int = 1024) -> int:
    """
    Approximate extra memory (bytes) needed to score ONE folder count with the Silhouette score:
    a float32 copy of the sampled features plus scikit-learn's chunked distance matrix (capped at
    SILHOUETTE_WORKING_MEMORY_MB) and its per-chunk temporaries. sample_size == 0 means all files.
    """
    n = total_songs if sample_size == 0 or sample_size >= total_songs else sample_size
    if n <= 0:
        return 0
    features = n * dimensions * 4
    distances = min(n * n * 8, SILHOUETTE_WORKING_MEMORY_MB * 1024 * 1024)
    return int(features * 2 + distances)


def run_kmeans(X_scaled, k: int, n_init: int = 10):
    """Runs the final full K-Means (random_state=42) and returns integer labels."""
    return fit_kmeans(X_scaled, k, n_init)[0]


def fit_kmeans(X_scaled, k: int, n_init: int = 10):
    """
    Runs the final full K-Means (random_state=42).
    Returns (labels, distances): distances[i, j] is the distance from file i to the center of cluster j.
    """
    from sklearn.cluster import KMeans
    if k < 2:
        raise ValueError("Cluster count must be at least 2.")
    if X_scaled.shape[0] < k:
        raise ValueError(f"Only {X_scaled.shape[0]:,} files are available; they cannot be split into {k:,} folders.")
    model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=n_init).fit(X_scaled)
    return model.labels_, model.transform(X_scaled).astype(np.float32, copy=False)


def assignment_confidence(distances, labels):
    """
    How clearly each file belongs to its folder, from the distances to every cluster center.
    Returns (confidence, runner_up): confidence = 1 - d_own^2 / d_next^2, in [0, 1], where d_own is the distance
    to the file's own center and d_next to the closest other center (K-Means minimizes squared distances).
    0 means the file is exactly halfway between two folders; 1 means it sits on its own center. runner_up is the
    index of that closest other cluster.
    """
    d = np.asarray(distances, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    rows = np.arange(d.shape[0])
    own = d[rows, labels]
    others = d.copy()
    others[rows, labels] = np.inf
    runner_up = np.argmin(others, axis=1)
    nearest_other = others[rows, runner_up]
    with np.errstate(divide="ignore", invalid="ignore"):
        confidence = 1.0 - np.square(own) / np.square(nearest_other)
    confidence = np.where(nearest_other > 0, confidence, 0.0)
    return np.clip(confidence, 0.0, 1.0), runner_up
