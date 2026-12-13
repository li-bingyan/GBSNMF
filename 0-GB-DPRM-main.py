import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


EPS = 1e-12
DEFAULT_SEED = 42


def prepare_samples(x):
    return StandardScaler().fit_transform(_impute(x))


def _impute(x):
    array = np.asarray(x, dtype=float)
    if array.ndim != 2 or len(array) < 2 or array.shape[1] == 0:
        raise ValueError("X must contain at least two samples and one feature")
    if np.isinf(array).any():
        raise ValueError("X cannot contain infinity")
    return SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(array)


@dataclass(frozen=True)
class SplitRecord:
    members: int
    parent_radius: float
    child_distortion_ratio: float
    accepted: bool


@dataclass(frozen=True)
class GranularBalls:
    centers: np.ndarray
    radii: np.ndarray
    sizes: np.ndarray
    membership: np.ndarray
    growth: tuple[SplitRecord, ...]


def _row_squared(x):
    return np.einsum("ij,ij->i", x, x)


def _principal_axis(centered, rng):
    axis = rng.standard_normal(centered.shape[1])
    for _ in range(8):
        updated = centered.T @ (centered @ axis)
        norm = np.linalg.norm(updated)
        if norm == 0:
            return axis
        axis = updated / norm
    return axis


def _split_on_axis(centered, direction, total_distortion):
    members = len(centered)
    projected = centered @ direction
    order = np.argsort(projected, kind="stable")
    left_size = np.flatnonzero(np.diff(projected[order]) > 0) + 1
    if not len(left_size):
        return 1.0, -np.inf, order, 0
    right_size = members - left_size

    cumulative = centered[order]
    np.cumsum(cumulative, axis=0, out=cumulative)
    cumulative_squared = _row_squared(cumulative)[left_size - 1]
    gains = members * cumulative_squared / (left_size * right_size)
    ratios = np.maximum(0.0, 1.0 - gains / total_distortion)
    floor = 2.0 / members
    improvements = 0.5 * members * np.log((1.0 + floor) / (ratios + floor))


    standard_error_cost = 0.5 * np.log(members / left_size + members / right_size)
    scores = improvements - standard_error_cost
    best = int(np.argmax(scores))
    return float(ratios[best]), float(scores[best]), order, int(left_size[best])


def grow_standardized(x, *, seed=DEFAULT_SEED):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not len(x) or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty, finite standardized feature matrix")
    n, d = x.shape
    rng = np.random.default_rng(seed)
    structure_cost = 0.5 * np.log1p(n / d)
    pending = [np.arange(n)]
    leaves, history = [], []
    while pending:
        rows = pending.pop()
        points = x[rows]
        center = points.mean(axis=0)
        centered = points - center
        squared = _row_squared(centered)
        total_distortion = float(squared.sum())
        radius = np.sqrt(total_distortion / len(rows))


        floor = 2.0 / len(rows)
        max_improvement = 0.5 * len(rows) * np.log1p(1 / floor)
        if total_distortion <= EPS or max_improvement <= structure_cost + np.log(2.0):
            leaves.append((rows, center, radius))
            history.append(SplitRecord(len(rows), radius, 1.0, False))
            continue
        direction = _principal_axis(centered, rng)
        ratio, score, order, cut = _split_on_axis(centered, direction, total_distortion)
        accepted = cut != 0 and score > structure_cost
        history.append(SplitRecord(len(rows), radius, ratio, accepted))
        if accepted:
            pending.append(rows[order[cut:]])
            pending.append(rows[order[:cut]])
        else:
            leaves.append((rows, center, radius))

    leaves.sort(key=lambda leaf: int(leaf[0].min()))
    membership = np.empty(n, dtype=np.intp)
    for i, (rows, _, _) in enumerate(leaves):
        membership[rows] = i
    return GranularBalls(
        centers=np.stack([leaf[1] for leaf in leaves]),
        radii=np.asarray([leaf[2] for leaf in leaves]),
        sizes=np.asarray([len(leaf[0]) for leaf in leaves]),
        membership=membership,
        growth=tuple(history),
    )


def grow_granular_balls(x, *, seed=DEFAULT_SEED, threads=1):
    with threadpool_limits(limits=threads):
        return grow_standardized(prepare_samples(x), seed=seed)


def clustering_scores(y, z):
    _, a = np.unique(np.asarray(y).astype(str), return_inverse=True)
    _, b = np.unique(z, return_inverse=True)
    table = np.zeros((a.max()+1, b.max()+1), dtype=int)
    np.add.at(table, (a, b), 1)
    r, c = linear_sum_assignment(-table)
    return dict(ACC=float(table[r, c].sum()/len(y)),
                ARI=float(adjusted_rand_score(a, b)),
                NMI=float(normalized_mutual_info_score(a, b)))


@dataclass(frozen=True)
class DensityPeakResult:
    labels: np.ndarray
    ball_labels: np.ndarray
    balls: GranularBalls
    density: np.ndarray
    local_peaks: int
    initial_regions: int
    neighbor_rank: int


def _adaptive_neighbor_rank(order):
    m = len(order)
    reached = np.zeros(m, dtype=bool)
    uncovered = m
    for rank, new_neighbors in enumerate(order.T, start=1):
        reached[new_neighbors] = True
        remaining = m - np.count_nonzero(reached)
        if remaining == 0 or remaining == uncovered:
            return rank
        uncovered = remaining
    return m - 1


def _ball_neighborhoods(balls):
    size = balls.sizes.astype(float)
    m = len(size)
    index = np.arange(m)
    distance_sq = cdist(balls.centers, balls.centers, 'sqeuclidean')
    np.fill_diagonal(distance_sq, np.inf)
    by_distance = np.argsort(distance_sq, axis=1, kind='stable')[:, :-1]
    rank = _adaptive_neighbor_rank(by_distance)
    positive = distance_sq[(distance_sq > 0) & np.isfinite(distance_sq)]

    floor = np.finfo(float).eps * (np.median(positive) if positive.size else 1.0)
    inner_sq = np.maximum(distance_sq[index, by_distance[:, 0]], floor)
    outer_sq = np.maximum(distance_sq[index, by_distance[:, rank - 1]], floor)
    local_scale_sq = np.sqrt(inner_sq * outer_sq)
    np.fill_diagonal(distance_sq, 0.0)

    neighborhood = distance_sq <= outer_sq[:, None]


    pooled_sq = ((distance_sq + np.square(balls.radii)) * neighborhood) @ size
    pooled_sq /= neighborhood @ size
    density = 1.0 / np.sqrt(np.maximum(pooled_sq, floor))

    local = distance_sq <= local_scale_sq[:, None]
    local |= local.T
    np.fill_diagonal(local, False)
    joint_scale_sq = np.sqrt(local_scale_sq[:, None] * local_scale_sq[None, :])
    affinity = np.exp(-distance_sq / joint_scale_sq)
    affinity *= size[:, None] * size[None, :] / size.mean()
    np.fill_diagonal(affinity, 0.0)
    return distance_sq, density, local, affinity, rank


def _uphill_regions(distance_sq, density, local, n_clusters):
    indices = np.arange(len(density))
    order = np.lexsort((indices, -density))
    position = np.argsort(order)
    higher = position[:, None] > position[None, :]
    uphill = np.where(local & higher, distance_sq, np.inf)
    parent = np.argmin(uphill, axis=1)
    cost = uphill[indices, parent]
    follows_parent = np.isfinite(cost)
    peaks = len(density) - np.count_nonzero(follows_parent)
    if peaks < n_clusters:

        non_peaks = indices[follows_parent]
        remove = np.argsort(-cost[non_peaks], kind='stable')[:n_clusters - peaks]
        follows_parent[non_peaks[remove]] = False

    root = np.empty(len(density), dtype=np.intp)
    for i in order:
        root[i] = root[parent[i]] if follows_parent[i] else i
    regions = np.unique(root, return_inverse=True)[1]
    return regions, peaks


def _merge_regions(regions, affinity, distance_sq, n_clusters):
    n_regions = int(regions.max()) + 1
    if n_regions == n_clusters:
        return regions

    indicators = np.eye(n_regions)[regions]
    links = indicators.T @ affinity @ indicators
    volume = links.sum(axis=1)


    volume = np.maximum(volume, np.finfo(float).tiny)
    nearest_between = np.full((n_regions, n_regions), np.inf)
    np.minimum.at(nearest_between, (regions[:, None], regions[None, :]), distance_sq)
    active = np.ones(n_regions, dtype=bool)
    merged = regions.copy()
    for _ in range(n_regions - n_clusters):
        inside = links.diagonal()
        before = inside / volume
        after = (inside[:, None] + inside + 2.0 * links) / (volume[:, None] + volume)
        gain = after - (before[:, None] + before)
        eligible = active[:, None] & active[None, :]
        np.fill_diagonal(eligible, False)
        gain[~eligible] = -np.inf
        i, j = np.unravel_index(np.argmax(gain), gain.shape)
        if gain[i, j] == 0.0:
            tied = eligible & (gain == gain[i, j])
            tie_distance = np.where(tied, nearest_between, np.inf)
            i, j = np.unravel_index(np.argmin(tie_distance), gain.shape)

        links[i] += links[j]
        links[:, i] += links[:, j]
        nearest_between[i] = np.minimum(nearest_between[i], nearest_between[j])
        nearest_between[:, i] = np.minimum(nearest_between[:, i], nearest_between[:, j])
        volume[i] += volume[j]
        merged[merged == j] = i
        active[j] = False
    return np.unique(merged, return_inverse=True)[1]


def _fit_balls(balls, n_clusters):
    m = len(balls.sizes)
    if not isinstance(n_clusters, (int, np.integer)) or not 1 <= n_clusters <= m:
        raise ValueError(f"n_clusters must be an integer from 1 to the number of balls ({m})")
    if m == 1:
        return DensityPeakResult(np.zeros(len(balls.membership), dtype=np.intp),
                                 np.zeros(1, dtype=np.intp), balls, np.ones(1), 1, 1, 0)
    distance_sq, density, local, affinity, rank = _ball_neighborhoods(balls)
    regions, peaks = _uphill_regions(distance_sq, density, local, n_clusters)
    labels = _merge_regions(regions, affinity, distance_sq, n_clusters)
    return DensityPeakResult(labels[balls.membership], labels, balls, density,
                             peaks, len(np.unique(regions)), rank)


def fit_principal_direction_dpc(x, n_clusters, *, seed=DEFAULT_SEED, threads=1):
    with threadpool_limits(limits=threads):
        balls = grow_standardized(prepare_samples(x), seed=seed)
        return _fit_balls(balls, n_clusters)


def main():
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--clusters", type=int, required=True)
    parser.add_argument("--label-column", choices=("none", "first", "last"), default="none")
    parser.add_argument("--no-header", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("cluster_assignments.csv"))
    args = parser.parse_args()

    frame = pd.read_csv(args.input, header=None if args.no_header else 0,
                        encoding="utf-8-sig", na_values=["?", "？"], low_memory=False)
    labels = None
    if args.label_column != "none":
        column = 0 if args.label_column == "first" else -1
        labels = frame.iloc[:, column].to_numpy()
        frame = frame.drop(columns=frame.columns[column])
    result = fit_principal_direction_dpc(frame.to_numpy(dtype=float), args.clusters,
                                        seed=args.seed, threads=args.threads)
    assignments = pd.DataFrame({"row": np.arange(len(frame)),
                                "ball_id": result.balls.membership,
                                "cluster": result.labels})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"{len(result.balls.sizes)} balls, {result.local_peaks} local peaks, "
          f"{len(np.unique(result.labels))} clusters")
    if labels is not None:
        for name, value in clustering_scores(labels, result.labels).items():
            print(f"{name}={value:.6f}")


if __name__ == "__main__":
    main()
