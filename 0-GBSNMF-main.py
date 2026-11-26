import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def prepare(X):
    X = np.asarray(X, dtype=float)
    return SimpleImputer(strategy='median', keep_empty_features=True).fit_transform(X)

def neighborhood(X, neighbors=24):
    n, q = (len(X), min(int(neighbors), len(X) - 1))
    search = NearestNeighbors(n_jobs=1).fit(X)
    width = q
    distances, indices = search.kneighbors(n_neighbors=width)
    while width < n - 1 and np.any((distances > 0).sum(1) < q):
        width = min(n - 1, 2 * width)
        distances, indices = search.kneighbors(n_neighbors=width)
    positive = distances > 0
    keep = ~positive | (np.cumsum(positive, axis=1) <= q)
    rows, cols = (np.repeat(np.arange(n), width)[keep.ravel()], indices[keep])
    directed = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    mutual = directed.minimum(directed.T).tocsr()
    dist = sparse.csr_matrix((distances[keep], (rows, cols)), shape=(n, n))
    edges = sparse.triu(directed.maximum(directed.T), k=1, format='coo')
    dist = dist.maximum(dist.T)
    edge_d = np.asarray(dist[edges.row, edges.col]).ravel()
    values = distances[positive]
    floor = max(float(np.median(values)) * 1e-09, 1e-12) if len(values) else 1e-12
    positive_counts = positive.sum(axis=1)
    scale_positions = np.minimum(width - positive_counts + q - 1, width - 1)
    scales = distances[np.arange(n), scale_positions]
    missing_scales = positive_counts == 0
    if missing_scales.any():
        scales = scales.astype(np.result_type(scales.dtype, float), copy=False)
        scales[missing_scales] = floor
    scales = np.maximum(scales, floor)
    s1, s2 = (scales[edges.row], scales[edges.col])
    weights = np.exp(-edge_d ** 2 / (s1 * s2))
    counts = np.diff(directed.indptr)
    for start in range(0, len(weights), 2048):
        end = min(start + 2048, len(weights))
        r, c = (edges.row[start:end], edges.col[start:end])
        common = np.asarray(directed[r].multiply(directed[c]).sum(1)).ravel()
        support = (common + 1) / np.sqrt((counts[r] + 1) * (counts[c] + 1))
        weights[start:end] *= support
    weights *= (np.minimum(s1, s2) / np.maximum(s1, s2)) ** 2
    rows = np.concatenate((edges.row, edges.col))
    cols = np.concatenate((edges.col, edges.row))
    A = sparse.csr_matrix((np.tile(weights, 2), (rows, cols)), shape=(n, n))
    A.eliminate_zeros()
    return (A, mutual)

def clique_balls(A, mutual):
    A = A.tocsr()
    used, balls = (np.zeros(A.shape[0], bool), [])
    order = np.lexsort((np.arange(len(used)), -np.asarray(A.sum(1)).ravel()))
    sets = [set(mutual.indices[mutual.indptr[i]:mutual.indptr[i + 1]]) for i in range(len(used))]
    for seed in order:
        if used[seed]:
            continue
        candidates = mutual.indices[mutual.indptr[seed]:mutual.indptr[seed + 1]]
        left, right = A.indptr[seed:seed + 2]
        _, edge_indices, candidate_indices = np.intersect1d(A.indices[left:right], candidates, assume_unique=True, return_indices=True)
        weights = np.zeros(candidates.size, dtype=A.dtype)
        weights[candidate_indices] = A.data[left + edge_indices]
        members = [seed]
        for j in candidates[np.argsort(-weights, kind='stable')]:
            if not used[j] and all((k in sets[j] for k in members)):
                members.append(j)
        ix = np.asarray(members, dtype=int)
        balls.append(ix)
        used[ix] = True
    return balls

def membership(balls, n):
    ids = np.empty(n, dtype=int)
    for b, ix in enumerate(balls):
        ids[ix] = b
    H = sparse.csr_matrix((np.ones(n), (np.arange(n), ids)), shape=(n, len(balls)))
    return (ids, H)

def overlap_ball_graph(W, centers, radii):
    graph = W.copy()
    row_ids = np.repeat(np.arange(graph.shape[0]), np.diff(graph.indptr))
    edges = np.flatnonzero((row_ids != graph.indices) & (radii[row_ids] > 0) & (radii[graph.indices] > 0))
    for start in range(0, len(edges), 4096):
        batch = edges[start:start + 4096]
        i, j = (row_ids[batch], graph.indices[batch])
        radius_sum = radii[i] + radii[j]
        center_distance = np.linalg.norm(centers[i] - centers[j], axis=1)
        intersection = np.minimum(np.maximum(radius_sum - center_distance, 0.0), 2.0 * np.minimum(radii[i], radii[j]))
        graph.data[batch] *= 1.0 + intersection / radius_sum
    return graph

def symnmf(W, clusters, seed=42, n_init=5, max_iter=10000, tol=1e-05, *, warm_start=None, n_jobs=1):
    n = W.shape[0]
    degree = np.asarray(W.sum(1)).ravel()
    inv = np.zeros(n)
    inv[degree > 0] = 1 / np.sqrt(degree[degree > 0])
    S = (sparse.diags(inv) @ W @ sparse.diags(inv)).tocsr()
    norm2 = float(S.multiply(S).sum())
    affinity_sum = float(S.sum()) if warm_start is None else 0.0
    rng = np.random.RandomState(seed)

    def initializations():
        if warm_start is not None:
            reference, initial_pg = warm_start
            yield (0, reference.copy(), initial_pg)
            return
        for trial in range(n_init):
            B = rng.uniform(0.1, 1.0, size=(n, clusters))
            B *= np.sqrt(affinity_sum / float(np.sum(B.sum(0) ** 2)))
            yield (trial, B, None)

    def solve_trial(trial, B, initial_pg):
        if not B.flags.writeable:
            B = B.copy()
        work = np.empty((n, clusters), dtype=np.result_type(S.dtype, B.dtype))

        def evaluate(B):
            SB = S @ B
            gram = B.T @ B
            np.multiply(B, SB, out=work)
            f = 0.25 * (norm2 - 2 * float(np.sum(work)) + float(np.sum(gram * gram)))
            return (f, SB, gram)
        f, SB, gram = evaluate(B)
        g = B @ gram - SB
        if initial_pg is None:
            initial_pg = np.linalg.norm(np.where((B > 0) | (g < 0), g, 0))
        gradient_scale = max(initial_pg, 1e-15)
        candidate, delta = (np.empty_like(g), np.empty_like(g))
        step, last_g = (1.0, None)
        iteration = -1
        for iteration in range(max_iter):
            projected = np.where((B > 0) | (g < 0), g, 0)
            residual = float(np.linalg.norm(projected) / gradient_scale)
            if residual <= tol:
                break
            if last_g is not None:
                np.subtract(g, last_g, out=work)
                np.multiply(delta, work, out=work)
                denominator = float(np.sum(work))
                if denominator > 0:
                    np.multiply(delta, delta, out=work)
                    step = float(min(max(np.sum(work) / denominator, 1e-12), 100000000.0))
            slack = 1e-14 * max(abs(f), 1.0)
            for _ in range(80):
                np.multiply(step, g, out=candidate)
                np.subtract(B, candidate, out=candidate)
                np.maximum(candidate, 0, out=candidate)
                np.subtract(candidate, B, out=delta)
                nf, candidate_SB, candidate_gram = evaluate(candidate)
                np.multiply(g, delta, out=work)
                if nf <= f + 0.0001 * float(np.sum(work)) + slack:
                    break
                step *= 0.5
            else:
                raise RuntimeError('SymNMF线搜索失败')
            last_g = g
            B, candidate = (candidate, B)
            if candidate.dtype != B.dtype:
                candidate = np.empty_like(B)
            f = nf
            g = B @ candidate_gram - candidate_SB
        residual = float(np.linalg.norm(np.where((B > 0) | (g < 0), g, 0)) / gradient_scale)
        row = dict(trial=trial, objective=float(f), iterations=iteration + 1, converged=bool(residual <= tol), projected_gradient_residual=residual, projected_gradient_scale=float(initial_pg))
        return (f, B, row)
    jobs = min(n_jobs, n_init)
    if warm_start is None and jobs > 1:
        from joblib import Parallel, delayed, parallel_backend
        with parallel_backend('loky', inner_max_num_threads=1):
            solved = Parallel(n_jobs=jobs)((delayed(solve_trial)(*args) for args in initializations()))
    else:
        solved = (solve_trial(*args) for args in initializations())
    best, trials = (None, [])
    for f, B, row in solved:
        trials.append(row)
        if best is None or f < best[0]:
            best = (f, B, row)
    labels = best[1].argmax(1)
    return (labels, best[1], dict(selected=best[2], trials=trials, actual_clusters=len(np.unique(labels))))

class GranularBallSymNMF:

    def __init__(self, n_clusters=2, neighbors=24, random_state=42, *, n_jobs=1):
        self.n_clusters = int(n_clusters)
        self.neighbors = int(neighbors)
        self.random_state = int(random_state)
        self.n_jobs = int(n_jobs)

    def fit(self, X):
        X = prepare(X)
        X = StandardScaler().fit_transform(X)
        self.n_features_in_ = X.shape[1]
        A, mutual = neighborhood(X, self.neighbors)
        balls = clique_balls(A, mutual)
        ids, H = membership(balls, len(X))
        self.centers_ = np.array([X[ix].mean(0) for ix in balls])
        self.radii_ = np.array([np.linalg.norm(X[ix] - c, axis=1).max() for ix, c in zip(balls, self.centers_)])
        original_graph = (H.T @ A @ H).tocsr()
        degree = np.asarray(original_graph.sum(1)).ravel()
        W = overlap_ball_graph(original_graph, self.centers_, self.radii_)
        _, reference, original_info = symnmf(original_graph, self.n_clusters, self.random_state, n_jobs=self.n_jobs)
        warm_start = (reference, original_info['selected']['projected_gradient_scale'])
        ball_labels, factors, info = symnmf(W, self.n_clusters, self.random_state, warm_start=warm_start)
        info['initial_solve'] = original_info
        self.labels_ = ball_labels[ids]
        self.ball_labels_ = ball_labels
        self.ball_ids_ = ids
        self.balls_ = balls
        self.factors_ = factors
        self.optimization_ = info
        self.ball_adjacency_ = W
        self.adjacency_ = A
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_

def clustering_scores(y, z):
    _, a = np.unique(np.asarray(y).astype(str), return_inverse=True)
    _, b = np.unique(z, return_inverse=True)
    table = np.zeros((a.max() + 1, b.max() + 1), dtype=int)
    np.add.at(table, (a, b), 1)
    r, c = linear_sum_assignment(-table)
    return dict(ACC=float(table[r, c].sum() / len(y)), ARI=float(adjusted_rand_score(a, b)), NMI=float(normalized_mutual_info_score(a, b)))

def read_data(path, label_col=-1, header=True):
    frame = pd.read_csv(path, header=0 if header else None, encoding='utf-8-sig')
    col = int(label_col) % frame.shape[1]
    y = frame.iloc[:, col].to_numpy()
    X = frame.drop(columns=frame.columns[col]).apply(pd.to_numeric, errors='raise').to_numpy(float)
    return (X, y)


def run_benchmark(data_dir, output_dir, seeds=(42,), suite='all',
                  neighbors=24, names=None, *, n_jobs=1):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    items = json.loads((data_dir / 'data_manifest.json').read_text(encoding='utf-8'))
    rows = []

    with threadpool_limits(limits=1):
        for item in items:
            if suite != 'all' and item['suite'] != suite:
                continue
            if names and item['dataset'] not in names:
                continue

            path = data_dir / item['file']
            X, y = read_data(path, item['label_col'], item['header'])

            for seed in seeds:
                model = GranularBallSymNMF(
                    item['C'], neighbors, seed, n_jobs=n_jobs
                ).fit(X)
                scores = clustering_scores(y, model.labels_)

                row = {
                    'dataset': item['dataset'],
                    'suite': item['suite'],
                    'seed': int(seed),
                    'ACC': scores['ACC'],
                    'ARI': scores['ARI'],
                    'NMI': scores['NMI']
                }
                rows.append(row)

                print(
                    f"{item['dataset']}: "
                    f"ACC={scores['ACC']:.6f}, "
                    f"ARI={scores['ARI']:.6f}, "
                    f"NMI={scores['NMI']:.6f}",
                    flush=True
                )

                pd.DataFrame(rows).to_csv(
                    output_dir / 'all_runs.csv', index=False
                )

    summary = []
    results = pd.DataFrame(rows)

    for (dataset, dataset_suite), part in results.groupby(
        ['dataset', 'suite'], sort=False
    ):
        row = {
            'dataset': dataset,
            'suite': dataset_suite,
            'runs': len(part),
            'ACC_mean': float(part['ACC'].mean()),
            'ARI_mean': float(part['ARI'].mean()),
            'NMI_mean': float(part['NMI'].mean())
        }
        summary.append(row)

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(output_dir / 'summary.csv', index=False)

    print(
        f"Average: "
        f"ACC={summary_df['ACC_mean'].mean():.6f}, "
        f"ARI={summary_df['ARI_mean'].mean():.6f}, "
        f"NMI={summary_df['NMI_mean'].mean():.6f}",
        flush=True
    )

    return summary_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default=str(Path(__file__).resolve().parent))
    parser.add_argument('--output')
    parser.add_argument('--suite', choices=['all', 'real', 'artificial'], default='all')
    parser.add_argument('--names', nargs='+')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--neighbors', type=int, default=24)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--data')
    parser.add_argument('--clusters', type=int, default=2)
    parser.add_argument('--label-col', type=int, default=-1)
    parser.add_argument('--header', action='store_true')
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else Path(args.data_dir) / 'results'

    if args.data:
        X, y = read_data(args.data, args.label_col, args.header)
        with threadpool_limits(limits=1):
            model = GranularBallSymNMF(
                args.clusters, args.neighbors, args.seeds[0], n_jobs=args.jobs
            ).fit(X)
        scores = clustering_scores(y, model.labels_)
        print(
            f"ACC={scores['ACC']:.6f}, "
            f"ARI={scores['ARI']:.6f}, "
            f"NMI={scores['NMI']:.6f}"
        )
    else:
        run_benchmark(
            args.data_dir, output_dir, args.seeds, args.suite,
            args.neighbors, args.names, n_jobs=args.jobs
        )


if __name__ == '__main__':
    main()
