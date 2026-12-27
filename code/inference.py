"""
Cluster bootstrap over cards or entities, jointly with the training seeds.

For a positive i, the weighted counts of positives and negatives ranked at or above it are linear in the cluster
weights, so one matrix product per trained model gives the average precision of every replicate exactly.
"""
import numpy as np
import torch

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def weights(n_clusters, B, seed, dev=DEV, chunk=1000):
    """Poisson(1) cluster weights, generated in chunks of replicates; the same seed gives the same replicates."""
    g = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(0, B, chunk):
        yield torch.poisson(torch.ones(chunk, n_clusters, device=dev), generator=g)


class Ranked:
    """Positives of one score vector with, for each, the per-cluster counts of rows ranked at or above it."""

    def __init__(self, score, y, cluster, n_clusters, dev=DEV):
        s = torch.as_tensor(np.asarray(score), device=dev, dtype=torch.float64)
        y = torch.as_tensor(np.asarray(y), device=dev).bool()
        c = torch.as_tensor(np.asarray(cluster), device=dev).long()
        ps, o = s[y].sort(descending=True)
        self.pc = c[y][o]
        P = len(ps)
        # index of the first positive (in descending order) whose score does not exceed that of the row
        first = torch.searchsorted(-ps, -s)
        keep = first < P
        key = first[keep] * n_clusters + c[keep]
        k, cnt = torch.unique(key, return_counts=True)
        self.gap = torch.sparse_coo_tensor(torch.stack([k // n_clusters, k % n_clusters]), cnt.float(), (P, n_clusters)).coalesce().to_sparse_csr()
        kp = first[y] * n_clusters + c[y]
        k, cnt = torch.unique(kp, return_counts=True)
        self.gap_pos = torch.sparse_coo_tensor(torch.stack([k // n_clusters, k % n_clusters]), cnt.float(), (P, n_clusters)).coalesce().to_sparse_csr()
        # rows tied with a positive must all be counted: move each positive to the end of its tie group
        self.end = torch.searchsorted(-ps, -ps, right=True) - 1

    def ap(self, W):
        """Average precision for each row of cluster weights."""
        n = (self.gap @ W.T).cumsum(0)[self.end].double()
        t = (self.gap_pos @ W.T).cumsum(0)[self.end].double()
        w = W.T[self.pc].double()
        return ((w * t / n.clamp(min=1e-9)).sum(0) / w.sum(0)).T


def bootstrap(scores, y, cluster, B=20000, seed=7, n_clusters=None):
    """scores: model -> list of score vectors, or functions that load them (one per seed). Returns model -> array (B, seeds) and point values."""
    # with n_clusters the ids are used as they are, so that test sets sharing clusters get the same weights
    cl = np.unique(np.asarray(cluster), return_inverse=True)[1] if n_clusters is None else np.asarray(cluster)
    K = n_clusters or int(cl.max()) + 1
    ranked = {m: [Ranked(s() if callable(s) else s, y, cl, K) for s in v] for m, v in scores.items()}
    one = torch.ones(1, K, device=DEV)
    point = {m: np.array([float(r.ap(one)[0]) for r in v]) for m, v in ranked.items()}
    boot = {m: [] for m in scores}
    # clusters without a positive near the top matter only through sums, but are kept: the product is cheap
    for W in weights(K, B, seed, chunk=min(1000, max(50, int(2.5e8 // K)))):
        for m, v in ranked.items():
            boot[m].append(torch.stack([r.ap(W) for r in v], 1).cpu().numpy())
    return point, {m: np.concatenate(b)[:B] for m, b in boot.items()}


def seed_draws(n_seeds, B, seed=11):
    """Multinomial seed weights: every replicate resamples the training seeds with replacement."""
    return np.random.default_rng(seed).multinomial(n_seeds, np.ones(n_seeds) / n_seeds, size=B) / n_seeds


def summary(point, boot, draws):
    if boot.shape[1] not in (1, draws.shape[1]):
        draws = seed_draws(boot.shape[1], len(boot))
    d = (boot * draws).sum(1) if boot.shape[1] > 1 else boot[:, 0]
    return {'mean': float(point.mean()), 'min': float(point.min()), 'max': float(point.max()),
            'sd': float(point.std(ddof=1)) if len(point) > 1 else None,
            'ci95': [float(x) for x in np.nanpercentile(d, [2.5, 97.5])]}


def compare(a, b, pa, pb, draws):
    """Difference a - b of seed means. a, b: bootstrap arrays; a single-model reference is repeated over seeds."""
    n = max(a.shape[1], b.shape[1])
    a, b = (np.repeat(x, n, 1) if x.shape[1] == 1 else x for x in (a, b))
    pa, pb = (np.repeat(x, n) if len(x) == 1 else x for x in (pa, pb))
    n = min(a.shape[1], b.shape[1])  # seeds are stored in the same order, so the first n are shared
    a, b, pa, pb = a[:, :n], b[:, :n], pa[:n], pb[:n]
    if n not in (1, draws.shape[1]):
        draws = seed_draws(n, len(a))
    d = a - b
    D = (d * draws).sum(1) if n > 1 else d[:, 0]
    D = D[~np.isnan(D)]
    B = len(D)
    p = min(1.0, 2 * min((1 + (D <= 0).sum()) / (B + 1), (1 + (D >= 0).sum()) / (B + 1)))
    diff = pa - pb
    return {'diff': float(diff.mean()), 'ci95': [float(x) for x in np.percentile(D, [2.5, 97.5])], 'p': float(p),
            'seeds_favouring': int((diff > 0).sum()), 'seeds': int(n)}


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate(np.minimum(1, (len(p) - np.arange(len(p))) * p[o]))
    out = np.empty(len(p))
    out[o] = adj
    return out


if __name__ == '__main__':
    # brute-force check: replicates equal scikit-learn's average precision with expanded cluster weights, ties included
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(0)
    n = 30000
    cl = rng.integers(0, 700, n)
    y = (rng.random(n) < 0.02 + 0.05 * (cl < 30)).astype(int)
    s = np.round(rng.random(n) + 0.4 * y, 2)
    r = Ranked(s, y, cl, 700)
    W = next(weights(700, 1000, 3))
    mine = r.ap(W).cpu().numpy()
    w = W.cpu().numpy()
    for i in range(20):
        assert abs(mine[i] - average_precision_score(y, s, sample_weight=w[i][cl])) < 1e-6, i
    print('bootstrap check passed')
