"""
Leak-free relational features for every scored transaction, under two refresh policies.

daily  : features for a transaction on day D come from the graph of ALL transactions
         on days < D (a nightly batch refresh, as deployed AML systems do).
static : features come from one graph frozen at the end of the training window.

The cumulative graph is maintained incrementally as a sorted array of unique directed
(sender, receiver) entity keys with transaction counts, so a daily refresh costs one
merge plus one feature pass rather than a rebuild from scratch.
"""
import time

import numba as nb
import numpy as np

import aml_features as AF

N_NODE = len(AF.NODE_FEATS)  # per entity; rows get sender + receiver blocks


@nb.njit(cache=True)
def _merge_keys(k1, c1, k2, c2):
    n1, n2 = k1.shape[0], k2.shape[0]
    out_k = np.empty(n1 + n2, np.int64)
    out_c = np.empty(n1 + n2, np.int32)
    i = j = t = 0
    while i < n1 or j < n2:
        if j >= n2 or (i < n1 and k1[i] < k2[j]):
            out_k[t] = k1[i]
            out_c[t] = c1[i]
            i += 1
        elif i >= n1 or k2[j] < k1[i]:
            out_k[t] = k2[j]
            out_c[t] = c2[j]
            j += 1
        else:
            out_k[t] = k1[i]
            out_c[t] = c1[i] + c2[j]
            i += 1
            j += 1
        t += 1
    return out_k[:t].copy(), out_c[:t].copy()


class CumulativeGraph:
    def __init__(self, n):
        self.n = n
        self.keys = np.empty(0, np.int64)
        self.cnts = np.empty(0, np.int32)

    def add(self, src, dst):
        src = np.asarray(src, dtype=np.int64)
        dst = np.asarray(dst, dtype=np.int64)
        keep = src != dst
        if not keep.any():
            return
        k, c = np.unique(src[keep] * self.n + dst[keep], return_counts=True)
        self.keys, self.cnts = _merge_keys(self.keys, self.cnts, k, c.astype(np.int32))

    def graph(self):
        n = self.n
        u = (self.keys // n).astype(np.int32)
        v = (self.keys % n).astype(np.int32)
        optr = np.zeros(n + 1, np.int64)
        np.cumsum(np.bincount(u, minlength=n), out=optr[1:])
        oidx, ocnt = v, self.cnts
        iptr, iidx, icnt = AF._transpose(optr, oidx, ocnt, n)
        gcnt = AF._merge_count(optr, oidx, iptr, iidx, n)
        gptr = np.cumsum(gcnt)
        gidx = AF._merge_fill(optr, oidx, iptr, iidx, gptr, n)
        return {'optr': optr, 'oidx': oidx, 'ocnt': ocnt, 'iptr': iptr, 'iidx': iidx, 'icnt': icnt,
                'gptr': gptr, 'gidx': gidx, 'n': n}


def day_starts(ts, lo, hi):
    """Row indices in [lo, hi) where a new day begins (ts sorted)."""
    days = np.asarray(ts[lo:hi], dtype=np.int64) // 1440
    change = np.nonzero(np.diff(days))[0] + 1
    return np.r_[0, change] + lo, days[np.r_[0, change]]


def row_node_features(d, n_ent, row_sets, mode, hist_lo, hist_hi, static_end, verbose=True):
    """
    row_sets: dict name -> sorted int64 row indices (all inside [hist_lo, hist_hi)).
    Returns dict name -> float32 array (len(idx), 2*N_NODE): sender block then receiver block,
    plus timing information.
    """
    out = {k: np.zeros((len(v), 2 * N_NODE), np.float32) for k, v in row_sets.items()}
    info = {'mode': mode, 'snapshots': 0, 'seconds': 0.0}
    t0 = time.time()

    def fill(F, a, b):
        for name, idx in row_sets.items():
            lo_i, hi_i = np.searchsorted(idx, a), np.searchsorted(idx, b)
            if hi_i > lo_i:
                rows = idx[lo_i:hi_i]
                out[name][lo_i:hi_i, :N_NODE] = F[np.asarray(d['src_ent'][rows])]
                out[name][lo_i:hi_i, N_NODE:] = F[np.asarray(d['dst_ent'][rows])]

    if mode == 'static':
        cg = CumulativeGraph(n_ent)
        step = 20_000_000
        for a in range(hist_lo, static_end, step):
            b = min(static_end, a + step)
            cg.add(d['src_ent'][a:b], d['dst_ent'][a:b])
        F, _ = AF.node_features(cg.graph())
        fill(F, hist_lo, hist_hi)
        info['snapshots'] = 1
        info['graph'] = {'unique_pairs': int(len(cg.keys)), 'transactions': int(cg.cnts.sum())}
    elif mode == 'daily':
        starts, days = day_starts(d['ts'], hist_lo, hist_hi)
        ends = np.r_[starts[1:], hist_hi]
        cg = CumulativeGraph(n_ent)
        for s, e, day in zip(starts, ends, days):
            if len(cg.keys):
                F, _ = AF.node_features(cg.graph())
                fill(F, s, e)
                info['snapshots'] += 1
            # rows of this day get features from days < day; then the day joins the history
            cg.add(d['src_ent'][s:e], d['dst_ent'][s:e])
            if verbose:
                print(f'    day {int(day)}: rows {e - s:,} | cumulative pairs {len(cg.keys):,} '
                      f'| {time.time() - t0:.0f}s', flush=True)
        info['graph_final'] = {'unique_pairs': int(len(cg.keys)), 'transactions': int(cg.cnts.sum())}
    else:
        raise ValueError(mode)
    info['seconds'] = round(time.time() - t0, 1)
    return out, info


if __name__ == '__main__':
    # incremental graph == batch graph check
    rng = np.random.default_rng(3)
    n = 500
    s = rng.integers(0, n, 20000)
    t = rng.integers(0, n, 20000)
    cg = CumulativeGraph(n)
    for a in range(0, 20000, 3000):
        cg.add(s[a:a + 3000], t[a:a + 3000])
    G1 = cg.graph()
    G2 = AF.entity_graph(s.astype(np.int32), t.astype(np.int32), n)
    for k in ('optr', 'oidx', 'ocnt', 'iptr', 'iidx', 'icnt', 'gptr', 'gidx'):
        assert np.array_equal(G1[k], G2[k]), k
    print('incremental graph matches batch graph')
