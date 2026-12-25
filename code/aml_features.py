"""
Relational (graph-derived) entity features for AML transaction scoring.

The entity graph is built from a *history window* of transactions -- in the honest
protocol, every transaction in the training window regardless of label -- and
features are looked up for the sender and receiver of each scored transaction.
Nothing about a scored transaction's own label, or about any transaction after the
history window, enters its features.

Per-entity features (directed multigraph collapsed to unique directed pairs):
  out_deg, in_deg   unique counterparties sent to / received from
  deg               unique counterparties (either direction)
  out_tx, in_tx     transaction counts out / in
  clust             local clustering coefficient over <= 30 neighbours (undirected)
  hop2              unique 2-hop reach (<= 50 x 50 neighbours sampled), excl. 1-hop
  recip             reciprocated directed pairs (v->w and w->v): 2-cycles
  cyc3              directed 3-cycles v->w->x->v found among <= 50 x 20 sampled paths
  pagerank          directed PageRank (damping 0.85)
Neighbour subsampling uses evenly strided positions in each (ID-sorted) adjacency
list, which is deterministic and independent of labels.
"""
import time

import numba as nb
import numpy as np
import scipy.sparse as sp

NODE_FEATS = ['out_deg', 'in_deg', 'deg', 'out_tx', 'in_tx', 'clust', 'hop2', 'recip', 'cyc3', 'pagerank']
R_CORE = ['deg', 'clust', 'hop2', 'recip', 'cyc3']          # corrected N-Degree heuristics
R_EXT = ['out_deg', 'in_deg', 'out_tx', 'in_tx', 'pagerank']  # extension (fan-in/out, volume, global)


@nb.njit(cache=True)
def _bsearch(arr, lo, hi, val):
    while lo < hi:
        mid = (lo + hi) >> 1
        x = arr[mid]
        if x < val:
            lo = mid + 1
        elif x > val:
            hi = mid
        else:
            return True
    return False


@nb.njit(cache=True)
def _scatter(src, dst, n):
    E = src.shape[0]
    ptr = np.zeros(n + 1, np.int64)
    for i in range(E):
        ptr[src[i] + 1] += 1
    for v in range(n):
        ptr[v + 1] += ptr[v]
    pos = ptr[:-1].copy()
    idx = np.empty(E, np.int32)
    for i in range(E):
        s = src[i]
        idx[pos[s]] = dst[i]
        pos[s] += 1
    return ptr, idx


@nb.njit(parallel=True, cache=True)
def _sort_count(ptr, idx, n):
    cnt = np.zeros(n + 1, np.int64)
    for v in nb.prange(n):
        a, b = ptr[v], ptr[v + 1]
        if b - a > 1:
            idx[a:b] = np.sort(idx[a:b])
        u = 0
        for j in range(a, b):
            if j == a or idx[j] != idx[j - 1]:
                u += 1
        cnt[v + 1] = u
    return cnt


@nb.njit(parallel=True, cache=True)
def _compact(ptr, idx, uptr, n):
    U = uptr[n]
    uidx = np.empty(U, np.int32)
    ucnt = np.empty(U, np.int32)
    for v in nb.prange(n):
        a, b = ptr[v], ptr[v + 1]
        k = uptr[v] - 1
        for j in range(a, b):
            if j == a or idx[j] != idx[j - 1]:
                k += 1
                uidx[k] = idx[j]
                ucnt[k] = 1
            else:
                ucnt[k] += 1
    return uidx, ucnt


def unique_csr(src, dst, n):
    ptr, idx = _scatter(src, dst, n)
    cnt = _sort_count(ptr, idx, n)
    uptr = np.cumsum(cnt)
    uidx, ucnt = _compact(ptr, idx, uptr, n)
    return uptr, uidx, ucnt


@nb.njit(cache=True)
def _transpose(uptr, uidx, ucnt, n):
    U = uidx.shape[0]
    tptr = np.zeros(n + 1, np.int64)
    for k in range(U):
        tptr[uidx[k] + 1] += 1
    for v in range(n):
        tptr[v + 1] += tptr[v]
    pos = tptr[:-1].copy()
    tidx = np.empty(U, np.int32)
    tcnt = np.empty(U, np.int32)
    for v in range(n):
        for k in range(uptr[v], uptr[v + 1]):
            w = uidx[k]
            tidx[pos[w]] = v
            tcnt[pos[w]] = ucnt[k]
            pos[w] += 1
    return tptr, tidx, tcnt


@nb.njit(parallel=True, cache=True)
def _merge_count(optr, oidx, iptr, iidx, n):
    deg = np.zeros(n + 1, np.int64)
    for v in nb.prange(n):
        i, b = optr[v], optr[v + 1]
        j, d = iptr[v], iptr[v + 1]
        u = 0
        while i < b or j < d:
            if j >= d or (i < b and oidx[i] < iidx[j]):
                i += 1
            elif i >= b or iidx[j] < oidx[i]:
                j += 1
            else:
                i += 1
                j += 1
            u += 1
        deg[v + 1] = u
    return deg


@nb.njit(parallel=True, cache=True)
def _merge_fill(optr, oidx, iptr, iidx, gptr, n):
    gidx = np.empty(gptr[n], np.int32)
    for v in nb.prange(n):
        i, b = optr[v], optr[v + 1]
        j, d = iptr[v], iptr[v + 1]
        k = gptr[v]
        while i < b or j < d:
            if j >= d or (i < b and oidx[i] < iidx[j]):
                gidx[k] = oidx[i]
                i += 1
            elif i >= b or iidx[j] < oidx[i]:
                gidx[k] = iidx[j]
                j += 1
            else:
                gidx[k] = oidx[i]
                i += 1
                j += 1
            k += 1
    return gidx


@nb.njit(parallel=True, cache=True)
def _node_features(optr, oidx, ocnt, iptr, icnt, gptr, gidx, n,
                   cap_clust, cap_h1, cap_h2, cap_c1, cap_c2):
    F = np.zeros((n, 9), np.float32)
    for v in nb.prange(n):
        a, b = optr[v], optr[v + 1]
        c, d = iptr[v], iptr[v + 1]
        g0, g1 = gptr[v], gptr[v + 1]
        F[v, 0] = b - a
        F[v, 1] = d - c
        F[v, 2] = g1 - g0
        s = 0
        for k in range(a, b):
            s += ocnt[k]
        F[v, 3] = s
        s = 0
        for k in range(c, d):
            s += icnt[k]
        F[v, 4] = s
        deg = g1 - g0
        if deg >= 2:
            m = min(deg, cap_clust)
            step = deg / m
            smp = np.empty(m, np.int32)
            for t in range(m):
                smp[t] = gidx[g0 + int(t * step)]
            links = 0
            for p in range(m):
                x = smp[p]
                xa, xb = gptr[x], gptr[x + 1]
                for q in range(p + 1, m):
                    if _bsearch(gidx, xa, xb, smp[q]):
                        links += 1
            F[v, 5] = links / (m * (m - 1) / 2.0)
        if deg >= 1:
            m1 = min(deg, cap_h1)
            step1 = deg / m1
            buf = np.empty(m1 * cap_h2, np.int32)
            nbuf = 0
            for t in range(m1):
                x = gidx[g0 + int(t * step1)]
                xa, xb = gptr[x], gptr[x + 1]
                dx = xb - xa
                if dx == 0:
                    continue
                m2 = min(dx, cap_h2)
                step2 = dx / m2
                for r in range(m2):
                    y = gidx[xa + int(r * step2)]
                    if y != v and not _bsearch(gidx, g0, g1, y):
                        buf[nbuf] = y
                        nbuf += 1
            if nbuf > 0:
                srt = np.sort(buf[:nbuf])
                u = 1
                for t in range(1, nbuf):
                    if srt[t] != srt[t - 1]:
                        u += 1
                F[v, 6] = u
        r = 0
        for k in range(a, b):
            w = oidx[k]
            if _bsearch(oidx, optr[w], optr[w + 1], v):
                r += 1
        F[v, 7] = r
        od = b - a
        if od >= 1:
            m1 = min(od, cap_c1)
            step1 = od / m1
            cyc = 0
            for t in range(m1):
                w = oidx[a + int(t * step1)]
                wa, wb = optr[w], optr[w + 1]
                dw = wb - wa
                if dw == 0:
                    continue
                m2 = min(dw, cap_c2)
                step2 = dw / m2
                for q in range(m2):
                    x = oidx[wa + int(q * step2)]
                    if x != v and _bsearch(oidx, optr[x], optr[x + 1], v):
                        cyc += 1
            F[v, 8] = cyc
    return F


def pagerank(uptr, uidx, n, d=0.85, iters=60, tol=1e-10):
    data = np.ones(len(uidx), dtype=np.float32)
    A = sp.csr_matrix((data, uidx, uptr), shape=(n, n))
    outdeg = np.asarray(A.sum(axis=1)).ravel()
    inv = np.zeros(n, dtype=np.float64)
    nz = outdeg > 0
    inv[nz] = 1.0 / outdeg[nz]
    AT = A.T.tocsr()
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        dangling = r[~nz].sum()
        r_new = d * (AT @ (r * inv)) + (d * dangling + (1.0 - d)) / n
        if np.abs(r_new - r).sum() < tol:
            r = r_new
            break
        r = r_new
    return (r * n).astype(np.float32)  # scaled so the mean node has value 1


def entity_graph(src, dst, n):
    """src/dst: entity ids of history-window transactions (self-transfers removed)."""
    keep = src != dst
    src = np.ascontiguousarray(src[keep], dtype=np.int32)
    dst = np.ascontiguousarray(dst[keep], dtype=np.int32)
    optr, oidx, ocnt = unique_csr(src, dst, n)
    del src, dst
    iptr, iidx, icnt = _transpose(optr, oidx, ocnt, n)
    gcnt = _merge_count(optr, oidx, iptr, iidx, n)
    gptr = np.cumsum(gcnt)
    gidx = _merge_fill(optr, oidx, iptr, iidx, gptr, n)
    return {'optr': optr, 'oidx': oidx, 'ocnt': ocnt, 'iptr': iptr, 'iidx': iidx, 'icnt': icnt,
            'gptr': gptr, 'gidx': gidx, 'n': n}


def node_features(G, caps=(30, 50, 50, 50, 20), with_pagerank=True):
    t0 = time.time()
    F = _node_features(G['optr'], G['oidx'], G['ocnt'], G['iptr'], G['icnt'], G['gptr'], G['gidx'],
                       G['n'], *caps)
    pr = pagerank(G['optr'], G['oidx'], G['n']) if with_pagerank else np.zeros(G['n'], np.float32)
    F = np.concatenate([F, pr[:, None]], axis=1)
    return F, time.time() - t0


def graph_stats(G):
    n_active = int(np.sum(np.diff(G['gptr']) > 0))
    return {'n_nodes_total': int(G['n']), 'n_nodes_active': n_active,
            'n_unique_directed_pairs': int(len(G['oidx'])), 'n_undirected_edges': int(len(G['gidx']) // 2),
            'n_transactions': int(G['ocnt'].sum())}


if __name__ == '__main__':
    # brute-force check on a random small multigraph
    rng = np.random.default_rng(1)
    n = 300
    src = rng.integers(0, n, 3000).astype(np.int32)
    dst = rng.integers(0, n, 3000).astype(np.int32)
    G = entity_graph(src, dst, n)
    F, _ = node_features(G, caps=(10**6, 10**6, 10**6, 10**6, 10**6))
    E = {(int(s), int(d)) for s, d in zip(src, dst) if s != d}
    out = {v: {d for s, d in E if s == v} for v in range(n)}
    inn = {v: {s for s, d in E if d == v} for v in range(n)}
    und = {v: out[v] | inn[v] for v in range(n)}
    for v in range(n):
        assert F[v, 0] == len(out[v]) and F[v, 1] == len(inn[v]) and F[v, 2] == len(und[v])
        assert F[v, 7] == sum(1 for w in out[v] if v in out[w])
        assert F[v, 8] == sum(1 for w in out[v] for x in out[w] if x != v and v in out[x])
        h2 = set().union(*[und[x] for x in und[v]]) - und[v] - {v} if und[v] else set()
        assert F[v, 6] == len(h2), (v, F[v, 6], len(h2))
        nb_ = sorted(und[v])
        if len(nb_) >= 2:
            links = sum(1 for i in range(len(nb_)) for j in range(i + 1, len(nb_)) if nb_[j] in und[nb_[i]])
            assert abs(F[v, 5] - links / (len(nb_) * (len(nb_) - 1) / 2)) < 1e-5
    import networkx as nx
    Gx = nx.DiGraph()
    Gx.add_nodes_from(range(n))
    Gx.add_edges_from(E)
    pr = nx.pagerank(Gx, alpha=0.85, tol=1e-12, max_iter=500)
    assert max(abs(F[v, 9] / n - pr[v]) for v in range(n)) < 1e-6
    print('aml_features self-test passed', graph_stats(G))
