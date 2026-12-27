"""
Evaluation statistics shared by all six revised studies.

* Weighted average precision (PR-AUC) and ROC-AUC with tie handling identical to
  scikit-learn's step-function definitions. Weights implement inverse-probability
  weighting (IPW): when legitimate rows are subsampled at rate r for tractability,
  giving each kept legitimate row weight 1/r recovers natural-prevalence metrics.
* Validation-selected decision thresholds (F1-optimal on the validation set) and the
  resulting weighted precision / recall / F1 on the test set.
* Poisson bootstrap (B resamples) for confidence intervals and paired one-sided
  tests. p-values use the (1 + #{d <= 0}) / (B + 1) convention, so the smallest
  reportable p-value is 1/(B+1) (about 0.0005 for B = 2000).
* Holm step-down adjustment for families of comparisons.
"""
import numpy as np
import numba as nb


@nb.njit(cache=True)
def _ap_roc_sorted(s, y, w):
    """s sorted descending; y in {0,1}; w >= 0. Returns (AP, ROC-AUC)."""
    n = s.shape[0]
    tot_p = 0.0
    tot_n = 0.0
    for i in range(n):
        if y[i] == 1:
            tot_p += w[i]
        else:
            tot_n += w[i]
    if tot_p <= 0.0 or tot_n <= 0.0:
        return np.nan, np.nan
    tp = 0.0
    fp = 0.0
    ap = 0.0
    auc = 0.0
    i = 0
    while i < n:
        gp = 0.0
        gn = 0.0
        j = i
        while j < n and s[j] == s[i]:
            if y[j] == 1:
                gp += w[j]
            else:
                gn += w[j]
            j += 1
        # ROC: positives in this group rank above all negatives seen later; ties count half
        auc += gp * (tot_n - fp - gn) + 0.5 * gp * gn
        tp += gp
        fp += gn
        if gp > 0.0:
            ap += gp * (tp / (tp + fp))
        i = j
    return ap / tot_p, auc / (tot_p * tot_n)


def _prep(scores, y, w=None):
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y).astype(np.int8)
    w = np.ones(len(y), dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    order = np.argsort(-scores, kind='stable')
    return scores[order], y[order], w[order], order


def ap_roc(scores, y, w=None):
    s, yy, ww, _ = _prep(scores, y, w)
    ap, auc = _ap_roc_sorted(s, yy, ww)
    return float(ap), float(auc)


@nb.njit(cache=True)
def _best_f1_threshold(s, y, w):
    tot_p = 0.0
    for i in range(s.shape[0]):
        if y[i] == 1:
            tot_p += w[i]
    tp = 0.0
    fp = 0.0
    best_f1 = -1.0
    best_thr = s[0]
    i = 0
    n = s.shape[0]
    while i < n:
        j = i
        while j < n and s[j] == s[i]:
            if y[j] == 1:
                tp += w[j]
            else:
                fp += w[j]
            j += 1
        if tp > 0:
            prec = tp / (tp + fp)
            rec = tp / tot_p
            f1 = 2 * prec * rec / (prec + rec)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = s[i]
        i = j
    return best_thr, best_f1


def best_f1_threshold(scores, y, w=None):
    """F1-optimal threshold (predict positive if score >= thr)."""
    s, yy, ww, _ = _prep(scores, y, w)
    thr, f1 = _best_f1_threshold(s, yy, ww)
    return float(thr), float(f1)


def prf_at(scores, y, thr, w=None):
    scores = np.asarray(scores)
    y = np.asarray(y).astype(bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    pred = scores >= thr
    tp = float(w[pred & y].sum())
    fp = float(w[pred & ~y].sum())
    fn = float(w[~pred & y].sum())
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    alert_rate = float(w[pred].sum() / w.sum())
    return {'precision': prec, 'recall': rec, 'f1': f1, 'alert_rate': alert_rate}


def recall_at_fpr(scores, y, fpr_target, w=None):
    """Recall at the largest threshold whose (weighted) FPR does not exceed fpr_target."""
    s, yy, ww, _ = _prep(scores, y, w)
    neg = (yy == 0)
    cfp = np.cumsum(ww * neg) / ww[neg].sum()
    ctp = np.cumsum(ww * (~neg)) / ww[~neg].sum()
    ends = np.r_[s[1:] != s[:-1], True]
    ok = ends & (cfp <= fpr_target)
    return float(ctp[ok].max()) if ok.any() else 0.0


@nb.njit(cache=True)
def _ap_roc_reweighted(s_sorted, y_sorted, order, w, m):
    """Same as _ap_roc_sorted, but weight of sorted row i is w[order[i]] * m[order[i]]."""
    n = s_sorted.shape[0]
    tot_p = 0.0
    tot_n = 0.0
    for i in range(n):
        wi = w[order[i]] * m[order[i]]
        if y_sorted[i] == 1:
            tot_p += wi
        else:
            tot_n += wi
    if tot_p <= 0.0 or tot_n <= 0.0:
        return np.nan, np.nan
    tp = 0.0
    fp = 0.0
    ap = 0.0
    auc = 0.0
    i = 0
    while i < n:
        gp = 0.0
        gn = 0.0
        j = i
        while j < n and s_sorted[j] == s_sorted[i]:
            wj = w[order[j]] * m[order[j]]
            if y_sorted[j] == 1:
                gp += wj
            else:
                gn += wj
            j += 1
        auc += gp * (tot_n - fp - gn) + 0.5 * gp * gn
        tp += gp
        fp += gn
        if gp > 0.0:
            ap += gp * (tp / (tp + fp))
        i = j
    return ap / tot_p, auc / (tot_p * tot_n)


@nb.njit(parallel=True, cache=True)
def _boot_many(s_sorted, y_sorted, orders, w, B, seed):
    n_models, n = s_sorted.shape
    out_ap = np.empty((B, n_models))
    out_auc = np.empty((B, n_models))
    for b in nb.prange(B):
        np.random.seed(seed + b)
        m = np.empty(n, np.int8)
        for i in range(n):
            m[i] = min(np.random.poisson(1.0), 127)
        for k in range(n_models):
            ap, auc = _ap_roc_reweighted(s_sorted[k], y_sorted[k], orders[k], w, m)
            out_ap[b, k] = ap
            out_auc[b, k] = auc
    return out_ap, out_auc


def bootstrap(models, y, w=None, B=2000, seed=12345, threads=None):
    """
    models: dict name -> score array (all aligned on the same evaluation rows).
    Returns per-model point estimates + 95% percentile CIs, and the raw bootstrap
    matrices for paired comparisons (same Poisson weights for every model in a
    replicate, so differences are paired).
    """
    names = list(models)
    y = np.asarray(y).astype(np.int8)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    scores = np.stack([np.asarray(models[k], dtype=np.float64) for k in names])
    orders = np.stack([np.argsort(-scores[k], kind='stable') for k in range(len(names))])
    s_sorted = np.take_along_axis(scores, orders, axis=1)
    y_sorted = y[orders]
    if threads:
        nb.set_num_threads(threads)
    bap, bauc = _boot_many(s_sorted, y_sorted, orders, w, B, seed)
    res = {}
    for k, name in enumerate(names):
        ap, auc = ap_roc(scores[k], y, w)
        res[name] = {'pr_auc': ap, 'roc_auc': auc,
                     'pr_auc_ci95': [float(np.nanpercentile(bap[:, k], 2.5)), float(np.nanpercentile(bap[:, k], 97.5))],
                     'roc_auc_ci95': [float(np.nanpercentile(bauc[:, k], 2.5)), float(np.nanpercentile(bauc[:, k], 97.5))]}
    return res, {'names': names, 'ap': bap, 'auc': bauc, 'B': B}


def paired(boot, a, b, metric='ap'):
    """One-sided test that model b beats model a; CI of (b - a)."""
    names = boot['names']
    M = boot[metric]
    d = M[:, names.index(b)] - M[:, names.index(a)]
    d = d[~np.isnan(d)]
    B = len(d)
    p_one = (1.0 + np.sum(d <= 0)) / (B + 1.0)
    p_two = min(1.0, 2.0 * min((1.0 + np.sum(d <= 0)) / (B + 1.0), (1.0 + np.sum(d >= 0)) / (B + 1.0)))
    return {'mean_diff': float(np.mean(d)), 'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            'p_one_sided': float(p_one), 'p_two_sided': float(p_two), 'B': int(B)}


def holm(pvals):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adj[idx] = running
    return adj.tolist()


def fmt_p(p, B=2000):
    """Format a bootstrap p-value without claiming more resolution than B allows."""
    floor = 1.0 / (B + 1.0)
    if p <= floor + 1e-12:
        return '$p<0.001$' if floor < 0.001 else f'$p\\le{floor:.3f}$'
    return f'$p={p:.3f}$' if p >= 0.001 else f'$p={p:.4f}$'


if __name__ == '__main__':
    # self-test against scikit-learn
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(0)
    for trial in range(5):
        n = 20000
        y = (rng.random(n) < 0.02).astype(int)
        s = np.round(rng.random(n) + y * 0.3, 2)  # many ties
        w = np.where(y == 1, 1.0, rng.choice([1.0, 5.0], n))
        ap, auc = ap_roc(s, y, w)
        ap_sk = average_precision_score(y, s, sample_weight=w)
        auc_sk = roc_auc_score(y, s, sample_weight=w)
        assert abs(ap - ap_sk) < 1e-9 and abs(auc - auc_sk) < 1e-9, (ap, ap_sk, auc, auc_sk)
    res, boot = bootstrap({'a': s, 'b': s + rng.normal(0, 0.05, n)}, y, w, B=200)
    print('self-test passed', res['a']['pr_auc'], res['a']['pr_auc_ci95'], paired(boot, 'b', 'a'))
    print(holm([0.01, 0.04, 0.03, 0.2]))
