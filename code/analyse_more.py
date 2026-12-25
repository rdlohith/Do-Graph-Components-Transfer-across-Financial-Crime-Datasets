"""
Secondary analyses, each with the cluster-and-seed bootstrap of the main experiment.
usage: python analyse_more.py trans|rolling|gap|leak|tuned|ablation|gates [--B 20000]   writes ../results/NAME.json
"""
import argparse
import json
import os

import numpy as np

import analyse as M
import inference as I
import train as T

FIVE = T.SEEDS[:5]
CORE = T.CORE


def available(exp, name):
    return os.path.exists(os.path.join(T.RUNS, exp, f'{name}.jsonl'))


def brief(point, boot, draws):
    return {m: I.summary(point[m], boot[m], draws) for m in point if not m.endswith('|ens')}


def trans(B):
    """Inductive scoring against test-period information in the graph, in the profiles, or in both."""
    out = {}
    for d in ('HI-Small', 'LI-Small', 'TabFormer'):
        cells = {'train/train': ('main', 'boost'), 'all/train': ('trans_all_train',), 'train/all': ('trans_train_all', 'trans_boost_all'),
                 'all/all': ('trans_all_all', 'trans_boost_all')}
        if not available('trans_all_all', d):
            continue
        draws, res, keep = I.seed_draws(5, B), {}, {}
        for c, exps in cells.items():
            _, point, boot, _ = M.study(d, exps, B, models=CORE + ['xgb_both', 'xgb_tuned_both'], seeds=FIVE, partial=True)
            res[c], keep[c] = brief(point, boot, draws), (point, boot)
        p0, b0 = keep['train/train']
        diff = {c: {m: I.compare(b[m], b0[m], p[m], p0[m], draws) for m in p if m in p0 and not m.endswith('|ens')}
                for c, (p, b) in keep.items() if c != 'train/train'}
        out[d] = {'cells': res, 'against_inductive': diff,
                  'gate_effect': {c: I.compare(b['magat'], b['gat'], p['magat'], p['gat'], draws) for c, (p, b) in keep.items() if 'magat' in p}}
    return out


def rolling(B):
    """Five origins on TabFormer; cards keep their bootstrap weight in every window."""
    draws, folds, P, Bt = I.seed_draws(5, B), {}, {}, {}
    pairs = [p for _, g in M.EFFECTS for p in g if set(p) <= set(CORE)]
    for f in [f'roll{i}' for i in range(5)]:
        if not available('rolling', f):
            continue
        recs, point, boot, info = M.study(f, ('rolling', 'rolling_boost'), B, n_clusters=6139, partial=True)
        folds[f] = {'data': info, 'models': brief(point, boot, draws),
                    'effects': {f'{a}-{b}': I.compare(boot[a], boot[b], point[a], point[b], draws) for a, b in pairs}}
        P[f], Bt[f] = point, boot
    mean = {}
    for a, b in pairs:
        D = np.mean([((Bt[f][a] - Bt[f][b]) * draws).sum(1) for f in P], 0)
        mean[f'{a}-{b}'] = {'diff': float(np.mean([P[f][a].mean() - P[f][b].mean() for f in P])),
                            'ci95': [float(x) for x in np.nanpercentile(D, [2.5, 97.5])],
                            'windows_favouring': int(sum(P[f][a].mean() > P[f][b].mean() for f in P)), 'windows': len(P)}
    return {'folds': folds, 'mean_effects': mean}


def gap(B):
    """Tail kept or removed, graph frozen or refreshed, pairs or transactions: PR-AUC and F1 on AMLworld."""
    out = {}
    for d in ('HI-Small', 'LI-Small'):
        out[d] = {}
        for label, exps in (('frozen', ('main', 'boost')), ('daily', ('daily',)), ('transaction', ('txgnn',))):
            for t, parts in (('without tail', ('test',)), ('with tail', ('test', 'tail'))):
                if not any(available(e, d) for e in exps):
                    continue
                keep = CORE + ['xgb_tuned_both', 'xgb_tuned_patterns', 'xgb_attr'] + [f'txgnn_{p}' for p in ('frozen', 'daily', 'published')]
                recs, point, boot, info = M.study(d, exps, B, parts, keep, FIVE)
                draws = I.seed_draws(5, B)
                res = brief(point, boot, draws)
                y = M.test_rows(d, parts)[0]
                yv = M.test_rows(d, ('val',))[0]
                for m in res:
                    rs = [recs[m][s] for s in FIVE if s in recs[m]]
                    res[m]['f1'] = float(np.mean([T.f1_at_validation_threshold(*T_tensors(np.load(r['file'])['val'], yv, M.scores(r, parts), y)) for r in rs]))
                    rec = [T.alert_recall(*T_tensors(M.scores(r, parts), y)) for r in rs]
                    res[m]['recall'] = {k: float(np.mean([x[k] for x in rec])) for k in rec[0]}
                out[d][f'{label}, {t}'] = {'data': info, 'models': res}
                if label != 'transaction':
                    out[d][f'{label}, {t}']['effects'] = M.effects(d, point, boot, draws)
    return out


def T_tensors(*a):
    import torch
    return [torch.from_numpy(np.array(x)) for x in a]


def leak(B):
    """Gain over the clean control for the same seeds."""
    seeds = T.SEEDS[:3]
    draws = I.seed_draws(3, B)
    names = ['mlp', 'sage', 'gat', 'vgat']
    recs, point, boot, _ = M.study('Control', ('main', 'leak'), B, seeds=seeds,
                                   models=names + [f'{m}@{c}' for m in names for c in ('profile0.01', 'profile0.1', 'profile1', 'graph0.1', 'graph1')])
    return {'models': brief(point, boot, draws),
            'gain': {m: I.compare(boot[m], boot[m.split('@')[0]], point[m], point[m.split('@')[0]], draws) for m in point if '@' in m and '|' not in m}}


def tuned(B):
    out = {}
    store = json.load(open(os.path.join(M.RES, 'neural_params.json')))
    for d in ('HI-Small', 'LI-Small', 'TabFormer', 'Elliptic'):
        if not available('tuned', d):
            continue
        recs, point, boot, _ = M.study(d, ('tuned', 'boost'), B, models=['mlp_struct', 'sage_dir', 'gat_struct', 'magat', 'vgat', 'xgb_tuned_both', 'xgb_tuned_attr'])
        _, p0, b0, _ = M.study(d, ('main',), B, models=['mlp_struct', 'sage_dir', 'gat_struct', 'magat', 'vgat'])
        draws = I.seed_draws(10, B)
        pairs = [('magat', 'gat_struct'), ('vgat', 'gat_struct'), ('vgat', 'mlp_struct'), ('magat', 'mlp_struct'), ('sage_dir', 'mlp_struct')]
        pairs += [(m, x) for m in ('mlp_struct', 'sage_dir', 'gat_struct', 'magat', 'vgat') for x in ('xgb_tuned_both', 'xgb_tuned_attr')]
        out[d] = {'models': brief(point, boot, draws),
                  'default': brief(p0, b0, draws),
                  'gain': {m: I.compare(boot[m], b0[m], point[m], p0[m], draws) for m in p0 if m in point and '|' not in m},
                  'effects': {f'{a}-{b}': I.compare(boot[a], boot[b], point[a], point[b], draws) for a, b in pairs if a in point and b in point},
                  'params': {m: store[f'{d}/{m}']['params'] for m in p0 if f'{d}/{m}' in store}}
    return out


def ablation(B):
    _, point, boot, _ = M.study('HI-Small', ('main', 'ablation'), B, models=['gat', 'gat@d1', 'gat@d3', 'magat', 'magat@raw'])
    draws = I.seed_draws(10, B)
    return {'models': brief(point, boot, draws),
            'effects': {f'{a}-{b}': I.compare(boot[a], boot[b], point[a], point[b], draws) for a, b in (('gat@d1', 'gat'), ('gat@d3', 'gat'), ('magat@raw', 'magat'))}}


def gates(B):
    """First-layer gate on pairs with an illicit training transaction, relative to the receiver's mean gate."""
    out = {}
    for d in M.DATASETS:
        for m, r in M.records(('main',), d).items():
            g = [x['gate'] for x in r.values() if 'gate' in x]
            if g:
                v = np.array([x['illicit_rel'] - x['other_rel'] for x in g])
                out.setdefault(d, {})[m] = {'mean': float(v.mean()), 'min': float(v.min()), 'max': float(v.max()), 'positive': int((v > 0).sum()), 'seeds': len(v),
                                            'raw_illicit': float(np.mean([x['illicit'] for x in g])), 'raw_other': float(np.mean([x['other'] for x in g]))}
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', nargs='+')
    ap.add_argument('--B', type=int, default=20000)
    a = ap.parse_args()
    for w in a.what:
        r = globals()[w](a.B)
        json.dump(r, open(os.path.join(M.RES, f'{w}.json'), 'w'), indent=1)
        print(w, 'written', flush=True)
