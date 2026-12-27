"""
Secondary analyses, each with the cluster-and-seed bootstrap of the main experiment.
usage: python analyse_more.py trans|trans_gates|rolling|nochip|gap|leak|tuned|ablation|gates [--B 20000] [--only DATASET ...]
writes ../results/NAME.json; with --only, the other datasets in that file are kept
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


TRANS_CELLS = {'train/train': ('main', 'boost'), 'all/train': ('trans_all_train',), 'train/all': ('trans_train_all', 'trans_boost_all'),
               'all/all': ('trans_all_all', 'trans_boost_all')}


def trans(B, only=('HI-Small', 'LI-Small', 'TabFormer')):
    """Inductive scoring against test-period information in the graph, in the profiles, or in both."""
    out = {}
    for d in only:
        if not available('trans_all_all', d):
            continue
        draws, res, keep = I.seed_draws(5, B), {}, {}
        for c, exps in TRANS_CELLS.items():
            _, point, boot, _ = M.study(d, exps, B, models=CORE + ['xgb_both', 'xgb_tuned_both'], seeds=FIVE, partial=True)
            res[c], keep[c] = brief(point, boot, draws), (point, boot)
        p0, b0 = keep['train/train']
        diff = {c: {m: I.compare(b[m], b0[m], p[m], p0[m], draws) for m in p if m in p0 and not m.endswith('|ens')}
                for c, (p, b) in keep.items() if c != 'train/train'}
        out[d] = {'cells': res, 'against_inductive': diff}
    return out


def trans_gates(B, only=('HI-Small', 'LI-Small', 'TabFormer')):
    """Gated models against GAT with and without the profiles, under each way of building graph and profiles."""
    pairs = [('magat', 'gat'), ('vgat', 'gat'), ('gat_struct', 'gat'), ('magat', 'gat_struct'), ('vgat', 'gat_struct'), ('magat', 'mlp_struct'), ('vgat', 'mlp_struct')]
    ms, out = sorted({m for p in pairs for m in p}), {}
    for d in only:
        out[d] = {}
        for c, exps in TRANS_CELLS.items():
            _, point, boot, _ = M.study(d, exps[:1], B, models=ms, seeds=FIVE, partial=True)
            out[d][c] = {f'{a}-{b}': pair(point, boot, a, b) for a, b in pairs}
    return out


def rolling(B):
    """Five origins on TabFormer; cards keep their bootstrap weight in every window."""
    folds, P, Bt = {}, {}, {}
    pairs = [p for _, g in M.EFFECTS for p in g if set(p) <= set(CORE)]
    pairs += [('hist', m) for m in ('xgb_tuned_attr', 'xgb_tuned_both', 'mlp_struct', 'vgat')]
    for f in [f'roll{i}' for i in range(5)]:
        recs, point, boot, info = M.study(f, ('rolling', 'rolling_boost', 'rolling_deep'), B, n_clusters=6139, partial=True)
        folds[f] = {'data': info, 'models': brief(point, boot, I.seed_draws(5, B)), 'effects': {f'{a}-{b}': pair(point, boot, a, b) for a, b in pairs}}
        P[f], Bt[f] = point, boot
    return {'folds': folds, 'mean_effects': over_windows(P, Bt, pairs)}


def pair(point, boot, a, b):
    return I.compare(boot[a], boot[b], point[a], point[b], I.seed_draws(5, len(boot[a])))


def over_windows(P, Bt, pairs):
    """Mean difference over the windows; the same cards and seeds are drawn in each."""
    out = {}
    for a, b in pairs:
        n = min(len(P[f][m]) for f in P for m in (a, b))
        w = I.seed_draws(n, len(next(iter(Bt.values()))[a]))
        d = [P[f][a][:n].mean() - P[f][b][:n].mean() for f in P]
        D = np.mean([((Bt[f][a][:, :n] - Bt[f][b][:, :n]) * w).sum(1) for f in P], 0)
        out[f'{a}-{b}'] = {'diff': float(np.mean(d)), 'ci95': [float(x) for x in np.nanpercentile(D, [2.5, 97.5])],
                           'windows_favouring': int(sum(x > 0 for x in d)), 'windows': len(P), 'seeds': n}
    return out


def nochip(B):
    """The rolling windows and the main split with the chip and swipe indicators left out of the transaction attributes."""
    folds, P, Bt = {}, {}, {}
    ms = ['mlp', 'mlp_struct', 'sage_dir', 'gat', 'gat_struct', 'magat', 'vgat', 'xgb_tuned_attr', 'xgb_tuned_both', 'hist']
    own = [(f'{m}@nochip', m) for m in ms]
    best = [('hist@nochip', f'{m}@nochip') for m in ms[:-1]] + [('magat@nochip', 'gat_struct@nochip'), ('vgat@nochip', 'gat_struct@nochip'), ('vgat@nochip', 'mlp_struct@nochip')]
    for f in [f'roll{i}' for i in range(5)] + ['TabFormer']:
        exps = ('main', 'boost', 'deep', 'nochip') if f == 'TabFormer' else ('rolling', 'rolling_boost', 'rolling_deep', 'nochip')
        recs, point, boot, info = M.study(f, exps, B, models=ms + [a for a, _ in own], seeds=FIVE, n_clusters=6139, partial=True)
        folds[f] = {'data': info, 'models': brief(point, boot, I.seed_draws(5, B)), 'effects': {f'{a}-{b}': pair(point, boot, a, b) for a, b in own + best}}
        if f != 'TabFormer':
            P[f], Bt[f] = point, boot
    return {'folds': folds, 'mean_effects': over_windows(P, Bt, own + best)}


def gap(B, only=('HI-Small', 'LI-Small')):
    """Tail kept or removed, graph frozen or refreshed, pairs or transactions: PR-AUC and F1 on AMLworld."""
    out = {}
    for d in only:
        out[d] = {}
        for label, exps in (('frozen', ('main', 'boost', 'deep')), ('daily', ('daily',)), ('transaction', ('txgnn',))):
            for t, parts in (('without tail', ('test',)), ('with tail', ('test', 'tail'))):
                if not any(available(e, d) for e in exps):
                    continue
                keep = CORE + ['xgb_tuned_both', 'xgb_tuned_patterns', 'xgb_attr', 'hist', 'hist_patterns', 'tabm_patterns'] + [f'txgnn_{p}' for p in ('frozen', 'daily', 'published')]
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


def tuned(B, only=('HI-Small', 'LI-Small', 'TabFormer', 'Elliptic')):
    out = {}
    store = json.load(open(os.path.join(M.RES, 'neural_params.json')))
    for d in only:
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


def crossed(B):
    """Gate effect on TabFormer with both models at the same tuned configuration, for each model's configuration in turn."""
    ms = ('gat_struct', 'magat', 'vgat')
    name = lambda m, c: m if m == c else f'{m}@{c}_settings'
    _, point, boot, _ = M.study('TabFormer', ('tuned', 'crossed'), B, models=[name(m, c) for m in ms for c in ms])
    draws = I.seed_draws(10, B)
    out = {'models': brief(point, boot, draws), 'effects': {}, 'mean_effects': {}}
    for g in ('magat', 'vgat'):
        for c in ms:
            x, y = name(g, c), name('gat_struct', c)
            out['effects'][f'{g}|{c}'] = I.compare(boot[x], boot[y], point[x], point[y], draws)
        mean = lambda d, m: sum(d[name(m, c)] for c in ms) / len(ms)
        out['mean_effects'][g] = I.compare(mean(boot, g), mean(boot, 'gat_struct'), mean(point, g), mean(point, 'gat_struct'), draws)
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
            g = [x['gate'] for x in r.values() if 'gate' in x and np.isfinite(x['gate']['illicit_rel'])]
            if g:
                v = np.array([x['illicit_rel'] - x['other_rel'] for x in g])
                out.setdefault(d, {})[m] = {'mean': float(v.mean()), 'min': float(v.min()), 'max': float(v.max()), 'positive': int((v > 0).sum()), 'seeds': len(v),
                                            'raw_illicit': float(np.mean([x['illicit'] for x in g])), 'raw_other': float(np.mean([x['other'] for x in g]))}
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', nargs='+')
    ap.add_argument('--B', type=int, default=20000)
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    for w in a.what:
        path = os.path.join(M.RES, f'{w}.json')
        r = globals()[w](a.B, a.only) if a.only else globals()[w](a.B)
        if a.only and os.path.exists(path):
            r = {**json.load(open(path)), **r}
        json.dump(r, open(path, 'w'), indent=1)
        print(w, 'written', flush=True)
