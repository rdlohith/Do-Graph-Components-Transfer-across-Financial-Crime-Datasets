"""
Secondary analyses, each with the cluster-and-seed bootstrap of the main experiment.
usage: python analyse_more.py NAME ... [--B 20000] [--only DATASET ...], where NAME is one of trans, trans_gates, rolling, nochip, gap, leak, tuned, crossed,
ablation, gates, transfer, added, future, stall, daily_cards, known_entities, graph_recent, recent_parts, address_history, fraud_runs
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
    pairs += [('hist', m) for m in ('xgb_tuned_attr', 'xgb_tuned_both', 'xgb_tuned_recent', 'mlp_struct', 'vgat')] + [('xgb_tuned_recent', 'xgb_tuned_attr'), ('xgb_tuned_recent', 'mlp_struct')]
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
    ms = ['mlp', 'mlp_struct', 'sage', 'sage_dir', 'gat', 'gat_struct', 'magat', 'vgat', 'xgb_tuned_attr', 'xgb_tuned_both', 'xgb_tuned_recent', 'hist']
    own = [(f'{m}@nochip', m) for m in ms]
    best = [('hist@nochip', f'{m}@nochip') for m in ms[:-1]] + [('xgb_tuned_recent@nochip', 'mlp_struct@nochip'), ('magat@nochip', 'gat_struct@nochip'), ('vgat@nochip', 'gat_struct@nochip'), ('vgat@nochip', 'mlp_struct@nochip')]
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


def transfer(B):
    """Does an effect on HI-Small exceed the same effect on another dataset? The test sets share nothing, so each gets its
    own cluster weights and seed draws, and the replicates of the two effects are subtracted."""
    pairs = [(m, 'mlp') for m in ('sage', 'sage_dir', 'gat')] + [('gat_struct', 'gat'), ('magat', 'gat_struct'), ('vgat', 'gat_struct')]
    eff, out = {}, {}
    for i, d in enumerate(('HI-Small', 'LI-Small', 'TabFormer', 'Elliptic')):
        recs = M.records(('main',), d)
        y, cluster = M.test_rows(d)
        sc = {m: [M.functools.partial(M.scores, recs[m][s]) for s in T.SEEDS] for m in {m for p in pairs for m in p}}
        point, boot = I.bootstrap(sc, y, cluster, B, seed=101 + i)
        w = I.seed_draws(10, B, seed=201 + i)
        mean = {m: (boot[m] * w).sum(1) for m in sc}
        for a, b in pairs:
            eff[d, a, b] = (point[a].mean() - point[b].mean(), mean[a] - mean[b], np.log(point[a].mean() / point[b].mean()), np.log(mean[a] / mean[b]))
    for a, b in pairs:
        for d in ('LI-Small', 'TabFormer', 'Elliptic'):
            x, z = eff['HI-Small', a, b], eff[d, a, b]
            out[f'{a}-{b}|{d}'] = {'absolute': two_sided(x[0] - z[0], x[1] - z[1]), 'log_ratio': two_sided(x[2] - z[2], x[3] - z[3])}
    return out


def two_sided(diff, D):
    D = D[~np.isnan(D)]
    n = len(D)
    return {'diff': float(diff), 'ci95': [float(x) for x in np.percentile(D, [2.5, 97.5])],
            'p': float(min(1.0, 2 * min((1 + (D <= 0).sum()) / (n + 1), (1 + (D >= 0).sum()) / (n + 1))))}


ADDED = {'AML': [('xgb_tuned_full', 'xgb_tuned_patterns'), ('xgb_tuned_full', 'xgb_tuned_both'), ('xgb_tuned_recent', 'xgb_tuned_patterns'),
                 ('hist', 'xgb_tuned_full'), ('hist', 'xgb_tuned_recent'), ('hist', 'xgb_tuned_all'), ('hist_patterns', 'xgb_tuned_all'), ('xgb_tuned_all', 'xgb_tuned_full')],
         'TabFormer': [('xgb_tuned_recent', 'xgb_tuned_attr'), ('hist', 'xgb_tuned_recent')],
         'Elliptic': [('xgb_tuned_recent', 'xgb_tuned_attr'), ('hist', 'xgb_tuned_recent'), ('hist', 'xgb_tuned_attr'), ('hist', 'xgb_tuned_agg'), ('hist', 'mlp')]}


def added(B, only=('HI-Small', 'LI-Small', 'TabFormer', 'Elliptic')):
    """Comparisons with the references that were added after the main experiment. finish_added gives them a Holm family of their own."""
    out = {}
    for d in only:
        pairs = ADDED.get(d, ADDED['AML'])
        recs, point, boot, _ = M.study(d, ('main', 'boost', 'deep'), B, models={m for p in pairs for m in p})
        draws = I.seed_draws(10, B)
        out[d] = {'models': M.model_table(recs, point, boot, draws), 'effects': M.effects(d, point, boot, draws, [('added', pairs)])}
    return out


def finish_added():
    """One Holm family for the added comparisons and the direct tests of transfer, and the same rows inside one family with the main ones."""
    path = lambda n: os.path.join(M.RES, f'{n}.json')
    a, t, m = (json.load(open(path(n))) for n in ('added', 'transfer', 'main'))
    rows = [r for d in ('HI-Small', 'LI-Small', 'TabFormer', 'Elliptic') for r in a[d]['effects']]
    rows += [t[k]['absolute'] for k in t if k.startswith('sage-mlp|')]
    for r, p, q in zip(rows, I.holm([r['p'] for r in rows]), I.holm([r['p'] for r in rows + m['effects']])):
        r['p_holm'], r['p_holm_joint'] = float(p), float(q)
    a['family'] = len(rows)
    joint = I.holm([r['p'] for r in m['effects'] + rows])[:len(m['effects'])]
    a['main_significant_jointly'] = int((joint < 0.05).sum())
    json.dump(a, open(path('added'), 'w'), indent=1)
    json.dump(t, open(path('transfer'), 'w'), indent=1)


def future(B):
    """The second planted leak: unlabelled follow-up transfers that only profiles and graph from all windows can show."""
    names, tags = ['mlp', 'sage', 'gat', 'vgat'], ['all', 'future1_train', 'future0.01_all', 'future0.1_all', 'future1_all']
    draws = I.seed_draws(3, B)
    _, point, boot, _ = M.study('Control', ('main', 'future'), B, seeds=T.SEEDS[:3], models=names + [f'{m}@{t}' for m in names for t in tags])
    return {'models': brief(point, boot, draws),
            'gain': {m: I.compare(boot[m], boot[m.split('@')[0]], point[m], point[m.split('@')[0]], draws) for m in point if '@' in m and '|' not in m}}


def stall(B):
    """TabFormer with a patience of 40 instead of 200 gradient steps, with the preliminary setting (batches of 32,768 with ten legitimate rows per fraud and a
    patience of six epochs, 42 steps), and without the skip connection of the attention layer."""
    names = ['mlp', 'gat', 'gat_struct', 'magat', 'vgat']
    tagged = [f'{m}@{t}' for m in names for t in ('p40', 'epoch', 'noskip') if (m, t) != ('mlp', 'noskip')]
    recs, point, boot, _ = M.study('TabFormer', ('main', 'stall'), B, models=names + tagged)
    draws = I.seed_draws(10, B)
    out = {'models': {**brief(point, boot, draws)}, 'change': {m: I.compare(boot[m], boot[m.split('@')[0]], point[m], point[m.split('@')[0]], draws) for m in tagged}}
    gate = [(f'{a}{t}', f'gat_struct{t}') for a in ('magat', 'vgat') for t in ('', '@p40', '@epoch', '@noskip')]
    out['gate'] = {f'{a}-{b}': I.compare(boot[a], boot[b], point[a], point[b], draws) for a, b in gate}
    for m in out['models']:
        out['models'][m].update(per_seed=[float(x) for x in point[m]], best_step=[recs[m][s]['best_step'] for s in T.SEEDS])
    return out


def daily_cards(B):
    """TabFormer with the graph frozen after training or refreshed every day, over the same five seeds and the same test rows."""
    y = M.test_rows('TabFormer')[0]
    start = len(y) - len(M.scores(M.records(('daily',), 'TabFormer')['mlp'][7]))
    print(f'first {start} test rows left out, {int(y[:start].sum())} frauds')
    draws, res, keep = I.seed_draws(5, B), {}, {}
    groups = M.EFFECTS + [('against an MLP with profiles', [('sage', 'mlp_struct'), ('sage_dir', 'mlp_struct')])]
    for c, e in (('frozen', 'main'), ('monthly', 'monthly'), ('daily', 'daily')):
        if not available(e, 'TabFormer'):
            continue
        _, point, boot, _ = M.study('TabFormer', (e,), B, models=CORE, seeds=FIVE, start=start)
        res[c], keep[c] = {'models': brief(point, boot, draws), 'effects': M.effects('TabFormer', point, boot, draws, groups)}, (point, boot)
    change = lambda a, b: {m: I.compare(keep[a][1][m], keep[b][1][m], keep[a][0][m], keep[b][0][m], draws) for m in CORE}
    # the whole gain, and its parts: monthly training steps on the frozen graph, then the fresher graph and profiles at scoring time
    res['gain'] = change('daily', 'frozen')
    if 'monthly' in keep:
        res.update(gain_training=change('monthly', 'frozen'), gain_scoring=change('daily', 'monthly'))
    return res


def graph_recent(B, only=('HI-Small', 'LI-Small', 'TabFormer', 'Elliptic')):
    """Models with and without a graph when all of them read the summary of recent transactions."""
    ms = ['mlp', 'mlp_struct', 'sage', 'sage_dir', 'gat_struct', 'magat', 'vgat']
    r = lambda m: f'{m}@recent'
    pairs = [(r(a), r(b)) for a, b in (('sage', 'mlp'), ('sage_dir', 'mlp'), ('mlp_struct', 'mlp'), ('sage', 'mlp_struct'), ('sage_dir', 'mlp_struct'), ('gat_struct', 'mlp_struct'),
                                       ('magat', 'mlp_struct'), ('vgat', 'mlp_struct'), ('magat', 'gat_struct'), ('vgat', 'gat_struct'))]
    pairs += [(r(m), m) for m in ms] + [(r(m), x) for m in ms for x in ('xgb_tuned_recent', 'hist')]
    out = {}
    for d in only:
        if not available('graph_recent', d):
            continue
        recs, point, boot, _ = M.study(d, ('main', 'boost', 'deep', 'graph_recent'), B, models=ms + [r(m) for m in ms] + ['xgb_tuned_recent', 'hist'], partial=True)
        draws = I.seed_draws(10, B)
        rows = M.effects(d, point, boot, draws, [('recent', pairs)])
        for x in rows:
            x.pop('ensemble')
        out[d] = {'models': brief(point, boot, draws), 'effects': {f'{x["a"]}-{x["b"]}': x for x in rows}}
    return out


def recent_parts(B, only=('TabFormer', 'HI-Small')):
    """Boosting on parts of the summary of recent transactions, with the parameters tuned for the whole summary."""
    out = {}
    for d in only:
        parts = [f'xgb_tuned_recent@{p}' for p in ('sender', 'receiver', 'content', 'timing')]
        recs, point, boot, _ = M.study(d, ('boost', 'parts'), B, models=['xgb_tuned_attr', 'xgb_tuned_both', 'xgb_tuned_recent'] + parts, seeds=T.SEEDS[:3], partial=True)
        draws = I.seed_draws(3, B)
        out[d] = {'models': brief(point, boot, draws),
                  'against_whole': {m: I.compare(boot[m], boot['xgb_tuned_recent'], point[m], point['xgb_tuned_recent'], draws) for m in parts if m in point}}
        if 'xgb_tuned_attr' in point:
            out[d]['against_attributes'] = {m: I.compare(boot[m], boot['xgb_tuned_attr'], point[m], point['xgb_tuned_attr'], draws) for m in parts if m in point}
    return out


def address_history(B):
    """Elliptic: share of the transactions of each class with an earlier transaction at one of their input or output addresses."""
    d = M.B.bdir('Elliptic')
    has = np.load(os.path.join(d, 'history.npz'))['rows'][:, :, 0] >= 0  # the latest one comes first
    out = {}
    for k in ('train', 'val', 'test'):
        node, y = (np.load(os.path.join(d, 'tx', f'{k}_{c}.npy')) for c in ('src', 'y'))
        out[k] = {c: {'transactions': int((y == v).sum()), 'input': float(has[node[y == v], 0].mean()), 'output': float(has[node[y == v], 1].mean()),
                      'either': float(has[node[y == v]].any(1).mean())} for c, v in (('licit', 0), ('illicit', 1))}
    return out


def fraud_runs(B, only=('HI-Small', 'LI-Small', 'TabFormer')):
    """Share of the test transactions of each class that follow a positive transaction of the same endpoint within an hour, a day and a week.
    Only describes the data; no model reads earlier labels."""
    import pandas as pd
    import deep
    out = {}
    for d in only:
        h, tx = deep.endpoints(d), os.path.join(M.B.bdir(d), 'tx')
        ys = [np.load(os.path.join(tx, f'{k}_y.npy')) for k in ('train', 'val', 'test')]
        y, t, first = np.concatenate(ys), np.asarray(h['ts']).astype(np.int64), len(ys[0]) + len(ys[1])
        out[d] = {}
        for side in ('s', 't'):
            q = pd.DataFrame({'e': np.asarray(h[side]).astype(np.int64), 't': t})[:len(y)]  # HI-Small has a tail after the test window
            past = q[y == 1].drop_duplicates().assign(last=lambda x: x['t'])
            q = q[first:].reset_index(drop=True)
            gap = q['t'] - pd.merge_asof(q, past, on='t', by='e', allow_exact_matches=False)['last']
            out[d][{'s': 'sender', 't': 'receiver'}[side]] = {c: {'transactions': int((ys[2] == v).sum()), **{str(m): float((gap[ys[2] == v] <= m).mean()) for m in (60, 1440, 10080)}}
                                                              for c, v in (('negative', 0), ('positive', 1))}
    return out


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


def known_entities(B):
    """Boosting with and without node profiles on test transactions with and without an endpoint that took part in laundering in the training window."""
    out = {}
    for d in ('HI-Small', 'LI-Small'):
        tx = os.path.join(M.B.bdir(d), 'tx')
        y, s, t = (np.load(os.path.join(tx, f'train_{c}.npy')) for c in ('y', 'src', 'dst'))
        illicit = np.unique(np.r_[s[y == 1], t[y == 1]])
        yt = M.test_rows(d)[0]
        hit = np.isin(np.load(os.path.join(tx, 'test_src.npy')), illicit) | np.isin(np.load(os.path.join(tx, 'test_dst.npy')), illicit)
        recs = M.records(('boost',), d)
        out[d] = {'illicit_known': int(yt[hit].sum()), 'illicit_new': int(yt[~hit].sum()), 'rows_known': int(hit.sum()), 'rows_new': int((~hit).sum())}
        for m in [m for m in ('xgb_tuned_both', 'xgb_tuned_patterns', 'xgb_tuned_full') if m in recs]:
            v = np.array([[T.N.average_precision(*T_tensors(M.scores(r)[k], yt[k])) for k in (hit, ~hit)] for r in recs[m].values()])
            out[d][m] = {'known': float(v[:, 0].mean()), 'new': float(v[:, 1].mean()), 'per_seed': v.tolist()}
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
        if w in ('added', 'transfer') and all(os.path.exists(os.path.join(M.RES, f'{n}.json')) for n in ('added', 'transfer')):
            finish_added()
        print(w, 'written', flush=True)
