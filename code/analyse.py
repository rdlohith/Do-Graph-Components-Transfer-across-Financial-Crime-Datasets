"""
Tables of the main experiment: seed means with cluster-and-seed bootstrap intervals, component effects with one joint
Holm adjustment over every dataset, and the same effects computed from seed-averaged predictions.
usage: python analyse.py [--B 20000] [--datasets ...]   writes ../results/main.json; datasets already in that file are kept
"""
import argparse
import functools
import json
import os
import time

import numpy as np

import bundles as B
import inference as I
import train as T

RES = os.path.dirname(T.RUNS)
DATASETS = ['HI-Small', 'LI-Small', 'TabFormer', 'Elliptic', 'Control']
EFFECTS = [('message passing', [(m, 'mlp') for m in ('gcn', 'gin', 'sage', 'sage_dir', 'gat')]),
           ('structural inputs', [('mlp_struct', 'mlp'), ('gat_struct', 'gat')]),
           ('gate', [('magat', 'gat_struct'), ('magat_reach', 'gat_struct'), ('magat_motif4', 'gat_struct'),
                     ('vgat', 'gat_struct'), ('vgat', 'magat'), ('magat_aux', 'magat')]),
           ('against plain attention', [('magat', 'gat'), ('vgat', 'gat')]),
           ('against an MLP with the same profiles', [(m, 'mlp_struct') for m in ('gat_struct', 'magat', 'vgat')]),
           ('against boosting', [(m, 'xgb_tuned_both') for m in ('mlp_struct', 'sage_dir', 'magat', 'vgat')]
            + [(m, 'xgb_tuned_attr') for m in ('mlp_struct', 'sage_dir', 'magat', 'vgat')]),
           ('deep model against boosting with the same inputs', [(f'tabm_{k}', f'xgb_tuned_{k}') for k in ('attr', 'both', 'agg', 'patterns')]
            + [('hist_patterns', 'xgb_tuned_patterns')]),
           ('what a transaction is described by', [('xgb_tuned_patterns', 'xgb_tuned_both'), ('hist', 'xgb_tuned_attr'), ('hist', 'mlp_struct'),
                                                   ('hist', 'xgb_tuned_patterns'), ('hist_patterns', 'hist')])]
FEWER = {('Control', 'hist'): 3}  # planned with fewer seeds
LATER = {('Elliptic', 'hist')}  # run after the family of 128 comparisons was fixed, see analyse_more.added


def records(exps, name):
    """model -> {seed: record} over the given experiments."""
    out = {}
    for e in exps:
        p = os.path.join(T.RUNS, e, f'{name}.jsonl')
        for r in map(json.loads, open(p)) if os.path.exists(p) else ():
            out.setdefault(r['model'], {})[r['seed']] = {**r, 'file': os.path.join(B.CACHE, 'runs', e, name, f'{r["model"]}_{r["seed"]}.npz')}
    return out


def test_rows(name, parts=('test',)):
    d = os.path.join(B.bdir(name), 'tx')
    return [np.concatenate([np.load(os.path.join(d, f'{p}_{c}.npy')) for p in parts]) for c in ('y', 'cluster')]


def scores(rec, parts=('test',), last=0):
    f = np.load(rec['file'])
    return np.concatenate([f[p] for p in parts])[-last:]


def ensemble(recs, parts, last=0):
    total = 0
    for r in recs:
        total = total + 1 / (1 + np.exp(-scores(r, parts, last).astype(np.float64)))
    return total / len(recs)


def study(name, exps=('main', 'boost', 'deep', 'deep_default'), reps=20000, parts=('test',), models=None, seeds=None, n_clusters=None, partial=False, start=0):
    """Bootstrap of every model on one test set, from row start on; seed ensembles are included as MODEL|ens."""
    recs = records(exps, name)
    if models:
        recs = {m: r for m, r in recs.items() if m in models}
    y, cluster = (v[start:] for v in test_rows(name, parts))
    last = len(y) if start else 0
    full = max(len(r) for r in recs.values())
    sc = {}
    for m, r in recs.items():
        use = [s for s in (seeds or T.SEEDS) if s in r]
        if not partial and len(use) not in (1, FEWER.get((name, m)), full if seeds is None else len(seeds)):
            print(f'{name} {m}: {len(use)} of {full} seeds, skipped')
            continue
        sc[m] = [functools.partial(scores, r[s], parts, last) for s in use]  # loaded one at a time
        if len(use) > 1:
            sc[m + '|ens'] = [functools.partial(ensemble, [r[s] for s in use], parts, last)]
    point, boot = I.bootstrap(sc, y, cluster, reps, n_clusters=n_clusters)
    return recs, point, boot, {'positives': int(y.sum()), 'rows': len(y), 'clusters': int(len(np.unique(cluster)))}


def model_table(recs, point, boot, draws):
    out = {}
    for m in point:
        if m.endswith('|ens'):
            continue
        r = list(recs[m].values())
        out[m] = I.summary(point[m], boot[m], draws)
        out[m].update({k: float(np.mean([x[k] for x in r])) for k in r[0] if k.startswith('test_') and k != 'test_pr_auc' or k.startswith('recall') or k == 'val_pr_auc'})
        out[m]['per_seed'] = [float(x) for x in point[m]]
        if m + '|ens' in point:
            out[m]['ensemble'] = I.summary(point[m + '|ens'], boot[m + '|ens'], draws)
    return out


def effects(name, point, boot, draws, groups=EFFECTS):
    rows = []
    for g, pairs in groups:
        for a, b in pairs:
            if a in point and b in point and not (groups is EFFECTS and {(name, a), (name, b)} & LATER):
                row = {'dataset': name, 'group': g, 'a': a, 'b': b, **I.compare(boot[a], boot[b], point[a], point[b], draws)}
                ea, eb = (k + '|ens' if k + '|ens' in point else k for k in (a, b))
                row['ensemble'] = I.compare(boot[ea], boot[eb], point[ea], point[eb], draws)
                rows.append(row)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=20000)
    ap.add_argument('--datasets', nargs='*', default=DATASETS)
    ap.add_argument('--seeds', nargs='*', type=int)
    ap.add_argument('--out', default=os.path.join(RES, 'main.json'))
    a = ap.parse_args()
    out, rows = {'B': a.B, 'data': {}, 'models': {}}, []
    if os.path.exists(a.out):  # the adjustment below always covers every dataset in the file
        old = json.load(open(a.out))
        assert old['B'] == a.B
        out.update({k: {d: v for d, v in old[k].items() if d not in a.datasets} for k in ('data', 'models')})
        rows = [r for r in old['effects'] if r['dataset'] not in a.datasets]
    for d in a.datasets:
        t0 = time.time()
        recs, point, boot, info = study(d, reps=a.B, seeds=a.seeds)
        draws = I.seed_draws(max(len(v) for v in point.values()), a.B)
        out['data'][d], out['models'][d] = info, model_table(recs, point, boot, draws)
        rows += effects(d, point, boot, draws)
        print(d, info, f'{time.time() - t0:.0f}s', flush=True)
    for r, p in zip(rows, I.holm([r['p'] for r in rows])):
        r['p_holm'] = float(p)
    for r, p in zip(rows, I.holm([r['ensemble']['p'] for r in rows])):
        r['ensemble']['p_holm'] = float(p)
    out['effects'] = sorted(rows, key=lambda r: DATASETS.index(r['dataset']))
    json.dump(out, open(a.out, 'w'), indent=1)
    for d, m in out['models'].items():
        for k, v in sorted(m.items(), key=lambda x: -x[1]['mean']):
            print(f'{d:10s} {k:18s} {v["mean"]:.4f} [{v["ci95"][0]:.4f}, {v["ci95"][1]:.4f}] range {v["min"]:.4f}-{v["max"]:.4f} ens {v.get("ensemble", v)["mean"]:.4f}')
    for r in rows:
        print(f'{r["dataset"]:10s} {r["a"]:>13s} - {r["b"]:15s} {r["diff"]:+.4f} [{r["ci95"][0]:+.4f}, {r["ci95"][1]:+.4f}] p {r["p"]:.4f} holm {r["p_holm"]:.3f} seeds {r["seeds_favouring"]}/{r["seeds"]} | ens {r["ensemble"]["diff"]:+.4f}')
