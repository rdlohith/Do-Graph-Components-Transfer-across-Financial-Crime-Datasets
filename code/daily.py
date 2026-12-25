"""
The ablation ladder with a graph that is refreshed every day: a transaction on day D is scored from the pairs and
profiles of all transactions before day D, in training as well as in validation and test. Weights are trained on the
training window only. Every training step draws one training day, in proportion to its illicit transactions.
usage: python daily.py HI-Small [--models ...] [--seeds ...]
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import aml_data as A
import aml_features as AF
import aml_snapshots as SN
import bundles as B
import nets as N
import train as T


def build(name):
    """Snapshots before each day, stored next to the dataset."""
    out = os.path.join(B.bdir(name), 'daily')
    if os.path.exists(os.path.join(out, 'days.npy')):
        return
    os.makedirs(out, exist_ok=True)
    d, n = B.aml_columns(name)
    day = np.asarray(d['ts']) // 1440
    cg = SN.CumulativeGraph(n)
    days, starts = np.unique(day, return_index=True)
    ends = np.r_[starts[1:], len(day)]
    for k, (a, b) in enumerate(zip(starts, ends)):
        if a > 0:
            G = cg.graph()
            np.savez(os.path.join(out, f'graph_{days[k]}.npz'), optr=G['optr'], oidx=G['oidx'], gptr=G['gptr'], gidx=G['gidx'])
            np.savez(os.path.join(out, f'raw_{days[k]}.npz'), beh=B.aml_behaviour(d, a, n), struct=AF.node_features(G)[0])
        cg.add(d['src_ent'][a:b], d['dst_ent'][a:b])
    np.save(os.path.join(out, 'days.npy'), days)
    np.save(os.path.join(out, 'day_of_row.npy'), day)


class Snapshot(T.Data):
    """Graph and profiles before one day. Profiles are scaled with the last training snapshot's statistics."""

    def __init__(self, name, day, stats, dev='cuda'):
        d = os.path.join(B.bdir(name), 'daily')
        g, r = np.load(os.path.join(d, f'graph_{day}.npz')), np.load(os.path.join(d, f'raw_{day}.npz'))
        self.dev, self.gates = dev, {}
        self.g = N.Graph(g['gptr'], g['gidx'], g['optr'], g['oidx'], dev)
        s = np.log1p(np.maximum(r['struct'], 0))
        if not stats:
            on = r['beh'][:, -1] == 0
            stats.update({k: (v[on].mean(0), np.where(v[on].std(0) == 0, 1, v[on].std(0))) for k, v in (('beh', r['beh']), ('struct', s))})
        self.prof = {k: torch.tensor(((v - stats[k][0]) / stats[k][1]).astype(np.float32), device=dev) for k, v in (('beh', r['beh']), ('struct', s))}
        self.prof['reach'] = self.prof['struct'][:, [AF.NODE_FEATS.index(c) for c in B.REACH]]


class Daily:
    def __init__(self, name, dev='cuda'):
        build(name)
        self.name, self.dev = name, dev
        d = B.bdir(name)
        day = np.load(os.path.join(d, 'daily', 'day_of_row.npy'))
        self.tx, lo = {}, 0
        for k in ('train', 'val', 'test', 'tail'):
            t = {c: torch.tensor(np.load(os.path.join(d, 'tx', f'{k}_{c}.npy')), device=dev) for c in ('src', 'dst', 'y', 'ef')}
            t['day'] = torch.tensor(day[lo:lo + len(t['y'])], device=dev)
            lo += len(t['y'])
            self.tx[k] = t
        stats = {}
        last = int(self.tx['train']['day'].max())
        need = sorted({int(x) for t in self.tx.values() for x in t['day'].unique()} - {int(day[0])})
        self.snap = {last: Snapshot(name, last, stats, dev)}
        self.snap.update({k: Snapshot(name, k, stats, dev) for k in need if k != last})
        t = self.tx['train']
        # the first day has no history and is not used for training
        self.pos = {k: torch.nonzero((t['day'] == k) & (t['y'] == 1)).squeeze(1) for k in need}
        self.neg = {k: torch.nonzero((t['day'] == k) & (t['y'] == 0)).squeeze(1) for k in need}
        self.days = [k for k in need if len(self.pos[k])]

    @torch.no_grad()
    def predict(self, model, kind, split):
        model.eval()
        t = self.tx[split]
        out = torch.empty(len(t['y']), device=self.dev)
        for k in t['day'].unique().tolist():
            ix = torch.nonzero(t['day'] == k).squeeze(1)
            x, prof = self.snap[k].inputs(kind)
            emb = model.encode(x, self.snap[k].g, prof)
            out[ix] = model.score(emb, t['src'][ix], t['dst'][ix], t['ef'][ix])
        return out


def fit(data, kind, seed, c=T.CFG):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, prof = data.snap[data.days[-1]].inputs(kind)
    model = N.Net(kind, x.shape[1], data.tx['train']['ef'].shape[1], prof[0].shape[1] if prof else None).to(data.dev)
    opt = torch.optim.Adam(model.parameters(), lr=c['lr'], weight_decay=c['wd'], foreach=True)
    w = np.array([len(data.pos[k]) for k in data.days], float)
    t, n_pos = data.tx['train'], c['batch'] // (c['neg'] + 1)
    best, best_step, state, t0 = -1.0, 0, None, time.time()
    for step in range(1, c['max_steps'] + 1):
        k = data.days[rng.choice(len(w), p=w / w.sum())]
        pos, neg = data.pos[k], data.neg[k]
        b = torch.cat([pos[torch.randint(len(pos), (n_pos,), device=data.dev)], neg[torch.randint(len(neg), (c['batch'] - n_pos,), device=data.dev)]])
        model.train()
        x, prof = data.snap[k].inputs(kind)
        nodes, at = torch.unique(torch.cat([t['src'][b], t['dst'][b]]), return_inverse=True)
        i, j = at.chunk(2)
        loss = F.binary_cross_entropy_with_logits(model.score(model.encode(x, data.snap[k].g, prof, nodes), i, j, t['ef'][b]), t['y'][b].float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % c['eval_every'] == 0:
            ap = N.average_precision(data.predict(model, kind, 'val'), data.tx['val']['y'])
            if ap > best + 1e-6:
                best, best_step, state = ap, step, {n: v.detach().clone() for n, v in model.state_dict().items()}
            if step - best_step >= c['patience']:
                break
    model.load_state_dict(state)
    return model, {'model': kind, 'seed': seed, 'steps': step, 'best_step': best_step, 'val_pr_auc': best,
                   'seconds': round(time.time() - t0, 1)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--models', nargs='*', default=T.CORE)
    ap.add_argument('--seeds', nargs='*', type=int, default=T.SEEDS[:5])
    ap.add_argument('--build-only', action='store_true')
    a = ap.parse_args()
    if a.build_only:
        build(a.dataset)
        raise SystemExit
    data, log = Daily(a.dataset), T.Log('daily', a.dataset)
    for s in a.seeds:
        for m in a.models:
            if (m, s) in log.done:
                continue
            model, info = fit(data, m, s)
            out = {k: data.predict(model, m, k) for k in ('val', 'test', 'tail')}
            info.update(T.measures(out['val'], data.tx['val']['y'], out['test'], data.tx['test']['y']))
            log.save(info, **{k: v.cpu().numpy() for k, v in out.items()})
            print(f'{a.dataset} daily {m} {s}: val {info["val_pr_auc"]:.4f} test {info["test_pr_auc"]:.4f} steps {info["steps"]} '
                  f'({info["best_step"]}) {info["seconds"]:.0f}s', flush=True)
