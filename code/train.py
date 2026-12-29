"""
Trains the ablation ladder with one configuration on every dataset and stores each seed's validation and test logits.

usage: python train.py EXP DATASET [--models ...] [--seeds ...] [--graph train|all] [--profiles train|all]
Results: ../results/runs/EXP/DATASET.jsonl (one line per run, finished runs are skipped on restart)
Logits:  CACHE/runs/EXP/DATASET/MODEL_SEED.npz
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import bundles as B
import nets as N

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(HERE), 'results', 'runs')
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77, 87, 97]
CFG = {'hid': 64, 'depth': 2, 'heads': 4, 'drop': 0.3, 'lr': 2e-3, 'wd': 1e-4, 'neg': 30, 'batch': 8192,
       'eval_every': 10, 'patience': 200, 'max_steps': 3000}
CACHE_LIMIT = 5 * 2 ** 30
CORE = ['mlp', 'mlp_struct', 'sage', 'sage_dir', 'gat', 'gat_struct', 'magat', 'vgat']
LADDER = ['mlp', 'mlp_struct', 'gcn', 'gin', 'sage', 'sage_dir', 'gat', 'gat_struct', 'magat', 'magat_reach', 'vgat']


class Data:
    def __init__(self, name, graph='train', profiles='train', dev='cuda', splits=('train', 'val', 'test'), drop=()):
        d = B.bdir(name)
        self.name, self.dev, self.drop = name, dev, list(drop)
        g = np.load(os.path.join(d, f'graph_{graph}.npz'))
        self.g = N.Graph(g['gptr'], g['gidx'], g['optr'], g['oidx'], dev)
        p = np.load(os.path.join(d, f'profiles_{profiles}.npz'))
        self.names = list(p['names'])
        self.prof = {k: torch.tensor(p[k], device=dev) for k in p.files if k != 'names'}
        self.tx = {k: self._load(d, k) for k in splits}
        self.pos = torch.nonzero(self.tx['train']['y'] == 1).squeeze(1)
        self.neg = torch.nonzero(self.tx['train']['y'] == 0).squeeze(1)
        self.gates = {}

    def _load(self, d, k):
        t = {c: torch.tensor(np.load(os.path.join(d, 'tx', f'{k}_{c}.npy')), device=self.dev) for c in ('src', 'dst', 'y')}
        ef = np.load(os.path.join(d, 'tx', f'{k}_ef.npy'), mmap_mode='r')
        if self.drop:
            ef = np.delete(ef, self.drop, 1)
        # transaction attributes stay in host memory only when they would crowd the graph out of the GPU
        big = self.name == 'Control' and k == 'train'
        t['ef'] = torch.from_numpy(np.array(ef)) if big else torch.tensor(np.array(ef), device=self.dev)
        return t

    def inputs(self, kind):
        _, struct, gate = N.SPEC[kind]
        x = torch.cat([self.prof['beh'], self.prof['struct']], 1) if struct else self.prof['beh']
        if gate is None:
            return x, None
        if gate not in self.gates:
            z = self.prof[gate]
            dist = torch.cat([(z[self.g.dst[a:a + 2 ** 20]] - z[self.g.src[a:a + 2 ** 20]]).norm(dim=-1, keepdim=True)
                              for a in range(0, len(self.g.src), 2 ** 20)])
            self.gates[gate] = (z, dist)
        return x, self.gates[gate]


def take(t, ix):
    return t[ix] if t.device == ix.device else t[ix.cpu()].to(ix.device, non_blocking=True)


@torch.no_grad()
def predict(model, data, x, prof, split, chunk=1 << 19):
    model.eval()
    emb = model.encode(x, data.g, prof)
    t = data.tx[split]
    return torch.cat([model.score(emb, t['src'][i:i + chunk], t['dst'][i:i + chunk], t['ef'][i:i + chunk].to(data.dev))
                      for i in range(0, len(t['y']), chunk)])


def fit(data, kind, seed, cfg=CFG, cyc=None, report=None):
    torch.manual_seed(seed)
    c = {**CFG, **cfg}
    x, prof = data.inputs(kind)
    model = N.Net(kind, x.shape[1], data.tx['train']['ef'].shape[1], prof[0].shape[1] if prof else None, hid=c['hid'],
                  depth=c['depth'], heads=c['heads'], drop=c['drop'], skip=c.get('skip', True)).to(data.dev)
    opt = torch.optim.Adam(model.parameters(), lr=c['lr'], weight_decay=c['wd'], foreach=True)
    t, pos, neg = data.tx['train'], data.pos, data.neg
    k = min(len(neg), c['neg'] * len(pos))
    best, state, best_step, step, curve = -1.0, None, 0, 0, []
    t0 = time.time()
    done = False
    while not done:
        idx = torch.cat([pos, neg[torch.randperm(len(neg), device=data.dev)[:k]]])
        idx = idx[torch.randperm(len(idx), device=data.dev)]
        for b in idx.split(c['batch']):
            model.train()
            if model.aux is None:
                nodes, at = torch.unique(torch.cat([t['src'][b], t['dst'][b]]), return_inverse=True)
                emb, (i, j) = model.encode(x, data.g, prof, nodes), at.chunk(2)
            else:  # the auxiliary loss covers every node
                emb, i, j = model.encode(x, data.g, prof), t['src'][b], t['dst'][b]
            loss = F.binary_cross_entropy_with_logits(model.score(emb, i, j, take(t['ef'], b)), t['y'][b].float())
            if model.aux is not None:
                loss = loss + 0.2 * F.binary_cross_entropy_with_logits(model.aux(emb).squeeze(-1), cyc)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if torch.cuda.memory_reserved() > CACHE_LIMIT:  # blocks of changing size fill the card and spill into main memory
                torch.cuda.empty_cache()
            if step % c['eval_every'] == 0:
                ap = N.average_precision(predict(model, data, x, prof, 'val'), data.tx['val']['y'])
                curve.append(round(ap, 5))
                if ap > best + 1e-6:
                    best, best_step = ap, step
                    state = {n: v.detach().clone() for n, v in model.state_dict().items()}
                if report:
                    report(step, best)
                if step - best_step >= c['patience'] or step >= c['max_steps']:
                    done = True
                    break
    model.load_state_dict(state)
    info = {'model': kind, 'seed': seed, 'steps': step, 'best_step': best_step, 'seconds': round(time.time() - t0, 1),
            'val_pr_auc': best, 'params': sum(p.numel() for p in model.parameters())}
    return model, x, prof, info, curve


@torch.no_grad()
def gate_contrast(model, data, x, prof):
    """Mean first-layer gate on arcs whose pair carried an illicit training transaction, and on all other arcs. The
    second pair of numbers is taken relative to the receiving node's mean, since attention is normalised per receiver."""
    t, g = data.tx['train'], data.g
    s, d = t['src'][data.pos], t['dst'][data.pos]
    bad = torch.unique(torch.cat([s * g.n + d, d * g.n + s]))
    model.eval()
    model.encode(x, g, prof)
    u = model.convs[0].last_gate.mean(1)
    lab = torch.isin(g.dst * g.n + g.src, bad) & ~g.is_loop
    other = ~lab & ~g.is_loop
    mean = torch.zeros(g.n, device=data.dev).index_add(0, g.dst, u) / g.ptr.diff()
    rel = u - mean[g.dst]
    has = torch.zeros(g.n, device=data.dev).index_add(0, g.dst, lab.float()) > 0
    return {'illicit': float(u[lab].mean()), 'other': float(u[other].mean()),
            'illicit_rel': float(rel[lab].mean()), 'other_rel': float(rel[other & has[g.dst]].mean())}


def alert_recall(s, y, budgets=(0.001, 0.005, 0.01)):
    o = torch.argsort(s, descending=True)
    hit = y[o].cumsum(0)
    return {f'recall_at_{b:g}': float(hit[int(b * len(s)) - 1] / hit[-1]) for b in budgets}


def f1_at_validation_threshold(sv, yv, st, yt):
    s, o = sv.sort(descending=True)
    tp = yv[o].double().cumsum(0)
    f1 = 2 * tp / (torch.arange(1, len(s) + 1, device=s.device) + tp[-1])
    thr = s[f1.argmax()]
    hit = st >= thr
    tp = float((hit & (yt == 1)).sum())
    return 2 * tp / max(1.0, float(hit.sum()) + float(yt.sum()))


def measures(sv, yv, st, yt):
    o = st.argsort()
    r = torch.empty(len(st), device=st.device, dtype=torch.double)
    r[o] = torch.arange(1, len(st) + 1, device=st.device, dtype=torch.double)
    p = float(yt.sum())
    auc = (float(r[yt == 1].sum()) - p * (p + 1) / 2) / (p * (len(yt) - p))
    return {'test_pr_auc': N.average_precision(st, yt), 'test_roc_auc': auc,
            'test_f1': f1_at_validation_threshold(sv, yv, st, yt), **alert_recall(st, yt)}


class Log:
    def __init__(self, exp, name):
        self.path = os.path.join(RUNS, exp, f'{name}.jsonl')
        self.dir = os.path.join(B.CACHE, 'runs', exp, name)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        os.makedirs(self.dir, exist_ok=True)
        self.done = set()
        if os.path.exists(self.path):
            self.done = {(r['model'], r['seed']) for r in map(json.loads, open(self.path))}

    def save(self, rec, **arrays):
        np.savez(os.path.join(self.dir, f'{rec["model"]}_{rec["seed"]}.npz'), **arrays)
        with open(self.path, 'a') as f:
            f.write(json.dumps(rec) + '\n')


def cycle_labels(data):
    p = data.prof['struct']
    return torch.stack([p[:, data.names.index(c)] > p[:, data.names.index(c)].min() for c in ('recip', 'cyc3')]).any(0).float()


def run(data, log, models, seeds, cfg=CFG, extra=None, tag=''):
    for s in seeds:
        for m in models:
            if (m + tag, s) in log.done:
                continue
            cyc = cycle_labels(data) if m == 'magat_aux' else None
            model, x, prof, info, curve = fit(data, m, s, cfg, cyc)
            v, t = predict(model, data, x, prof, 'val'), predict(model, data, x, prof, 'test')
            info.update(measures(v, data.tx['val']['y'], t, data.tx['test']['y']), model=m + tag, curve=curve)
            if N.SPEC[m][2]:
                info['gate'] = gate_contrast(model, data, x, prof)
            if extra:
                info.update(extra)
            out = {'val': v.cpu().numpy(), 'test': t.cpu().numpy()}
            if 'tail' in data.tx:
                out['tail'] = predict(model, data, x, prof, 'tail').cpu().numpy()
            log.save(info, **out)
            print(f'{data.name} {m + tag} {s}: val {info["val_pr_auc"]:.4f} test {info["test_pr_auc"]:.4f} '
                  f'steps {info["steps"]} ({info["best_step"]}) {info["seconds"]:.0f}s', flush=True)
            del model


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('exp')
    ap.add_argument('dataset')
    ap.add_argument('--models', nargs='*', default=LADDER)
    ap.add_argument('--seeds', nargs='*', type=int, default=SEEDS)
    ap.add_argument('--graph', default='train')
    ap.add_argument('--profiles', default='train')
    ap.add_argument('--tail', action='store_true', help='also score the post-simulation tail')
    ap.add_argument('--tag', default='', help='appended to the model name, for ablations')
    ap.add_argument('--drop', nargs='*', type=int, default=[], help='columns of the transaction attributes to leave out')
    ap.add_argument('--cfg', default='{}', help='JSON overrides of the shared configuration')
    a = ap.parse_args()
    data = Data(a.dataset, a.graph, a.profiles, splits=('train', 'val', 'test') + (('tail',) if a.tail else ()), drop=a.drop)
    run(data, Log(a.exp, a.dataset), a.models, a.seeds, json.loads(a.cfg), {'graph': a.graph, 'profiles': a.profiles}, a.tag)
