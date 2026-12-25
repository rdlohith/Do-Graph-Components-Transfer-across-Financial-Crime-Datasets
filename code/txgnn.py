"""
Transaction-level baseline for AMLworld: a GIN whose messages pass over individual transactions with their attributes,
with reverse message passing, port numbers and edge updates (the Multi-GNN components of Egressy et al. except ego
identifiers, which would need a separate pass per scored batch). Nodes are accounts without input features.

The model is trained on the graph of the training transactions and scored on three graphs:
frozen     the training transactions, for every split
daily      for a transaction on day D, all transactions before day D
published  as in the AMLworld benchmark: all transactions up to the end of the scored window, including the scored
           ones and those that follow them
Early stopping keeps the best validation state for each of the three.
usage: python txgnn.py DATASET [--seeds ...]
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import aml_data as A
import bundles as B
import train as T

DEV = 'cuda'
CHUNK = 1 << 19
CFG = {**T.CFG, 'eval_every': 20}
PROTOCOLS = ('frozen', 'daily', 'published')


def ports(a, b):
    """Rank of b among the distinct partners of a, in order of first appearance (rows are sorted by time)."""
    n = int(b.max()) + 1
    key = a * n + b
    u, first, inv = np.unique(key, return_index=True, return_inverse=True)
    own = u // n
    o = np.lexsort((first, own))
    start = np.r_[0, np.nonzero(np.diff(own[o]))[0] + 1]
    rank = np.arange(len(u)) - np.repeat(start, np.diff(np.r_[start, len(u)]))
    out = np.empty(len(u), np.int64)
    out[o] = rank
    return out[inv]


def load(name):
    d = A.load(name)
    n = len(d['ts'])
    ids, inv = np.unique(np.r_[np.asarray(d['src_acct']), np.asarray(d['dst_acct'])], return_inverse=True)
    s, t = inv[:n].astype(np.int64), inv[n:].astype(np.int64)
    tx = {c: np.concatenate([np.load(os.path.join(B.bdir(name), 'tx', f'{k}_{c}.npy')) for k in ('train', 'val', 'test', 'tail')])
          for c in ('ef', 'y')}
    rows = np.cumsum([0] + [len(np.load(os.path.join(B.bdir(name), 'tx', f'{k}_y.npy'), mmap_mode='r')) for k in ('train', 'val', 'test', 'tail')])
    p = np.column_stack([np.log1p(ports(s, t)), np.log1p(ports(t, s)), (np.asarray(d['ts']) - d['ts'][0]) / 14400]).astype(np.float32)
    p[:, :2] = (p[:, :2] - p[:rows[1], :2].mean(0)) / p[:rows[1], :2].std(0)
    assert rows[-1] == n
    raw = torch.tensor(np.concatenate([tx['ef'], p], 1), device=DEV)
    return {'n': len(ids), 'rows': rows, 's': torch.tensor(s, device=DEV), 't': torch.tensor(t, device=DEV),
            'raw': raw, 'ef': raw[:, :tx['ef'].shape[1]], 'extra': raw[:, tx['ef'].shape[1]:],
            'y': torch.tensor(tx['y'], device=DEV), 'day': np.asarray(d['ts']) // 1440}


def ckpt(f, *args):
    return checkpoint(f, *args, use_reentrant=False) if torch.is_grad_enabled() else f(*args)


class TxGNN(nn.Module):
    """Two rounds of message passing with an edge update in between. Edge states are recomputed per chunk of edges in
    the forward and the backward pass, so that only node states are kept in GPU memory."""

    def __init__(self, d_ef, d_extra, h=64, drop=0.3):
        super().__init__()
        self.x0 = nn.Parameter(torch.randn(1, h))
        self.enc = nn.Linear(d_ef + d_extra, h)
        self.fwd, self.rev = (nn.ModuleList([nn.Linear(h, h) for _ in range(2)]) for _ in range(2))
        self.up_f, self.up_r = (nn.ModuleList([nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h)) for _ in range(2)]) for _ in range(2))
        self.bn = nn.ModuleList([nn.BatchNorm1d(h) for _ in range(2)])
        self.edge = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Linear(h, h))
        self.head = nn.Sequential(nn.Linear(2 * h + d_ef, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def _message(self, i, x, raw, s, t):
        e = self.enc(raw)
        xs, xt = x.index_select(0, s), x.index_select(0, t)
        if i == 1:
            e = e + self.edge(torch.cat([xs, xt, e], 1)) / 2
        zero = torch.zeros_like(x)
        return zero.index_add(0, t, F.relu(xs + self.fwd[i](e))), zero.index_add(0, s, F.relu(xt + self.rev[i](e)))

    def _update(self, i, x, inn, out):
        return (x + F.relu(self.bn[i](self.up_f[i](x + inn) + self.up_r[i](x + out)))) / 2

    def encode(self, g, m):
        x = self.x0.expand(g['n'], -1).contiguous()
        for i in range(2):
            inn = out = 0
            for a in range(0, m, CHUNK):  # summing the chunks keeps no intermediate for the backward pass
                c = slice(a, min(m, a + CHUNK))
                p, q = ckpt(self._message, i, x, g['raw'][c], g['s'][c], g['t'][c])
                inn, out = inn + p, out + q
            x = ckpt(self._update, i, x, inn, out)
        return x

    def score(self, x, g, ix):
        return self.head(torch.cat([x[g['s'][ix]], x[g['t'][ix]], g['ef'][ix]], 1)).squeeze(-1)


@torch.no_grad()
def predict(model, g, split, protocol):
    model.eval()
    a, b = int(g['rows'][split]), int(g['rows'][split + 1])
    if protocol == 'daily':
        cuts = np.r_[a, a + 1 + np.nonzero(np.diff(g['day'][a:b]))[0], b]
        parts = [(int(np.searchsorted(g['day'], g['day'][i])), i, j) for i, j in zip(cuts[:-1], cuts[1:])]
    else:
        parts = [(int(g['rows'][1]) if protocol == 'frozen' else b, a, b)]
    out = []
    for m, i, j in parts:
        x = model.encode(g, m)
        out += [model.score(x, g, slice(k, min(j, k + CHUNK))) for k in range(i, j, CHUNK)]
    return torch.cat(out)


def fit(g, seed, cfg=CFG):
    torch.manual_seed(seed)
    m = int(g['rows'][1])
    y = g['y'][:m]
    pos, neg = torch.nonzero(y == 1).squeeze(1), torch.nonzero(y == 0).squeeze(1)
    model = TxGNN(g['ef'].shape[1], g['extra'].shape[1]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'], foreach=True)
    yv = g['y'][int(g['rows'][1]):int(g['rows'][2])]
    best = {p: {'val_pr_auc': -1.0, 'best_step': 0} for p in PROTOCOLS}
    state, step, t0 = {}, 0, time.time()
    while True:
        idx = torch.cat([pos, neg[torch.randperm(len(neg), device=DEV)[:cfg['neg'] * len(pos)]]])
        for b in idx[torch.randperm(len(idx), device=DEV)].split(cfg['batch']):
            model.train()
            loss = F.binary_cross_entropy_with_logits(model.score(model.encode(g, m), g, b), y[b].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % cfg['eval_every'] == 0:
                now = {k: v.detach().clone() for k, v in model.state_dict().items()}
                for p in PROTOCOLS:
                    ap = T.N.average_precision(predict(model, g, 1, p), yv)
                    if ap > best[p]['val_pr_auc'] + 1e-6:
                        best[p], state[p] = {'val_pr_auc': ap, 'best_step': step}, now
                if step - max(v['best_step'] for v in best.values()) >= cfg['patience'] or step >= cfg['max_steps']:
                    return model, state, best, {'seed': seed, 'steps': step, 'seconds': round(time.time() - t0, 1),
                                                'params': sum(p.numel() for p in model.parameters())}


def main(name, seeds):
    g = load(name)
    log = T.Log('txgnn', name)
    r = g['rows']
    for s in seeds:
        if ('txgnn_published', s) in log.done:
            continue
        model, state, best, info = fit(g, s)
        for p in PROTOCOLS:
            model.load_state_dict(state[p])
            out = [predict(model, g, k, p) for k in (1, 2, 3)]
            rec = {'model': f'txgnn_{p}', **info, **best[p], **T.measures(out[0], g['y'][r[1]:r[2]], out[1], g['y'][r[2]:r[3]])}
            log.save(rec, **{k: v.cpu().numpy() for k, v in zip(('val', 'test', 'tail'), out)})
            print(f'{name} {rec["model"]} {s}: val {rec["val_pr_auc"]:.4f} test {rec["test_pr_auc"]:.4f} f1 {rec["test_f1"]:.3f} '
                  f'steps {rec["steps"]} ({rec["best_step"]}) {rec["seconds"]:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--seeds', nargs='*', type=int, default=T.SEEDS[:5])
    a = ap.parse_args()
    main(a.dataset, a.seeds)
