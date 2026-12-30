"""
Does a graph add anything once recent activity is known? Models of the ladder that receive, next to the attributes of the
scored transaction, the summary of both parties' latest transactions that boosting reads (recent.py). Graph, profiles,
architecture and configuration are those of the main experiment. The summary is computed when a batch needs it; early
stopping looks at all illicit and 200,000 reweighted legitimate validation transactions, as in deep.py.

usage: python graph_recent.py DATASET [--models mlp mlp_struct sage sage_dir] [--seeds ...]
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import bundles as B
import deep as D
import nets as N
import recent as R
import train as T

CHUNK = 1 << 14


class Data(T.Data):
    """Graph and profiles as in train.py, transactions and histories as in recent.py."""

    def __init__(self, name, dev='cuda'):
        d = B.bdir(name)
        self.name, self.dev, self.gates = name, dev, {}
        g, p = np.load(os.path.join(d, 'graph_train.npz')), np.load(os.path.join(d, 'profiles_train.npz'))
        self.g = N.Graph(g['gptr'], g['gidx'], g['optr'], g['oidx'], dev)
        self.names = list(p['names'])
        self.prof = {k: torch.tensor(p[k], device=dev) for k in p.files if k != 'names'}
        self.recent = R.Recent(name, dev)
        self.rows = self.recent.data
        self.src, self.dst = (torch.tensor(np.concatenate([np.load(os.path.join(d, 'tx', f'{s}_{c}.npy')) for s in self.rows.at]), device=dev) for c in ('src', 'dst'))
        pick = torch.randperm(self.rows.at['train'][1], generator=torch.Generator(dev).manual_seed(0), device=dev)[:200_000]
        x = torch.cat([self.recent.rows(i).half() for i in pick.split(CHUNK)]).float()
        seen = x != R.NONE
        n = seen.sum(0).clamp(min=1)
        self.mean = torch.where(seen, x, 0).sum(0) / n
        sd = (torch.where(seen, x - self.mean, 0) ** 2).sum(0).div(n).sqrt()
        self.sd = torch.where(sd > 1e-6, sd, 1)
        self.val_x = torch.cat([self.inputs_of(i).half() for i in self.rows.val.split(CHUNK)])

    def inputs_of(self, ix):
        """Attributes and standardised summary; what is missing gets the mean."""
        x = self.recent.rows(ix)
        x = torch.where(x == R.NONE, 0, ((x - self.mean) / self.sd).clamp(-10, 10))
        return torch.cat([self.rows.ef[ix].float(), x], 1)


@torch.no_grad()
def validate(model, data, x, prof):
    model.eval()
    emb, v = model.encode(x, data.g, prof), data.rows.val
    s = torch.cat([model.score(emb, data.src[i], data.dst[i], e.float()) for i, e in zip(v.split(CHUNK), data.val_x.split(CHUNK))])
    return D.weighted_ap(s, data.rows.y[v].float(), data.rows.val_w)


def fit(data, kind, seed, c=T.CFG):
    torch.manual_seed(seed)
    x, prof = data.inputs(kind)
    model = N.Net(kind, x.shape[1], data.val_x.shape[1], prof[0].shape[1] if prof else None).to(data.dev)
    opt = torch.optim.Adam(model.parameters(), lr=c['lr'], weight_decay=c['wd'], foreach=True)
    pos, neg, y = data.rows.pos, data.rows.neg, data.rows.y
    k = min(len(neg), c['neg'] * len(pos))
    best, state, best_step, step, t0 = -1.0, None, 0, 0, time.time()
    while True:
        idx = torch.cat([pos, neg[torch.randperm(len(neg), device=data.dev)[:k]]])
        for b in idx[torch.randperm(len(idx), device=data.dev)].split(c['batch']):
            model.train()
            nodes, at = torch.unique(torch.cat([data.src[b], data.dst[b]]), return_inverse=True)
            i, j = at.chunk(2)
            with torch.no_grad():
                e = data.inputs_of(b)
            loss = F.binary_cross_entropy_with_logits(model.score(model.encode(x, data.g, prof, nodes), i, j, e), y[b].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if torch.cuda.is_available() and torch.cuda.memory_reserved() > T.CACHE_LIMIT:
                torch.cuda.empty_cache()
            if step % c['eval_every'] == 0:
                ap = validate(model, data, x, prof)
                if ap > best + 1e-6:
                    best, best_step, state = ap, step, {n: v.detach().clone() for n, v in model.state_dict().items()}
                if step - best_step >= c['patience'] or step >= c['max_steps']:
                    model.load_state_dict(state)
                    return model, {'model': f'{kind}@recent', 'seed': seed, 'steps': step, 'best_step': best_step, 'val_sampled': best,
                                   'seconds': round(time.time() - t0, 1), 'params': sum(p.numel() for p in model.parameters())}


@torch.no_grad()
def predict(models, data, split):
    """Scores of several models; the summary of every row is computed once."""
    emb = []
    for kind, m in models:
        m.eval()
        x, prof = data.inputs(kind)
        emb.append(m.encode(x, data.g, prof))
    out = [[] for _ in models]
    for ix in torch.arange(*data.rows.at[split], device=data.dev).split(CHUNK):
        e = data.inputs_of(ix)
        for o, h, (_, m) in zip(out, emb, models):
            o.append(m.score(h, data.src[ix], data.dst[ix], e))
    return [torch.cat(o) for o in out]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--models', nargs='*', default=['mlp', 'mlp_struct', 'sage', 'sage_dir'])
    ap.add_argument('--seeds', nargs='*', type=int, default=T.SEEDS)
    ap.add_argument('--dev', default='cuda')
    ap.add_argument('--cfg', default=None, help='max_steps for a quick check; results are not stored')
    a = ap.parse_args()
    data, log = Data(a.dataset, a.dev), T.Log('graph_recent', a.dataset)
    print(a.dataset, 'inputs of a transaction:', data.val_x.shape[1], flush=True)
    cfg = {**T.CFG, 'max_steps': int(a.cfg)} if a.cfg else T.CFG
    for s in a.seeds:
        todo = [m for m in a.models if (f'{m}@recent', s) not in log.done]
        fitted = [fit(data, m, s, cfg) for m in todo]
        if not fitted:
            continue
        out = {k: predict(list(zip(todo, (f[0] for f in fitted))), data, k) for k in data.rows.at if k != 'train'}
        yy = {k: data.rows.y[slice(*data.rows.at[k])] for k in out}
        for i, (_, info) in enumerate(fitted):
            info['val_pr_auc'] = N.average_precision(out['val'][i], yy['val'])
            info.update(T.measures(out['val'][i], yy['val'], out['test'][i], yy['test']))
            if not a.cfg:
                log.save(info, **{k: v[i].cpu().numpy() for k, v in out.items()})
            print(f'{a.dataset} {info["model"]} {s}: val {info["val_pr_auc"]:.4f} (sampled {info["val_sampled"]:.4f}) test {info["test_pr_auc"]:.4f} '
                  f'steps {info["steps"]} ({info["best_step"]}) {info["seconds"]:.0f}s', flush=True)
