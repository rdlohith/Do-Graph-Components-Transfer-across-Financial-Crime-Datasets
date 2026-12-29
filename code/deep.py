"""
Stronger deep models for scoring transactions, tuned with 30 trials on validation PR-AUC and refitted with ten seeds.

tabm_INPUTS     TabM, a parameter-efficient ensemble of 32 MLPs over piecewise-linear feature embeddings, on the inputs
                XGBoost receives (attr, both, patterns, agg)
hist            transformer over the latest transactions of the sender and of the receiver, in the manner of DyGFormer:
                one token per past transaction with its attributes, age, direction and how often its counterparty occurs
                in either history; only transactions with an earlier time stamp are visible. On Elliptic the
                histories are the earlier transactions of the same Bitcoin addresses (recent.py)
hist_patterns   the same with the streaming subgraph patterns of the scored transaction
usage: python deep.py DATASET MODEL [--trials 30] [--seeds ...] [--default]
"""
import argparse
import json
import os
import time

import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F

import bundles as B
import train as T

import rtdl_num_embeddings as rtdl
from tabm import TabM

STORE = os.path.join(os.path.dirname(T.RUNS), 'deep_params.json')
EVAL = {'batch': 2048, 'eval_every': 50, 'patience': 600, 'max_steps': 6000, 'val_neg': 200_000}
TABM = {'neg': 30, 'lr': 1e-3, 'wd': 1e-4, 'blocks': 2, 'width': 256, 'drop': 0.1, 'bins': 32, 'd_emb': 12}
HIST = {'neg': 30, 'lr': 1e-3, 'wd': 1e-4, 'dim': 64, 'layers': 2, 'len': 32, 'drop': 0.1}
SPLITS = ('train', 'val', 'test', 'tail')


def weighted_ap(score, y, w):
    s, o = score.sort(descending=True)
    last = torch.ones(len(s), dtype=torch.bool, device=s.device)
    last[:-1] = s[1:] != s[:-1]
    tp, n = (y[o] * w[o]).double().cumsum(0)[last], w[o].double().cumsum(0)[last]
    return float((torch.diff(tp, prepend=tp.new_zeros(1)) * tp / n).sum() / tp[-1])


class Rows:
    """All transactions in time order. A row's inputs are put together on the GPU when it is needed."""

    def __init__(self, name, inputs, dev='cuda', drop=()):
        d = B.bdir(name)
        self.name, self.dev, self.inputs, self.graph_nodes = name, dev, inputs, name == 'Elliptic'
        split = [s for s in SPLITS if os.path.exists(os.path.join(d, 'tx', f'{s}_y.npy'))]
        col = lambda c: np.concatenate([np.load(os.path.join(d, 'tx', f'{s}_{c}.npy')) for s in split])
        self.y = torch.tensor(col('y'), device=dev)
        n = [len(np.load(os.path.join(d, 'tx', f'{s}_y.npy'), mmap_mode='r')) for s in split]
        self.at = {s: (sum(n[:i]), sum(n[:i + 1])) for i, s in enumerate(split)}
        ef = torch.from_numpy(np.delete(col('ef'), list(drop), 1) if drop else col('ef'))
        tr = slice(*self.at['train'])
        m, s = ef[tr].mean(0), ef[tr].std(0)
        self.keep_ef = s > 0
        self.ef = ((ef - m) / torch.where(s > 0, s, 1)).clamp(-20, 20).to(dev).half()[:, self.keep_ef]
        self.node = self.pat = None
        if inputs in ('both', 'agg'):
            p = np.load(os.path.join(d, 'profiles_train.npz'))
            v = p['agg'] if inputs == 'agg' else p['struct'] if self.graph_nodes else np.concatenate([p['beh'], p['struct']], 1)
            self.node = torch.tensor(v, device=dev)
            self.src, self.dst = (torch.tensor(col(c), device=dev) for c in ('src', 'dst'))
        if inputs == 'patterns':
            self.pat = self._patterns(os.path.join(d, 'gfp_out.npy'), tr)
        a, b = self.at['train']
        self.pos = torch.nonzero(self.y[a:b] == 1).squeeze(1)
        self.neg = torch.nonzero(self.y[a:b] == 0).squeeze(1)
        a, b = self.at['val']
        p, q = a + torch.nonzero(self.y[a:b] == 1).squeeze(1), a + torch.nonzero(self.y[a:b] == 0).squeeze(1)
        k = min(len(q), EVAL['val_neg'])
        q = q[torch.randperm(len(q), generator=torch.Generator(dev).manual_seed(0), device=dev)[:k]]
        self.val, self.val_w = torch.cat([p, q]), torch.cat([torch.ones(len(p)), torch.full((k,), (b - a - len(p)) / k)]).to(dev)

    def _patterns(self, path, tr):
        X = np.load(path, mmap_mode='r')
        out, step = torch.empty(X.shape, dtype=torch.float16), 1 << 19
        for i in range(0, len(X), step):
            x = torch.from_numpy(np.array(X[i:i + step]))
            out[i:i + step] = x.sign() * x.abs().log1p()
        ix = torch.randperm(tr.stop, generator=torch.Generator().manual_seed(0))[:1_000_000]
        t = out[ix].float()
        m, s = t.mean(0), t.std(0)
        keep = s > 0
        res = torch.empty((len(X), int(keep.sum())), dtype=torch.float16, device=self.dev)
        for i in range(0, len(X), step):
            x = out[i:i + step].to(self.dev).float()[:, keep.to(self.dev)]
            res[i:i + step] = ((x - m[keep].to(self.dev)) / s[keep].to(self.dev)).clamp(-20, 20)
        return res

    def table(self, ix):
        parts = [self.ef[ix].float()]
        if self.node is not None:
            parts.append(self.node[self.src[ix]])
            if not self.graph_nodes:
                parts.append(self.node[self.dst[ix]])
        if self.pat is not None:
            parts.append(self.pat[ix].float())
        return torch.cat(parts, 1)


class Tab(nn.Module):
    def __init__(self, data, c):
        super().__init__()
        self.data = data
        ix = data.neg[torch.randperm(len(data.neg), generator=torch.Generator(data.dev).manual_seed(0), device=data.dev)[:200_000]]
        x = data.table(torch.cat([data.pos, ix]))
        self.register_buffer('keep', x.std(0) > 0)
        bins = rtdl.compute_bins(x[:, self.keep], n_bins=c['bins'])
        self.net = TabM.make(n_num_features=int(self.keep.sum()), d_out=1, n_blocks=c['blocks'], d_block=c['width'], dropout=c['drop'],
                        num_embeddings=rtdl.PiecewiseLinearEmbeddings(bins, c['d_emb'], activation=False, version='B'))

    def forward(self, ix):
        return self.net(self.data.table(ix)[:, self.keep]).squeeze(-1)  # one logit per ensemble member

    def loss(self, ix):
        z = self(ix)
        return F.binary_cross_entropy_with_logits(z.float(), self.data.y[ix].float().unsqueeze(1).expand_as(z))

    def score(self, ix):
        return torch.logit(torch.sigmoid(self(ix).double()).mean(1), eps=1e-12)


# ---------------------------------------------------------------- histories
def endpoints(name):
    """Time stamp in minutes and both endpoints of every row, in the order of the bundle. AML histories are per account."""
    if name.startswith('roll'):  # the windows are prefixes of TabFormer
        n = sum(len(np.load(os.path.join(B.bdir(name), 'tx', f'{k}_y.npy'), mmap_mode='r')) for k in ('train', 'val', 'test'))
        h = endpoints('TabFormer')
        return {k: h[k][:n] for k in ('ts', 's', 't')}
    f = os.path.join(B.bdir(name), 'history.npz')
    if not os.path.exists(f):
        if name in ('HI-Small', 'LI-Small'):
            import aml_data as A
            d = A.load(name)
            n = len(d['ts'])
            inv = np.unique(np.r_[np.asarray(d['src_acct']), np.asarray(d['dst_acct'])], return_inverse=True)[1]
            ts, s, t, y = np.asarray(d['ts']), inv[:n], inv[n:], np.asarray(d['label'])
        elif name == 'Control':
            import pandas as pd
            df = pd.read_csv(B.CONTROL_CSV, usecols=['timestamp', 'sender_account', 'receiver_account', 'is_fraud'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], format='ISO8601')
            df = df.sort_values('timestamp', kind='stable')
            inv = np.unique(np.r_[df['sender_account'].values, df['receiver_account'].values], return_inverse=True)[1]
            ts, y = df['timestamp'].values.astype('datetime64[m]').astype(np.int64), df['is_fraud'].values
            s, t = inv[:len(df)], inv[len(df):]
        else:
            df, card, merch, nc, _ = B.tabformer_columns()
            ts, s, t, y = df['timestamp'].values.astype('datetime64[m]').astype(np.int64), card, nc + merch, df['is_fraud'].values
        stored = np.concatenate([np.load(os.path.join(B.bdir(name), 'tx', f'{k}_y.npy')) for k in SPLITS
                                 if os.path.exists(os.path.join(B.bdir(name), 'tx', f'{k}_y.npy'))])
        assert (np.diff(ts) >= 0).all() and np.array_equal(stored, y)
        np.savez(f, ts=(ts - ts[0]).astype(np.int32), s=s.astype(np.int32), t=t.astype(np.int32))
    return np.load(f)


class History:
    """For each row, the latest rows of either endpoint."""

    def __init__(self, ts, s, t, dev):
        n = len(ts)
        self.ts, self.s, self.t = (torch.as_tensor(v, device=dev).int() for v in (ts, s, t))
        node = torch.cat([self.s, self.t]).long()
        o = torch.argsort(node * n + torch.arange(n, device=dev).repeat(2), stable=True)
        self.rows = (o % n).int()  # incident rows, grouped by node and in time order
        place = torch.empty(2 * n, dtype=torch.int32, device=dev)
        place[o] = torch.arange(2 * n, device=dev, dtype=torch.int32)
        self.place = place.view(2, n)
        self.start = torch.searchsorted(node[o], torch.arange(int(node.max()) + 1, device=dev)).int()

    def __call__(self, ix, side, length):
        """Rows, validity, age, counterparty and direction of the latest transactions of one endpoint."""
        me = (self.s if side == 0 else self.t)[ix]
        p = self.place[side, ix].long().unsqueeze(1) - torch.arange(1, length + 1, device=ix.device)
        ok = p >= self.start[me.long()].unsqueeze(1)
        r = self.rows[p.clamp(min=0)].long()
        age = self.ts[ix].unsqueeze(1) - self.ts[r]
        ok &= age > 0
        sent = self.s[r] == me.unsqueeze(1)
        return r, ok, age, torch.where(sent, self.t[r], self.s[r]), sent


class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.h, self.drop = heads, drop
        self.n1, self.n2, self.qkv, self.out = nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))

    def forward(self, x, mask):
        n, l, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(n, l, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, mask, self.drop if self.training else 0.0)
        x = x + F.dropout(self.out(a.transpose(1, 2).reshape(n, l, d)), self.drop, self.training)
        return x + F.dropout(self.ff(self.n2(x)), self.drop, self.training)


class Hist(nn.Module):
    def __init__(self, data, c):
        super().__init__()
        self.data, self.len, d, k = data, c['len'], c['dim'], data.ef.shape[1]
        self.register_buffer('freq', 1 / 10 ** torch.linspace(0, 6, 8))
        self.tok = nn.Linear(k + 16 + 5, d)
        self.query = nn.Linear(k, d)
        self.kind = nn.Parameter(torch.randn(3, d) * 0.02)
        self.layers = nn.ModuleList([Block(d, 4, c['drop']) for _ in range(c['layers'])])
        self.norm = nn.LayerNorm(d)
        self.pat = nn.Sequential(nn.Linear(data.pat.shape[1], 2 * d), nn.GELU(), nn.Dropout(c['drop']), nn.Linear(2 * d, d)) if data.pat is not None else None
        self.head = nn.Sequential(nn.Linear(3 * d + k + (d if self.pat else 0), 2 * d), nn.GELU(), nn.Dropout(c['drop']), nn.Linear(2 * d, 1))

    def forward(self, ix):
        g, ef = self.data, self.data.ef
        h = [g.hist(ix, side, self.len) for side in (0, 1)]
        other = (g.hist.t[ix], g.hist.s[ix])
        parts, ok = [(self.query(ef[ix].float()) + self.kind[0]).unsqueeze(1)], [torch.ones(len(ix), 1, dtype=torch.bool, device=ix.device)]
        for side in (0, 1):
            r, valid, age, cp, sent = h[side]
            count = [((cp.unsqueeze(2) == h[z][3].unsqueeze(1)) & h[z][1].unsqueeze(1)).sum(2) for z in (side, 1 - side)]
            a = age.float().clamp(min=0)
            w = a.unsqueeze(2) * self.freq
            f = torch.cat([g.past[r].float(), w.cos(), w.sin(), torch.stack([a.log1p() / 5, sent.float(), (cp == other[side].unsqueeze(1)).float(),
                                                                       count[0].float().log1p(), count[1].float().log1p()], 2)], 2)
            parts.append(self.tok(f) + self.kind[1 + side])
            ok.append(valid)
        x, ok = torch.cat(parts, 1), torch.cat(ok, 1)
        for b in self.layers:
            x = b(x, ok[:, None, None])
        x = self.norm(x)
        out = [x[:, 0], ef[ix].float()]
        for side in (0, 1):
            q = slice(1 + side * self.len, 1 + (side + 1) * self.len)
            m = ok[:, q].unsqueeze(2)
            out.append((x[:, q] * m).sum(1) / m.sum(1).clamp(min=1))
        if self.pat:
            out.append(self.pat(g.pat[ix].float()))
        with torch.autocast('cuda', enabled=False):  # half-precision scores would tie
            return self.head(torch.cat(out, 1).float()).squeeze(1)

    def loss(self, ix):
        return F.binary_cross_entropy_with_logits(self(ix).float(), self.data.y[ix].float())

    def score(self, ix):
        return self(ix).double()


# ---------------------------------------------------------------- training
@torch.no_grad()
def predict(model, ix):
    model.eval()
    chunk = 16384 if isinstance(model, Tab) else max(2048, int(16384 * 32 * 64 / (model.len * model.query.out_features)))
    with torch.autocast('cuda', torch.bfloat16, enabled=isinstance(model, Hist)):
        return torch.cat([model.score(i) for i in ix.split(chunk)])


def fit(data, kind, seed, cfg, report=None):
    torch.manual_seed(seed)
    c = {**(TABM if kind.startswith('tabm') else HIST), **EVAL, **cfg}
    model = (Tab if kind.startswith('tabm') else Hist)(data, c).to(data.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=c['wd'], fused=True)
    k = min(len(data.neg), c['neg'] * len(data.pos))
    best, state, best_step, step, curve, t0 = -1.0, None, 0, 0, [], time.time()
    while True:
        idx = torch.cat([data.pos, data.neg[torch.randperm(len(data.neg), device=data.dev)[:k]]])
        for b in idx[torch.randperm(len(idx), device=data.dev)].split(c['batch']):
            model.train()
            with torch.autocast('cuda', torch.bfloat16):
                loss = model.loss(b)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % c['eval_every'] == 0:
                ap = weighted_ap(predict(model, data.val), data.y[data.val].float(), data.val_w)
                curve.append(round(ap, 5))
                if ap > best + 1e-6:
                    best, best_step, state = ap, step, {n: v.detach().clone() for n, v in model.state_dict().items()}
                if report:
                    report(step, best)
                if step - best_step >= c['patience'] or step >= c['max_steps']:
                    model.load_state_dict(state)
                    return model, {'seed': seed, 'steps': step, 'best_step': best_step, 'seconds': round(time.time() - t0, 1), 'val_sampled': best,
                                   'params': sum(p.numel() for p in model.parameters())}, curve


def space(t, kind):
    c = {'lr': t.suggest_float('lr', 3e-4, 5e-3, log=True), 'wd': t.suggest_float('wd', 1e-6, 1e-2, log=True),
         'drop': t.suggest_float('drop', 0.0, 0.5), 'neg': t.suggest_categorical('neg', [10, 30, 100])}
    if kind.startswith('tabm'):
        return {**c, 'blocks': t.suggest_int('blocks', 1, 3), 'width': t.suggest_categorical('width', [128, 256]),
                'bins': t.suggest_int('bins', 8, 64), 'd_emb': t.suggest_categorical('d_emb', [8, 12])}
    return {**c, 'dim': t.suggest_categorical('dim', [32, 64, 128]), 'layers': t.suggest_int('layers', 1, 2),
            'len': t.suggest_categorical('len', [16, 32, 64])}


def search(data, kind, trials):
    def objective(t):
        def report(step, best):
            t.report(best, step)
            if t.should_prune():
                raise optuna.TrialPruned
        try:
            return fit(data, kind, 7, space(t, kind), report)[1]['val_sampled']
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            return 0.0
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=7), pruner=optuna.pruners.MedianPruner(8, 400))
    st.optimize(objective, n_trials=trials)
    return {'params': st.best_params, 'val': st.best_value, 'trials': [[t.value, t.params, t.state.name] for t in st.trials]}


def read():
    return json.load(open(STORE)) if os.path.exists(STORE) else {}


def main(name, kind, trials, seeds, default, extra, drop=(), tag=''):
    inputs = 'patterns' if kind.endswith('patterns') else kind.split('_')[1] if '_' in kind else 'attr'
    data = Rows(name, inputs, drop=drop)
    if kind.startswith('hist'):
        import recent
        recent.attach(data)
    roll = name.startswith('roll')
    key, cfg = f'{"TabFormer" if roll else name}/{kind}', extra
    if not default:
        if key not in read():
            found = search(data, kind, trials)
            json.dump({**read(), key: found}, open(STORE, 'w'), indent=1)
            print(key, 'search', round(found['val'], 4), found['params'], flush=True)
        cfg = read()[key]['params']
    log = T.Log('nochip' if drop else 'deep_default' if default else 'rolling_deep' if roll else 'deep', name)
    for s in seeds:
        if (kind + tag, s) in log.done:
            continue
        model, info, curve = fit(data, kind, s, cfg)
        out = {k: predict(model, torch.arange(*data.at[k], device=data.dev)).float() for k in data.at if k != 'train'}
        yy = {k: data.y[slice(*data.at[k])] for k in out}
        rec = {'model': kind + tag, **info, 'val_pr_auc': T.N.average_precision(out['val'], yy['val']),
               **T.measures(out['val'], yy['val'], out['test'], yy['test']), 'curve': curve}
        log.save(rec, **{k: v.cpu().numpy() for k, v in out.items()})
        print(f'{name} {kind + tag} {s}: val {rec["val_pr_auc"]:.4f} (sampled {rec["val_sampled"]:.4f}) test {rec["test_pr_auc"]:.4f} '
              f'steps {rec["steps"]} ({rec["best_step"]}) {rec["seconds"]:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('model')
    ap.add_argument('--trials', type=int, default=30)
    ap.add_argument('--seeds', nargs='*', type=int, default=T.SEEDS)
    ap.add_argument('--default', action='store_true')
    ap.add_argument('--cfg', type=json.loads, default={})
    ap.add_argument('--drop', nargs='*', type=int, default=[], help='columns of the transaction attributes to leave out')
    ap.add_argument('--tag', default='', help='appended to the model name')
    a = ap.parse_args()
    main(a.dataset, a.model, a.trials, a.seeds, a.default, a.cfg, a.drop, a.tag)
