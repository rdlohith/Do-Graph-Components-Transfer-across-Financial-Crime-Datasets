"""
The ablation ladder on TabFormer with a graph that is refreshed every day: a transaction on day D of the validation or test
window is scored from the pairs and profiles of all transactions before day D. A training day holds only about two
frauds, so a training step draws a calendar month instead, in proportion to its frauds, and uses the graph and profiles
from before that month. Early stopping looks at every tenth validation day. The test window opens partway through a day; the 2,934
rows of that day have no snapshot and are not scored (none is a fraud). With --frozen the training is the same, but validation and
test rows are scored from the state at the end of the training window, which separates the monthly training from the fresher graph.
usage: python daily_cards.py [--models ...] [--seeds ...] [--frozen] [--build-only]
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import aml_features as AF
import aml_snapshots as SN
import bundles as B
import nets as N
import train as T

OUT = os.path.join(B.bdir('TabFormer'), 'daily')
EVERY, EVAL_STEPS = 10, 20


def build():
    """Raw profiles before each training month and before each validation and test day."""
    if os.path.exists(os.path.join(OUT, 'starts.npy')):
        return
    os.makedirs(OUT, exist_ok=True)
    df, card, merch, nc, nm = B.tabformer_columns()
    n, m = nc + nm, len(df)
    train_end = int(m * 0.6)
    stamp = df['timestamp'].values
    day, month = stamp.astype('datetime64[D]').astype(np.int32), stamp.astype('datetime64[M]').astype(np.int32)
    # a snapshot is taken before the first row of a training month, or of a later day
    unit = np.where(np.arange(m) < train_end, month, 1_000_000 + day)
    starts = np.r_[0, np.nonzero(np.diff(unit))[0] + 1]
    hour = df['timestamp'].dt.hour.values
    w = np.column_stack([np.ones(m), np.log1p(np.abs(df['amount'].values)), (df['Errors?'].astype(str) != 'None').values,
                         df['has_location'].values == 0, (hour < 6) | (hour > 22), np.log1p(df['n_prior_24h'].values)])
    del df
    total, cg, t0 = np.zeros((n, w.shape[1])), SN.CumulativeGraph(n), time.time()
    store = np.lib.format.open_memmap(os.path.join(OUT, 'profiles.npy.part'), 'w+', np.float16, (len(starts), n, 8))
    for k, a in enumerate(starts):
        if a:
            f = AF.node_features(cg.graph())[0]
            store[k, :, 0] = np.log1p(total[:, 0])
            store[k, :, 1:6] = total[:, 1:] / np.maximum(total[:, :1], 1)
            store[k, :, 6:] = np.log1p(f[:, [AF.NODE_FEATS.index('hop2'), AF.NODE_FEATS.index('pagerank')]])
        b = starts[k + 1] if k + 1 < len(starts) else m
        s, t = card[a:b], nc + merch[a:b]
        cg.add(s, t)
        for j in range(w.shape[1]):
            for ids in (s, t):
                np.add.at(total[:, j], ids, w[a:b, j])
        if k % 200 == 0:
            print(f'snapshot {k} of {len(starts)}, {time.time() - t0:.0f}s', flush=True)
    store.flush()
    del store
    os.replace(os.path.join(OUT, 'profiles.npy.part'), os.path.join(OUT, 'profiles.npy'))
    key, first = np.unique(card * n + nc + merch, return_index=True)
    np.savez(os.path.join(OUT, 'pairs.npz'), src=key // n, dst=key % n, first=first, n=n, cards=nc, train_end=train_end)
    np.save(os.path.join(OUT, 'starts.npy'), starts)


class Snapshot(T.Data):
    def __init__(self, data, k, graph=True):
        self.dev, self.gates = data.dev, {}
        a, n = int(data.starts[k]), data.n
        on = data.first < a
        s, t = data.s[on], data.t[on]
        deg = torch.bincount(s, minlength=n) + torch.bincount(t, minlength=n)
        if graph:
            optr = F.pad(torch.bincount(s, minlength=n).cumsum(0), (1, 0))
            back = data.first[data.by_t] < a
            gptr = F.pad(deg.cumsum(0), (1, 0))  # cards come before merchants, so their rows are the directed ones
            self.g = N.Graph(gptr, torch.cat([t, data.s[data.by_t][back]]), optr, t, data.dev)
        p = data.profile(k)
        card, ld, lc = data.is_card, deg.float().log1p(), p[:, 0]
        self.raw = {'beh': torch.column_stack([p[:, :6], card, (lc == 0).float()]),
                    'struct': torch.column_stack([ld * card, ld * (1 - card), ld, lc * card, lc * (1 - card), p[:, 6:]])}
        if data.stats:
            self.prof = {j: (v - data.stats[j][0]) / data.stats[j][1] for j, v in self.raw.items()}


class Cards:
    def __init__(self, dev='cuda', frozen=False):
        build()
        self.dev, self.stats, self.frozen = dev, None, None
        p = np.load(os.path.join(OUT, 'pairs.npz'))
        self.n = int(p['n'])
        self.s, self.t, self.first = (torch.tensor(p[k].astype(np.int64), device=dev) for k in ('src', 'dst', 'first'))
        self.by_t = torch.argsort(self.t, stable=True)
        self.is_card = (torch.arange(self.n, device=dev) < int(p['cards'])).float()
        self.starts, self.store = np.load(os.path.join(OUT, 'starts.npy')), np.load(os.path.join(OUT, 'profiles.npy'), mmap_mode='r')
        d = os.path.join(B.bdir('TabFormer'), 'tx')
        self.tx, lo = {}, 0
        for k in ('train', 'val', 'test'):
            t = {c: torch.tensor(np.load(os.path.join(d, f'{k}_{c}.npy')), device=dev) for c in ('src', 'dst', 'y', 'ef')}
            t['lo'], lo = lo, lo + len(t['y'])
            t['snaps'] = [i for i, a in enumerate(self.starts) if t['lo'] <= a < lo]
            self.tx[k] = t
        last = Snapshot(self, self.tx['train']['snaps'][-1], graph=False).raw
        seen = last['beh'][:, -1] == 0
        self.stats = {k: (v[seen].mean(0), torch.where(v[seen].std(0) > 0, v[seen].std(0), 1)) for k, v in last.items()}
        y = self.tx['train']['y']
        self.months = [(k, a + torch.nonzero(y[a:b] == 1).squeeze(1), a + torch.nonzero(y[a:b] == 0).squeeze(1))
                       for k, a, b in ((k, *self.rows('train', k)) for k in self.tx['train']['snaps'][1:])]
        self.months = [m for m in self.months if len(m[1])]
        if frozen:
            self.frozen = Snapshot(self, self.tx['val']['snaps'][0])  # taken before the first validation row

    def profile(self, k):
        return torch.from_numpy(np.array(self.store[k])).to(self.dev).float()

    def rows(self, split, k):
        """Rows of the split that are scored with snapshot k."""
        lo, n = self.tx[split]['lo'], len(self.tx[split]['y'])
        b = self.starts[k + 1] if k + 1 < len(self.starts) else lo + n
        return int(self.starts[k] - lo), int(min(b - lo, n))

    @torch.no_grad()
    def predict(self, model, kind, split, every=1):
        """Scores and labels of the rows of every n-th day."""
        model.eval()
        t, out, lab = self.tx[split], [], []
        for k in t['snaps'][::every]:
            a, b = self.rows(split, k)
            snap = self.frozen or Snapshot(self, k, graph=model.graph)
            x, prof = snap.inputs(kind)
            nodes, at = torch.unique(torch.cat([t['src'][a:b], t['dst'][a:b]]), return_inverse=True)
            i, j = at.chunk(2)
            out.append(model.score(model.encode(x, getattr(snap, 'g', None), prof, nodes), i, j, t['ef'][a:b]))
            lab.append(t['y'][a:b])
            release()
        return torch.cat(out), torch.cat(lab)


def release():
    """Graphs of changing size fill the card and spill into main memory."""
    if torch.cuda.memory_reserved() > T.CACHE_LIMIT:
        torch.cuda.empty_cache()


def fit(data, kind, seed, c=T.CFG):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t = data.tx['train']
    x, prof = Snapshot(data, data.months[-1][0]).inputs(kind)
    model = N.Net(kind, x.shape[1], t['ef'].shape[1], prof[0].shape[1] if prof else None).to(data.dev)
    model.graph = N.SPEC[kind][0] != 'dense'
    opt = torch.optim.Adam(model.parameters(), lr=c['lr'], weight_decay=c['wd'], foreach=True)
    w = np.array([len(m[1]) for m in data.months], float)
    n_pos = c['batch'] // (c['neg'] + 1)
    best, best_step, state, t0 = -1.0, 0, None, time.time()
    for step in range(1, c['max_steps'] + 1):
        k, pos, neg = data.months[rng.choice(len(w), p=w / w.sum())]
        b = torch.cat([pos[torch.randint(len(pos), (n_pos,), device=data.dev)], neg[torch.randint(len(neg), (c['batch'] - n_pos,), device=data.dev)]])
        model.train()
        snap = Snapshot(data, k, graph=model.graph)
        x, prof = snap.inputs(kind)
        nodes, at = torch.unique(torch.cat([t['src'][b], t['dst'][b]]), return_inverse=True)
        i, j = at.chunk(2)
        loss = F.binary_cross_entropy_with_logits(model.score(model.encode(x, getattr(snap, 'g', None), prof, nodes), i, j, t['ef'][b]), t['y'][b].float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        release()
        if step % EVAL_STEPS == 0:
            ap = N.average_precision(*data.predict(model, kind, 'val', EVERY))
            if ap > best + 1e-6:
                best, best_step, state = ap, step, {n: v.detach().clone() for n, v in model.state_dict().items()}
            if step - best_step >= c['patience']:
                break
    model.load_state_dict(state)
    return model, {'model': kind, 'seed': seed, 'steps': step, 'best_step': best_step, 'val_sampled': best,
                   'seconds': round(time.time() - t0, 1), 'params': sum(p.numel() for p in model.parameters())}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='*', default=T.CORE)
    ap.add_argument('--seeds', nargs='*', type=int, default=T.SEEDS[:5])
    ap.add_argument('--frozen', action='store_true')
    ap.add_argument('--build-only', action='store_true')
    a = ap.parse_args()
    if a.build_only:
        build()
        raise SystemExit
    kind = 'monthly' if a.frozen else 'daily'
    data, log = Cards(frozen=a.frozen), T.Log(kind, 'TabFormer')
    for s in a.seeds:
        for m in a.models:
            if (m, s) in log.done:
                continue
            model, info = fit(data, m, s)
            (v, yv), (t, yt) = data.predict(model, m, 'val'), data.predict(model, m, 'test')
            info.update({'val_pr_auc': N.average_precision(v, yv), **T.measures(v, yv, t, yt)})
            log.save(info, val=v.cpu().numpy(), test=t.cpu().numpy())
            print(f'TabFormer {kind} {m} {s}: val {info["val_pr_auc"]:.4f} test {info["test_pr_auc"]:.4f} steps {info["steps"]} '
                  f'({info["best_step"]}) {info["seconds"]:.0f}s', flush=True)
