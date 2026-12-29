"""Summaries of recent transactions against a direct computation; no feature may depend on simultaneous or later rows."""
import sys

import numpy as np
import torch

import deep as D
import recent as R


def direct(g, i, periods):
    h, out = g.hist, []
    side_rows = []
    for side in (0, 1):
        r, ok, age, cp, sent = h(torch.tensor([i]), side, R.LEN)
        k = ok[0]
        side_rows.append((r[0][k], age[0][k], cp[0][k], sent[0][k]))
    for side in (0, 1):
        r, age, cp, sent = side_rows[side]
        other = (h.t[i], h.s[i])[side]
        cols = [g.past[r].float()] + [v.float()[:, None] for v in (
            age.float().log1p(), sent, cp == other, torch.tensor([(cp == c).sum() for c in cp]),
            torch.tensor([(side_rows[1 - side][2] == c).sum() for c in cp]))]
        x = torch.cat([c.float().reshape(len(r), c.shape[1] if c.dim() == 2 else 1) for c in cols], 1).double().numpy()
        d, near = x.shape[1], (age <= periods[1]).numpy()
        mean = lambda a: a.mean(0) if len(a) else np.full(d, np.nan)
        out += [mean(x), mean(x[:5]), mean(x[near]), np.concatenate([x[:3].ravel(), np.full(d * (3 - min(3, len(x))), np.nan)])]
        out += [x.min(0), x.max(0), x.std(0)] if len(x) else [np.full(d, np.nan)] * 3
        out.append(np.array([(age <= p).sum() for p in periods] + [len(x)], float))
    return np.nan_to_num(np.concatenate(out), nan=R.NONE)


name = sys.argv[1] if len(sys.argv) > 1 else 'Elliptic'
f = R.Recent(name, 'cpu')
lo, hi = f.data.at['test']
ix = np.sort(np.random.default_rng(0).choice(hi - lo, 150, replace=False))
got, n = f('test', ix), 0
for row, i in zip(got, ix):
    want = direct(f.data, lo + i, f.periods)
    bad = np.nonzero(np.abs(row - want) > 2e-2)[0]
    assert not len(bad), (i, bad, row[bad], want[bad])
    n += int(want[-1] > 0)
if name != 'Elliptic':  # replace every simultaneous or later transaction
    i = lo + int(ix[75])
    before = f('test', ix[75:76])
    later = f.data.hist.ts >= f.data.hist.ts[i]
    f.data.past = torch.where(later[:, None], f.data.past + 3, f.data.past)
    assert np.array_equal(before, f('test', ix[75:76]))
print(name, 'passed:', got.shape[1], 'features,', n, 'of', len(ix), 'rows with a receiver history')
