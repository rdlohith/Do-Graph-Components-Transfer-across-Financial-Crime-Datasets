"""The history sampler against a direct search, no use of simultaneous or later rows, and the weighted average precision."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score

import deep as D

rng = np.random.default_rng(0)
n, dev = 3000, 'cpu'
ts, s, t = np.sort(rng.integers(0, 900, n)), rng.integers(0, 40, n), rng.integers(0, 40, n)
h = D.History(ts, s, t, dev)
ix = torch.arange(n)
for side, me in ((0, s), (1, t)):
    r, ok, age, cp, sent = h(ix, side, 8)
    for i in range(0, n, 7):
        inc = sorted([(j, k) for k, v in enumerate((s, t)) for j in np.nonzero(v == me[i])[0]])  # a self-transfer counts twice
        at = inc.index((i, side))
        want = [j for j, _ in inc[max(0, at - 8):at][::-1]]
        got = r[i][ok[i]].tolist()
        assert got == [j for j in want if ts[j] < ts[i]], (i, got, want)
        for j, c, u in zip(got, cp[i][ok[i]].tolist(), sent[i][ok[i]].tolist()):
            assert (s[j] == me[i]) == u and c == (t[j] if u else s[j])


class Fake:
    pass


g = Fake()
g.dev, g.ef, g.pat, g.y = dev, torch.randn(n, 6), None, torch.zeros(n)
g.hist, g.past = h, g.ef
m = D.Hist(g, {**D.HIST, 'len': 8}).eval()
a = m(ix[:2000]).detach()
cut = ts[1000]
later = torch.as_tensor(ts >= cut)
g.ef = g.past = torch.where(later[:, None], g.ef + 5, g.ef)
b = m(ix[:2000]).detach()
before = torch.as_tensor(ts[:2000] < cut)
assert torch.allclose(a[before], b[before], atol=1e-6) and (a - b)[~before].abs().max() > 1e-3

y, w, p = rng.integers(0, 2, 5000), rng.random(5000), np.round(rng.random(5000), 2)
assert abs(D.weighted_ap(*(torch.as_tensor(v) for v in (p, y.astype(float), w))) - average_precision_score(y, p, sample_weight=w)) < 1e-9
print('passed')
