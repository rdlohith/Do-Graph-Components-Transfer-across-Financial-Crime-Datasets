"""Chunked, recomputed message passing against a direct implementation, and the no-look-ahead rule of the daily graph."""
import numpy as np
import torch
import torch.nn.functional as F

import txgnn as X

torch.manual_seed(0)
n, e = 300, 5000
g = {'n': n, 's': torch.randint(0, n, (e,), device='cuda'), 't': torch.randint(0, n, (e,), device='cuda'),
     'raw': torch.randn(e, 9, device='cuda'), 'y': torch.randint(0, 2, (e,), device='cuda'), 'day': np.sort(np.random.default_rng(0).integers(0, 10, e)),
     'rows': np.array([0, 3000, 4000, 5000, 5000])}
g['ef'], g['extra'] = g['raw'][:, :6], g['raw'][:, 6:]
net = X.TxGNN(6, 3).cuda().double()
g['raw'], g['ef'] = g['raw'].double(), g['ef'].double()


def direct(x0, m):
    x, h, s, t = net.x0.expand(n, -1), net.enc(g['raw'][:m]), g['s'][:m], g['t'][:m]
    for i in range(2):
        if i == 1:
            h = h + net.edge(torch.cat([x[s], x[t], h], 1)) / 2
        z = torch.zeros_like(x)
        a = net.up_f[i](x + z.index_add(0, t, F.relu(x[s] + net.fwd[i](h))))
        b = net.up_r[i](x + z.index_add(0, s, F.relu(x[t] + net.rev[i](h))))
        x = (x + F.relu(net.bn[i](a + b))) / 2
    return x


def grads(f):
    net.zero_grad()
    x = f()
    (x ** 2).sum().backward()
    return x.detach(), [p.grad.clone() for p in net.parameters() if p.grad is not None]


X.CHUNK = 700
x1, g1 = grads(lambda: direct(None, 3000))
x2, g2 = grads(lambda: net.encode(g, 3000))
assert torch.allclose(x1, x2) and len(g1) == len(g2) and all(torch.allclose(a, b) for a, b in zip(g1, g2))

# daily scores of a day must not change when that day's and later transactions are altered
p1 = X.predict(net, g, 1, 'daily')
d = g['day'][3000]
k = int(np.searchsorted(g['day'], d))
g['raw'][k:] += 1.0
p2 = X.predict(net, g, 1, 'daily')
same = torch.tensor(g['day'][3000:4000] == d, device='cuda')
p3 = X.predict(net, g, 1, 'daily')
noise = (p3 - p2).abs().max()  # index_add on the GPU is not bitwise reproducible
print('same day %.1e  later days %.1e  repeat %.1e' % ((p1 - p2)[same].abs().max(), (p1 - p2)[~same].abs().max(), noise))
assert torch.allclose(p1[same], p2[same], rtol=1e-10, atol=1e-10) and (p1 - p2)[~same].abs().min() > 1e-6
print('passed')
