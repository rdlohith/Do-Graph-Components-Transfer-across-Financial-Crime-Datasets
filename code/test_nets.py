"""Checks the sparse layers against PyTorch Geometric and average_precision against scikit-learn."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch_geometric.nn import GATConv, GCNConv, GINConv, SAGEConv

import aml_snapshots as SN
import nets as N

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
rng = np.random.default_rng(0)
n = 400
cg = SN.CumulativeGraph(n)
cg.add(rng.integers(0, n - 5, 2500), rng.integers(0, n - 5, 2500))
G = cg.graph()
g = N.Graph(G['gptr'], G['gidx'], G['optr'], G['oidx'], dev)
und = torch.tensor(np.vstack([G['gidx'], np.repeat(np.arange(n), np.diff(G['gptr']))]).astype(np.int64), device=dev)
out = torch.tensor(np.vstack([np.repeat(np.arange(n), np.diff(G['optr'])), G['oidx']]).astype(np.int64), device=dev)
x0 = torch.randn(n, 12, device=dev)


def same(name, mine, ref, pairs):
    """Equal outputs and equal gradients for the inputs and every shared parameter."""
    res = []
    for f, params in ((mine, [p for p, _ in pairs]), (ref, [q for _, q in pairs])):
        x = x0.clone().requires_grad_()
        y = f(x)
        w = torch.linspace(-1, 1, y.numel(), device=dev).view_as(y)
        res.append([y] + list(torch.autograd.grad((y * w).sum(), [x] + params)))
    err = max(float((a - b).abs().max() / b.abs().max().clamp(min=1e-6)) for a, b in zip(*res))
    print(f'{name:10s} max relative error {err:.1e}')
    assert err < 2e-4, name


def tie(a, b):
    b.data.copy_(a.data.view_as(b))
    return a, b


m, r = N.SAGE(12, 8).to(dev), SAGEConv(12, 8).to(dev)
same('sage', lambda x: m(x, g), lambda x: r(x, und), [tie(m.nb.weight, r.lin_l.weight), tie(m.own.weight, r.lin_r.weight)] + [tie(m.nb.bias, r.lin_l.bias)])
for kind, ei in (('in', out), ('out', out.flip(0))):
    m1, r1 = N.SAGE(12, 8, kind).to(dev), SAGEConv(12, 8).to(dev)
    same('sage ' + kind, lambda x: m1(x, g), lambda x: r1(x, ei), [tie(m1.nb.weight, r1.lin_l.weight), tie(m1.own.weight, r1.lin_r.weight), tie(m1.nb.bias, r1.lin_l.bias)])
m2, r2 = N.GCN(12, 8).to(dev), GCNConv(12, 8).to(dev)
same('gcn', lambda x: m2(x, g), lambda x: r2(x, und), [tie(m2.lin.weight, r2.lin.weight)])
m3 = N.GIN(12, 8).to(dev).eval()
r3 = GINConv(m3.mlp).to(dev).eval()
same('gin', lambda x: m3(x, g), lambda x: r3(x, und), [(m3.mlp[0].weight,) * 2])
m4, r4 = N.GAT(12, 8, 4).to(dev), GATConv(12, 8, heads=4, residual=True).to(dev)
same('gat', lambda x: m4(x, g.full), lambda x: r4(x, und), [tie(m4.lin.weight, r4.lin.weight), tie(m4.a_src, r4.att_src), tie(m4.a_dst, r4.att_dst), tie(m4.res.weight, r4.res.weight)])

# the split gate equals the plain two-layer MLP on [z_i, z_j, |z_i - z_j|]
m5 = N.GAT(12, 8, 4, gate_dim=5).to(dev)
z = torch.randn(n, 5, device=dev)
d = (z[g.dst] - z[g.src]).norm(dim=-1, keepdim=True)
plain = m5.gate[1](torch.relu(m5.gate[0](torch.cat([z[g.dst], z[g.src], d], 1))))
assert torch.allclose(m5._gate((z, d), g.full), plain, atol=1e-5)
print('gate       ok')

# restricting to a batch's two-hop neighbourhood changes neither the embeddings nor the gradients
for kind in ('gat', 'vgat'):
    net = N.Net(kind, 12, 3, 5 if kind == 'vgat' else None).to(dev).eval()
    prof = (z, d) if kind == 'vgat' else None
    nodes = torch.unique(torch.randint(0, n, (25,), device=dev))
    grads = []
    for y in (net.encode(x0, g, prof)[nodes], net.encode(x0, g, prof, nodes)):
        grads.append([y] + list(torch.autograd.grad((y * torch.linspace(-1, 1, y.numel(), device=dev).view_as(y)).sum(), net.convs.parameters())))
    names = ['output'] + [k for k, _ in net.convs.named_parameters()]
    for k, a, b in zip(names, *grads):
        if k.endswith('gate.1.bias'):  # softmax ignores a constant shift, so the true gradient is zero
            assert max(float(a.abs().max()), float(b.abs().max())) < 1e-4, k
            continue
        assert float((a - b).abs().max() / a.abs().max()) < 1e-4, (kind, k)
    print(f'blocks {kind} ok')

for _ in range(5):
    y = rng.random(50000) < 0.01
    s = np.round(rng.random(50000) + 0.3 * y, 3).astype(np.float32)
    assert abs(N.average_precision(torch.tensor(s, device=dev), torch.tensor(y, device=dev)) - average_precision_score(y, s)) < 1e-9
print('average precision ok')
