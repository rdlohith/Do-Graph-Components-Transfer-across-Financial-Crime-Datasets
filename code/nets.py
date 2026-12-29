"""
Encoders and the edge classifier. Neighbourhood aggregation is done by sparse matrix products on compressed rows, and
the backward pass multiplies by the transpose, so no edges x channels tensor has to be kept.
"""
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings('ignore', message='Sparse CSR')


def csr(ptr, idx, val, shape):
    return torch.sparse_csr_tensor(ptr, idx, val, size=shape, check_invariants=False)


class SpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, at):
        ctx.at = at
        return a @ x

    @staticmethod
    def backward(ctx, g):
        return ctx.at @ g, None, None


class AttSum(torch.autograd.Function):
    """sum_j alpha_ij x_j per head over the arcs of a block."""
    STEP = 1 << 16

    @staticmethod
    def forward(ctx, x, alpha, b):
        ctx.save_for_backward(x, alpha)
        ctx.b = b
        return torch.stack([csr(b.ptr, b.src, alpha[:, h], (b.n_out, b.n_in)) @ x[:, h] for h in range(x.size(1))], 1)

    @staticmethod
    def backward(ctx, grad):
        x, alpha = ctx.saved_tensors
        b = ctx.b
        gx = None
        if ctx.needs_input_grad[0]:
            at = alpha[b.perm]
            gx = torch.stack([csr(b.tptr, b.tsrc, at[:, h], (b.n_in, b.n_out)) @ grad[:, h] for h in range(x.size(1))], 1)
        ga = torch.empty_like(alpha)
        for i in range(0, alpha.size(0), AttSum.STEP):
            s, d = b.src[i:i + AttSum.STEP], b.dst[i:i + AttSum.STEP]
            ga[i:i + AttSum.STEP] = (grad.index_select(0, d) * x.index_select(0, s)).sum(-1)
        return gx, ga, None


class Block:
    """The arcs into a set of receiving nodes, renumbered: n_out receivers, n_in senders."""

    def __init__(self, src, dst, out_ids, in_ids, arcs):
        self.src, self.dst, self.out_ids, self.in_ids, self.arcs = src, dst, out_ids, in_ids, arcs
        self.n_out, self.n_in = len(out_ids), len(in_ids)
        self.ptr = self._ptr(dst, self.n_out)
        self.tptr = self._ptr(src, self.n_in)
        self.perm = torch.argsort(src, stable=True)
        self.tsrc = dst[self.perm]
        self.own = torch.searchsorted(in_ids, out_ids)

    @staticmethod
    def _ptr(row, n):
        p = torch.zeros(n + 1, dtype=torch.long, device=row.device)
        p[1:] = torch.bincount(row, minlength=n).cumsum(0)
        return p


class Graph:
    """Undirected pairs with self-loops (attention) and normalised operators for the other layers."""

    def __init__(self, gptr, gidx, optr, oidx, dev):
        n = len(gptr) - 1
        self.n, self.dev = n, dev
        gptr, gidx = torch.as_tensor(gptr, device=dev).long(), torch.as_tensor(gidx, device=dev).long()
        optr, oidx = torch.as_tensor(optr, device=dev).long(), torch.as_tensor(oidx, device=dev).long()
        self.und = self._pair(gptr, gidx)
        self.dir = self._pair(optr, oidx)
        row = torch.repeat_interleave(torch.arange(n, device=dev), gptr.diff())
        loops = torch.arange(n, device=dev)
        key = torch.cat([row * n + gidx, loops * n + loops]).sort().values
        self.dst, self.src = key // n, key % n
        self.ptr = torch.zeros(n + 1, dtype=torch.long, device=dev)
        self.ptr[1:] = torch.bincount(self.dst, minlength=n).cumsum(0)
        self.is_loop = self.src == self.dst
        self.ops = {}
        self.full = Block(self.src, self.dst, loops, loops, torch.arange(len(key), device=dev))

    def blocks(self, nodes, depth):
        """Blocks from the first layer to the last that together give the last layer's output at the sorted nodes."""
        out, number = [], torch.empty(self.n, dtype=torch.long, device=self.dev)
        for _ in range(depth):
            need = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            need[nodes] = True
            arcs = torch.nonzero(need[self.dst]).squeeze(1)
            src, dst = self.src[arcs], self.dst[arcs]
            number[nodes] = torch.arange(len(nodes), device=self.dev)
            dst = number[dst]
            need.zero_()[src] = True
            senders = torch.nonzero(need).squeeze(1)
            number[senders] = torch.arange(len(senders), device=self.dev)
            out.append(Block(number[src], dst, nodes, senders, arcs))
            nodes = senders
        return out[::-1]

    def _pair(self, ptr, idx):
        n = len(ptr) - 1
        row = torch.repeat_interleave(torch.arange(n, device=idx.device), ptr.diff())
        order = torch.argsort(idx * n + row)
        tptr = torch.zeros(n + 1, dtype=torch.long, device=idx.device)
        tptr[1:] = torch.bincount(idx, minlength=n).cumsum(0)
        return ptr, idx, row, tptr, row[order], idx[order]

    def op(self, kind):
        """(A, A^T) with A x: 'mean' and 'sum' over neighbours, 'gcn', 'out'/'in' means over receivers/senders."""
        if kind in self.ops:
            return self.ops[kind]
        n, sq = self.n, (self.n, self.n)
        ptr, idx, row, tptr, tidx, trow = self.dir if kind in ('in', 'out') else self.und
        deg = ptr.diff().clamp(min=1).float()
        tdeg = tptr.diff().clamp(min=1).float()
        if kind == 'gcn':
            d = self.ptr.diff().float() ** -0.5
            a = csr(self.ptr, self.src, d[self.dst] * d[self.src], sq)
            out = (a, a)
        elif kind == 'sum':
            a = csr(ptr, idx, torch.ones(len(idx), device=idx.device), sq)
            out = (a, a)
        elif kind == 'in':
            out = (csr(tptr, tidx, 1 / tdeg[trow], sq), csr(ptr, idx, 1 / tdeg[idx], sq))
        else:
            out = (csr(ptr, idx, 1 / deg[row], sq), csr(tptr, tidx, 1 / deg[tidx], sq))
        self.ops[kind] = out
        return out


class SAGE(nn.Module):
    def __init__(self, d_in, d_out, kind='mean'):
        super().__init__()
        self.kind, self.nb, self.own = kind, nn.Linear(d_in, d_out), nn.Linear(d_in, d_out, bias=False)

    def forward(self, x, g, prof=None):
        return self.nb(SpMM.apply(x, *g.op(self.kind))) + self.own(x)


class SAGEDir(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.a, self.b = SAGE(d_in, d_out, 'in'), SAGE(d_in, d_out, 'out')

    def forward(self, x, g, prof=None):
        return self.a(x, g) + self.b(x, g)


class GCN(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin, self.bias = nn.Linear(d_in, d_out, bias=False), nn.Parameter(torch.zeros(d_out))
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, g, prof=None):
        return SpMM.apply(self.lin(x), *g.op('gcn')) + self.bias


class GIN(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, d_out), nn.BatchNorm1d(d_out), nn.ReLU(), nn.Linear(d_out, d_out))

    def forward(self, x, g, prof=None):
        return self.mlp(x + SpMM.apply(x, *g.op('sum')))


class Dense(nn.Linear):
    def forward(self, x, g=None, prof=None):
        return super().forward(x)


class GAT(nn.Module):
    """Graph attention with self-loops and a linear skip connection; gate_dim adds a bias to the attention logits that
    is computed from the two endpoints' profiles."""

    def __init__(self, d_in, d_out, heads, gate_dim=None, skip=True):
        super().__init__()
        self.h, self.c = heads, d_out
        self.lin, self.res = nn.Linear(d_in, heads * d_out, bias=False), nn.Linear(d_in, heads * d_out, bias=False) if skip else None
        self.a_src, self.a_dst = (nn.Parameter(torch.empty(1, heads, d_out)) for _ in range(2))
        self.bias = nn.Parameter(torch.zeros(heads * d_out))
        self.gate = nn.ModuleList([nn.Linear(2 * gate_dim + 1, 16), nn.Linear(16, heads)]) if gate_dim else None
        for p in (self.lin.weight, *([self.res.weight] if skip else []), self.a_src, self.a_dst):
            nn.init.xavier_uniform_(p)
        self.last_gate = None

    def _gate(self, prof, b):
        z, dist = prof
        k = z.size(1)
        w, c = self.gate[0].weight, self.gate[0].bias
        # the first linear layer splits into a receiver part, a sender part and a distance part
        hi, hj = z[b.out_ids] @ w[:, :k].T + c, z[b.in_ids] @ w[:, k:2 * k].T
        h = hi.index_select(0, b.dst) + hj.index_select(0, b.src) + dist.index_select(0, b.arcs) * w[:, -1]
        return self.gate[1](F.relu(h))

    def forward(self, x, b, prof=None):
        """x holds the block's sending nodes; returns its receiving nodes."""
        xw = self.lin(x).view(b.n_in, self.h, self.c)
        e = F.leaky_relu((xw * self.a_src).sum(-1).index_select(0, b.src)
                         + (xw[b.own] * self.a_dst).sum(-1).index_select(0, b.dst), 0.2)
        if self.gate is not None:
            u = self._gate(prof, b)
            self.last_gate = u.detach()
            e = e + u
        ix = b.dst.unsqueeze(1).expand_as(e)
        top = torch.full((b.n_out, self.h), -torch.inf, device=x.device).scatter_reduce_(0, ix, e.detach(), 'amax')
        ex = (e - top.index_select(0, b.dst)).exp()
        total = torch.zeros((b.n_out, self.h), device=x.device).index_add(0, b.dst, ex)
        out = AttSum.apply(xw, ex / total.index_select(0, b.dst), b).reshape(b.n_out, -1)
        return out + self.bias + (self.res(x[b.own]) if self.res is not None else 0)


# model -> (layer, structural profile among the inputs, profile the gate is conditioned on)
SPEC = {'mlp': ('dense', False, None), 'mlp_struct': ('dense', True, None),
        'gcn': ('gcn', False, None), 'gin': ('gin', False, None),
        'sage': ('sage', False, None), 'sage_dir': ('sage_dir', False, None),
        'gat': ('gat', False, None), 'gat_struct': ('gat', True, None),
        'magat': ('gat', True, 'struct'), 'magat_reach': ('gat', True, 'reach'), 'magat_motif4': ('gat', True, 'motif4'),
        'magat_aux': ('gat', True, 'struct'), 'vgat': ('gat', True, 'beh')}


class Net(nn.Module):
    def __init__(self, kind, d_node, d_edge, d_gate=None, hid=64, depth=2, heads=4, drop=0.3, skip=True):
        super().__init__()
        layer = SPEC[kind][0]
        self.drop, self.convs, d, self.attention = drop, nn.ModuleList(), d_node, layer == 'gat'
        for i in range(depth):
            if layer == 'gat':
                h = 1 if i == depth - 1 else heads
                self.convs.append(GAT(d, hid, h, d_gate, skip))
                d = hid * h
            else:
                self.convs.append({'dense': Dense, 'gcn': GCN, 'gin': GIN, 'sage': SAGE, 'sage_dir': SAGEDir}[layer](d, hid))
                d = hid
        self.head = nn.Sequential(nn.Linear(2 * d + d_edge, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 32), nn.ReLU(),
                                  nn.Linear(32, 1))
        self.aux = nn.Linear(d, 1) if kind == 'magat_aux' else None

    def encode(self, x, g, prof=None, nodes=None):
        """Embeddings of all nodes, or of the given sorted nodes."""
        if self.attention:
            steps = [g.full] * len(self.convs) if nodes is None else g.blocks(nodes, len(self.convs))
            x = x[steps[0].in_ids]
        else:
            steps = [g] * len(self.convs)
        for i, conv in enumerate(self.convs):
            x = conv(x, steps[i], prof)
            if i < len(self.convs) - 1:
                x = F.dropout(F.relu(x), self.drop, self.training)
        return x if self.attention or nodes is None else x[nodes]

    def score(self, emb, s, t, ef):
        return self.head(torch.cat([emb[s], emb[t], ef], 1)).squeeze(-1)


def average_precision(score, y):
    """Step-function average precision with ties grouped; y is a 0/1 tensor."""
    s, o = score.sort(descending=True)
    last = torch.ones(len(s), dtype=torch.bool, device=s.device)
    last[:-1] = s[1:] != s[:-1]
    tp = y[o].double().cumsum(0)[last]
    k = torch.nonzero(last).squeeze(1) + 1
    gain = torch.diff(tp, prepend=tp.new_zeros(1))
    return float((gain * tp / k).sum() / tp[-1])
