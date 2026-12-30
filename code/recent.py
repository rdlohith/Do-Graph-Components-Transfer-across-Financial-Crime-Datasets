"""
The transactions that the history transformer reads, summarised for gradient boosting, and address histories for Elliptic.

For each endpoint of a scored transaction the latest 64 transactions are described by the token fields of deep.py:
attributes, age, direction, same counterparty, and how often the counterparty occurs in either history. Boosting gets
their mean, standard deviation, minimum and maximum, the mean over the last five and over a recent period, the last
three tokens as they are, and counts over three periods. A missing history has a value of its own (NONE), below every
other one, which keeps XGBoost's binned matrix dense.
"""
import os

import numpy as np
import pandas as pd
import torch

import bundles as B
import deep as D
import paths

LEN, NONE = 64, -100.0
MINUTES, STEPS = (60, 1440, 10080), (1, 3, 10)


class AddressHistory:
    """Elliptic: transactions of earlier time steps that share a Bitcoin address with the inputs (side 0) or the outputs
    (side 1) of the scored one. Addresses come from the Elliptic++ edge lists."""

    def __init__(self, dev, length=LEN):
        f = os.path.join(B.bdir('Elliptic'), 'history.npz')
        if not os.path.exists(f):
            build_addresses(f, length)
        h = np.load(f)
        self.rows, self.sent = torch.tensor(h['rows'], device=dev).long(), torch.tensor(h['sent'], device=dev)
        self.step = torch.tensor(h['step'], device=dev).int()
        self.node = torch.tensor(np.concatenate([np.load(os.path.join(B.bdir('Elliptic'), 'tx', f'{k}_src.npy')) for k in ('train', 'val', 'test')]), device=dev)
        self.s = self.t = torch.full((len(self.node),), -1, device=dev)  # no single counterparty

    def __call__(self, ix, side, length):
        me = self.node[ix]
        r = self.rows[me, side, :length]
        ok = r >= 0
        r = r.clamp(min=0)
        # the past transaction itself takes the place of the counterparty: it can occur in both histories
        return r, ok, self.step[me].unsqueeze(1) - self.step[r], r, self.sent[me, side, :length]


def build_addresses(path, length):
    raw = os.path.join(paths.DATA, 'elliptic_plus_plus')
    f = pd.read_csv(os.path.join(paths.DATA, 'elliptic_bitcoin_dataset', 'elliptic_txs_features.csv'), header=None, usecols=[0, 1])
    ids, step = pd.Index(f[0].values), f[1].values
    a, b = pd.read_csv(os.path.join(raw, 'AddrTx_edgelist.csv')), pd.read_csv(os.path.join(raw, 'TxAddr_edgelist.csv'))
    adr = np.unique(np.r_[a['input_address'].values.astype(str), b['output_address'].values.astype(str)], return_inverse=True)[1]
    e = pd.DataFrame({'adr': adr, 'tx': np.r_[ids.get_indexer(a['txId']), ids.get_indexer(b['txId'])], 'sent': np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)]})
    assert (e['tx'] >= 0).all()
    e = e.drop_duplicates()
    e['step'] = step[e['tx']]
    first = e.groupby('adr')['step'].transform('min')
    rows, sent = np.full((len(ids), 2, length), -1, np.int32), np.zeros((len(ids), 2, length), bool)
    for side in (0, 1):
        q = e[(e['sent'] == (side == 0)) & (e['step'] > first)][['tx', 'adr', 'step']]
        for s, g in q.groupby('step'):  # an address used thousands of times is only followed back 64 transactions
            past = e[(e['step'] < s) & e['adr'].isin(g['adr'])].sort_values(['step', 'tx']).groupby('adr').tail(length)
            m = g[['tx', 'adr']].merge(past[['adr', 'tx', 'sent', 'step']], on='adr', suffixes=('', '_past'))
            m = m.sort_values(['tx', 'step', 'tx_past', 'sent']).drop_duplicates(['tx', 'tx_past'], keep='last')
            k = m.groupby('tx').cumcount(ascending=False).values
            m, k = m[k < length], k[k < length]
            rows[m['tx'], side, k], sent[m['tx'], side, k] = m['tx_past'], m['sent']
    np.savez(path, rows=rows, sent=sent, step=step.astype(np.int32))


def attach(data):
    """Gives a deep.Rows object its histories and the attributes of past transactions."""
    if data.graph_nodes:
        data.hist = AddressHistory(data.dev)
        beh = torch.tensor(np.load(os.path.join(B.bdir(data.name), 'profiles_train.npz'))['beh'])
        data.past = beh.clamp(-20, 20).to(data.dev).half()[:, data.keep_ef]
    else:
        h = D.endpoints(data.name)
        data.hist, data.past = D.History(h['ts'], h['s'], h['t'], data.dev), data.ef
    return data


class Recent:
    """part limits the summary to one side ('sender' or 'receiver'; on TabFormer the card and the merchant), to the attributes of
    the past transactions ('content') or to their timing and counterparties ('timing')."""

    def __init__(self, name, dev, drop=(), part=None):
        self.data = attach(D.Rows(name, 'attr', dev, drop))
        self.periods = STEPS if self.data.graph_nodes else MINUTES
        side, field = self.columns().T
        k = self.data.past.shape[1]  # fields from k on: age, sent, same counterparty, its count here and in the other history
        use = {None: side >= 0, 'sender': (side == 0) & (field != k + 4), 'receiver': (side == 1) & (field != k + 4),
               'content': (field >= 0) & (field < k), 'timing': (field >= k) | (field < 0)}[part]
        self.use = torch.nonzero(use).squeeze(1).to(dev)

    def columns(self):
        """Side and field of every column of the summary, in the order of rows(); the field of a transaction count is -1."""
        d = self.data.past.shape[1] + 5
        return torch.tensor([(side, j) for side in (0, 1) for j in [*range(d)] * 9 + [-1] * (len(self.periods) + 1)])

    @torch.no_grad()
    def __call__(self, split, ix, chunk=1 << 14):
        lo, hi = self.data.at[split]
        ix = torch.arange(lo + ix.start, min(hi, lo + ix.stop)) if isinstance(ix, slice) else lo + torch.as_tensor(np.asarray(ix))
        return np.concatenate([self.rows(i.to(self.data.dev)).cpu().numpy() for i in ix.split(chunk)])

    def rows(self, ix):
        g = self.data
        h = [g.hist(ix, side, LEN) for side in (0, 1)]
        other, out = (g.hist.t[ix], g.hist.s[ix]), []
        for side in (0, 1):
            r, ok, age, cp, sent = h[side]
            count = [((cp.unsqueeze(2) == h[z][3].unsqueeze(1)) & h[z][1].unsqueeze(1)).sum(2) for z in (side, 1 - side)]
            x = torch.cat([g.past[r].float(), torch.stack([age.float().clamp(min=0).log1p(), sent.float(), (cp == other[side].unsqueeze(1)).float(),
                                                           count[0].float(), count[1].float()], 2)], 2)
            x = torch.where(ok.unsqueeze(2), x, torch.nan)
            recent = ok & (age <= self.periods[1])
            # rows of the same minute are not valid and come first; the last five start behind them
            at = ok.int().argmax(1, keepdim=True) + torch.arange(5, device=ix.device)
            ok5 = (at < LEN) & ok.gather(1, at.clamp(max=LEN - 1))
            x5 = torch.where(ok5.unsqueeze(2), x.gather(1, at.clamp(max=LEN - 1).unsqueeze(2).expand(-1, -1, x.shape[2])), torch.nan)
            out += [self._mean(x, ok), self._mean(x5, ok5), self._mean(x, recent), x5[:, :3].flatten(1),
                    torch.where(ok.unsqueeze(2), x, torch.inf).amin(1).nan_to_num(posinf=torch.nan),
                    torch.where(ok.unsqueeze(2), x, -torch.inf).amax(1).nan_to_num(neginf=torch.nan)]
            out.append((self._mean(x * x, ok) - out[-6] ** 2).clamp(min=0).sqrt())
            out.append(torch.stack([(ok & (age <= p)).sum(1) for p in self.periods] + [ok.sum(1)], 1).float())
        return torch.cat(out, 1).nan_to_num(nan=NONE)[:, self.use]

    @staticmethod
    def _mean(x, ok):
        n = ok.sum(1, keepdim=True)
        return torch.where(n > 0, torch.where(ok.unsqueeze(2), x, 0).sum(1) / n, torch.nan)
