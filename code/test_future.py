"""
The recent transactions of a scored row must not contain anything later. For several hundred test rows the summary read by
boosting and the sequences read by the history transformer are computed again from a table in which all later rows of both
parties are deleted, and then from one without the other rows of the same minute as well.
usage: python test_future.py DATASET [ROWS]     writes ../results/no_future.json
"""
import json
import os
import sys

import numpy as np
import torch

import deep as D
import recent as R
import train as T

OUT = os.path.join(os.path.dirname(T.RUNS), 'no_future.json')


class Table:
    """Stands in for deep.Rows with a few rows only."""

    def __init__(self, past, hist):
        self.past, self.hist = past, hist


def sequences(g, i):
    """What a token is made of, for both parties; invisible places are blanked."""
    out = []
    for side in (0, 1):
        r, ok, age, cp, sent = g.hist(torch.tensor([i]), side, R.LEN)
        out += [ok[0], age[0][ok[0]], sent[0][ok[0]], g.past[r[0][ok[0]]]]
    return out


def elliptic(f):
    """Address histories are stored per transaction, so every test row can be checked at once."""
    h, (a, b) = f.data.hist, f.data.at['test']
    me = h.node[a:b]
    past = h.rows[me]
    later = (past >= 0) & (h.step[past.clamp(min=0)] >= h.step[me][:, None, None])
    return {'rows': b - a, 'with_history': int((past >= 0).any(2).any(1).sum()), 'changed_without_later': int(later.any(2).any(1).sum())}


def main(name, n):
    f = R.Recent(name, 'cpu')
    if name == 'Elliptic':
        return elliptic(f)
    g, (lo, hi) = f.data, f.data.at['test']
    ts, s, t = (v.numpy() for v in (g.hist.ts, g.hist.s, g.hist.t))
    pick = lo + np.sort(np.random.default_rng(1).choice(hi - lo, n, replace=False))
    full = f.rows(torch.from_numpy(pick))
    res = {'rows': n, 'with_history': 0, 'changed_without_later': 0, 'changed_without_same_minute': 0, 'columns_changed': []}
    counts = np.nonzero(f.columns()[f.use][:, 1].numpy() == -1)[0]
    for row, i in zip(full, pick):
        near = np.nonzero((s[:i] == s[i]) | (s[:i] == t[i]) | (t[:i] == s[i]) | (t[:i] == t[i]))[0]
        for what, keep in (('later', near), ('same_minute', near[ts[near] < ts[i]])):
            keep = np.r_[keep, i]
            st = np.unique(np.r_[s[keep], t[keep]], return_inverse=True)[1]
            f.data = small = Table(g.past[keep], D.History(ts[keep], st[:len(keep)], st[len(keep):], 'cpu'))
            last = len(keep) - 1
            again = f.rows(torch.tensor([last]))[0]
            same = torch.equal(row, again) and (what != 'later' or all(torch.equal(a, b) for a, b in zip(sequences(g, i), sequences(small, last))))
            res[f'changed_without_{what}'] += int(not same)
            if what == 'same_minute' and not same:
                res['columns_changed'].append(int((row != again).sum()))
        f.data = g
        res['with_history'] += int((row[counts] > 0).any())
    return res


if __name__ == '__main__':
    name, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 500
    res = main(name, n)
    print(name, res)
    assert res['changed_without_later'] == 0
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    json.dump({**old, name: res}, open(OUT, 'w'), indent=1)
