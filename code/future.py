"""
Planted leak of unlabelled later transactions, on the negative control.

A share of all fraudulent transfers is followed by three further transfers of the sender within a week. They enter only
the graph and the node profiles, without a label, and are never scored. With profiles from the training window a test
transfer is scored without its follow-ups; with profiles from all windows they are visible, as in transductive scoring.
usage: python future.py    writes graph_WINDOW and profiles_WINDOW files next to the control dataset, for train.py
"""
import os

import numpy as np
import pandas as pd

import bundles as B

WEEK, EXTRA, SHARES = 7 * 1440, 3, (0.01, 0.1, 1.0)


def behaviour(ids, amount, n):
    """The control's profile: log transaction count, mean log amount, has sent, no history."""
    X = np.zeros((n, 4))
    for v in ids:
        X[:, 0] += np.bincount(v, minlength=n)
        X[:, 1] += np.bincount(v, weights=amount, minlength=n)
    X[:, 1] /= np.maximum(X[:, 0], 1)
    X[:, 2] = np.bincount(ids[0], minlength=n) > 0
    X[:, 0] = np.log1p(X[:, 0])
    X[:, 3] = X[:, 0] == 0
    return X.astype(np.float32)


def main():
    out = B.bdir('Control')
    tx = {c: np.concatenate([np.load(os.path.join(out, 'tx', f'{k}_{c}.npy')) for k in ('train', 'val', 'test')]) for c in ('src', 'dst', 'y')}
    df = pd.read_csv(B.CONTROL_CSV, usecols=['timestamp', 'amount'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='ISO8601')
    df = df.sort_values('timestamp', kind='stable')
    ts, amount = df['timestamp'].values.astype('datetime64[m]').astype(np.int64), np.log1p(df['amount'].values)
    m, n = len(ts), int(max(tx['src'].max(), tx['dst'].max())) + 1
    end = {'train': ts[int(m * 0.6)], 'all': ts[-1] + 1}

    def write(tag, window, s, t, a):
        G = B.write_graph(os.path.join(out, f'graph_{tag}.npz'), s, t, n)
        print(tag, window, len(s), B.write_profiles(os.path.join(out, f'profiles_{tag}.npz'), G, behaviour((s, t), a, n)), flush=True)

    write('all', 'all', tx['src'], tx['dst'], amount)
    rng = np.random.default_rng(0)
    bad = np.nonzero(tx['y'] == 1)[0]
    keep = rng.random(len(bad))  # nested shares
    at = np.repeat(bad, EXTRA)
    t2, s2, d2 = ts[at] + rng.integers(1, WEEK, len(at)), tx['src'][at], rng.integers(0, n, len(at))
    a2 = amount[rng.integers(0, m, len(at))]
    for share in SHARES:
        for window in ('train', 'all'):
            if window == 'train' and share < 1:
                continue
            hi = int(m * 0.6) if window == 'train' else m
            on = (np.repeat(keep, EXTRA) < share) & (t2 < end[window])
            write(f'future{share:g}_{window}', window, np.r_[tx['src'][:hi], s2[on]], np.r_[tx['dst'][:hi], d2[on]], np.r_[amount[:hi], a2[on]])


if __name__ == '__main__':
    main()
