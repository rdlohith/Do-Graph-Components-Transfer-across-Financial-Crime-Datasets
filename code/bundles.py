"""
Builds the arrays every experiment reads, one directory per dataset under CACHE.

  tx/<split>_{src,dst,y,ef,cluster}.npy    scored transactions (splits: train, val, test, and tail on AML)
  graph_<window>.npz                       distinct pairs seen in the window (train or all)
  profiles_<window>.npz                    behavioural and structural node profiles of the window

Graph and profile windows are stored separately so that the two can be varied independently.
usage: python bundles.py HI-Small LI-Small TabFormer Control Elliptic roll0..roll4
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import aml_data as A
import aml_features as AF
import aml_snapshots as SN
import paths

CACHE = os.path.join(paths.CACHE, 'j45')
D2 = os.path.join(paths.CACHE, 'd2', 'd2_features_v2.parquet')
CONTROL_CSV = os.path.join(paths.DATA, 'financial_fraud_detection_dataset.csv')
# profile entries that exist on every graph, including bipartite ones
REACH = ['out_deg', 'in_deg', 'deg', 'out_tx', 'in_tx', 'hop2', 'pagerank']


def bdir(name):
    return os.path.join(CACHE, name)


def scale(X, mask):
    mu, sd = X[mask].mean(0), X[mask].std(0)
    sd[sd == 0] = 1
    return ((X - mu) / sd).astype(np.float32)


def bipartite_motifs(G, n_left):
    """Four-cycles through each node of a bipartite graph and the share of possible ones that are closed."""
    import scipy.sparse as sp
    n = G['n']
    B = sp.csr_matrix((np.ones(len(G['oidx']), np.float32), G['oidx'], G['optr']), shape=(n, n))[:n_left, n_left:]
    K = np.asarray((B @ B.T).todense(), np.float64)  # shared right-hand neighbours of every pair of left nodes
    d = np.diag(K).copy()
    off = K * (K - 1) / 2
    np.fill_diagonal(off, 0)
    left = off.sum(1)
    possible_left = (np.minimum.outer(d, d) * (np.minimum.outer(d, d) - 1) / 2)
    np.fill_diagonal(possible_left, 0)
    possible_left = np.where(K > 0, possible_left, 0).sum(1)
    BT = B.T.tocsr()
    KB = np.asarray(B.T @ K)  # right x left
    coo = BT.tocoo()
    quad = np.bincount(coo.row, weights=KB[coo.row, coo.col], minlength=n - n_left)
    self_ = np.bincount(coo.row, weights=d[coo.col], minlength=n - n_left)
    k = np.diff(BT.indptr).astype(np.float64)
    right = (quad - self_ - k * (k - 1)) / 2
    possible_right = (self_ - k) * (k - 1) / 2  # paths m - c - m' closed through another card of m
    out = np.zeros((n, 2), np.float64)
    out[:n_left, 0], out[n_left:, 0] = left, right
    out[:n_left, 1] = left / np.maximum(possible_left, 1)
    out[n_left:, 1] = right / np.maximum(possible_right, 1)
    return out.astype(np.float32)


def write_graph(path, src, dst, n):
    cg = SN.CumulativeGraph(n)
    for a in range(0, len(src), 20_000_000):
        cg.add(src[a:a + 20_000_000], dst[a:a + 20_000_000])
    G = cg.graph()
    np.savez(path, optr=G['optr'], oidx=G['oidx'], gptr=G['gptr'], gidx=G['gidx'])
    return G


def write_profiles(path, G, beh, n_left=None):
    struct, _ = AF.node_features(G)
    keep = [j for j in range(struct.shape[1]) if struct[:, j].std() > 0]
    names = [AF.NODE_FEATS[j] for j in keep]
    active = beh[:, -1] == 0  # last profile column: no transaction in the window
    s = scale(np.log1p(np.maximum(struct[:, keep], 0)), active)
    out = {'beh': scale(beh, active), 'struct': s, 'reach': s[:, [names.index(c) for c in REACH]]}
    if n_left is not None:
        out['motif4'] = np.concatenate([s, scale(np.log1p(bipartite_motifs(G, n_left)), active)], 1)
    np.savez(path, names=np.array(names), **out)
    return {'active_nodes': int(active.sum()), 'directed_pairs': int(len(G['oidx'])),
            'undirected_edges': int(len(G['gidx']) // 2), 'structure': names}


def write_splits(out, splits, src, dst, y, ef, cluster, tr):
    os.makedirs(os.path.join(out, 'tx'), exist_ok=True)
    mu, sd = ef[tr].mean(0), ef[tr].std(0)
    sd[sd == 0] = 1
    info = {}
    for k, ix in splits.items():
        for name, v in (('src', src[ix].astype(np.int64)), ('dst', dst[ix].astype(np.int64)),
                        ('y', y[ix].astype(np.int8)), ('cluster', cluster[ix].astype(np.int64)),
                        ('ef', ((ef[ix] - mu) / sd).astype(np.float32))):
            np.save(os.path.join(out, 'tx', f'{k}_{name}.npy'), v)
        info[k] = {'rows': int(ix.stop - ix.start), 'positives': int(y[ix].sum()), 'prevalence': float(y[ix].mean()),
                   'clusters': int(len(np.unique(cluster[ix]))),
                   'clusters_with_positives': int(len(np.unique(cluster[ix][y[ix] == 1])))}
    return info


# ---------------------------------------------------------------- AML
def core_end(ts):
    """Rows before the first day with less than 1% of the median daily volume."""
    days, counts = np.unique(np.asarray(ts, np.int64) // 1440, return_counts=True)
    low = days[counts < 0.01 * np.median(counts)]
    return len(ts) if not len(low) else int(np.searchsorted(ts, low[0] * 1440))


def aml_edge_features(d):
    ts = np.asarray(d['ts'], np.int64)
    hour = (ts % 1440) // 60
    ar, ap = np.asarray(d['amt_recv'], np.float32), np.asarray(d['amt_paid'], np.float32)
    fmt = np.asarray(d['fmt'])
    cols = [np.log1p(ar), np.log1p(ap), hour, ((ts // 1440) + 5) % 7, (hour < 6) | (hour > 22),
            np.asarray(d['src_ent']) == np.asarray(d['dst_ent']), np.asarray(d['from_bank']) == np.asarray(d['to_bank']),
            np.asarray(d['cur_recv']) != np.asarray(d['cur_paid']), np.log1p(np.clip(ar / (ap + 1e-5), 0, 1e6))]
    cols += [fmt == k for k in range(len(A.FORMATS))]
    return np.column_stack([np.asarray(c, np.float32) for c in cols])


def aml_behaviour(d, hi, n):
    s, t = np.asarray(d['src_ent'][:hi]), np.asarray(d['dst_ent'][:hi])
    F = len(A.FORMATS)
    co, ci = np.bincount(s, minlength=n), np.bincount(t, minlength=n)
    def mean_out(w):
        return np.bincount(s, weights=w, minlength=n) / np.maximum(co, 1)
    fmt = np.bincount(s.astype(np.int64) * F + np.asarray(d['fmt'][:hi]), minlength=n * F).reshape(n, F)
    amt_in = np.bincount(t, weights=np.log1p(np.asarray(d['amt_recv'][:hi], np.float64)), minlength=n)
    X = np.column_stack([np.log1p(co), np.log1p(ci), mean_out(np.log1p(np.asarray(d['amt_paid'][:hi], np.float64))),
                         amt_in / np.maximum(ci, 1),
                         mean_out(np.asarray(d['cur_recv'][:hi]) != np.asarray(d['cur_paid'][:hi])),
                         mean_out(np.asarray(d['from_bank'][:hi]) == np.asarray(d['to_bank'][:hi])),
                         mean_out(s == t), fmt / np.maximum(co, 1)[:, None], (co + ci) == 0])
    return X.astype(np.float32)


def aml_columns(variant):
    """Time-sorted columns with entities renumbered to those that occur in a transaction."""
    d = {k: np.asarray(v) for k, v in A.load(variant).items()}
    ids, inv = np.unique(np.r_[d['src_ent'], d['dst_ent']], return_inverse=True)
    m = len(d['ts'])
    d['src_ent'], d['dst_ent'] = inv[:m].astype(np.int64), inv[m:].astype(np.int64)
    return d, len(ids)


def build_aml(variant):
    d, n = aml_columns(variant)
    core = core_end(d['ts'])
    (a0, a1), (b0, b1), (c0, c1) = A.split_bounds(core)
    out = bdir(variant)
    splits = {'train': slice(a0, a1), 'val': slice(b0, b1), 'test': slice(c0, c1), 'tail': slice(core, len(d['ts']))}
    info = {'n': n, 'splits': write_splits(out, splits, d['src_ent'], d['dst_ent'], d['label'],
                                          aml_edge_features(d), d['src_ent'], splits['train'])}
    for w, hi in (('train', a1), ('all', core)):
        G = write_graph(os.path.join(out, f'graph_{w}.npz'), d['src_ent'][:hi], d['dst_ent'][:hi], n)
        info[f'graph_{w}'] = write_profiles(os.path.join(out, f'profiles_{w}.npz'), G, aml_behaviour(d, hi, n))
    return info


# ---------------------------------------------------------------- card fraud
def tabformer_columns():
    df = pd.read_parquet(D2, columns=['user_card', 'merchant', 'is_fraud', 'Use Chip', 'Errors?', 'MCC', 'timestamp', 'amount',
                                      'n_prior_1h', 'n_prior_24h', 'spend_z', 'geo_km', 'secs_since_last',
                                      'merchant_prior_count', 'cold_start_spend', 'cold_start_geo', 'has_location'])
    card = np.unique(df['user_card'].values, return_inverse=True)[1].astype(np.int64)
    merch = np.unique(df['merchant'].values, return_inverse=True)[1].astype(np.int64)
    return df, card, merch, int(card.max()) + 1, int(merch.max()) + 1


def tabformer_edge_features(df, tr):
    hour = df['timestamp'].dt.hour.values
    chip = pd.get_dummies(df['Use Chip'].astype(str), dtype=np.float32)
    err = (df['Errors?'].astype(str) != 'None').values.astype(np.float32)
    mcc = df['MCC'].map(df['MCC'].iloc[tr].value_counts(normalize=True)).fillna(0).values
    cols = [np.log1p(np.abs(df['amount'].values)), df['amount'].values < 0, *chip.values.T, err, mcc,
            np.log1p(df['n_prior_1h'].values), np.log1p(df['n_prior_24h'].values), np.clip(df['spend_z'].values, -20, 20),
            np.log1p(df['geo_km'].values), np.log1p(np.maximum(df['secs_since_last'].values, 0)),
            np.log1p(df['merchant_prior_count'].values), df['cold_start_spend'].values, df['cold_start_geo'].values,
            df['has_location'].values, np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
            df['timestamp'].dt.dayofweek.values]
    X = np.empty((len(df), len(cols)), np.float32)
    for j, c in enumerate(cols):
        X[:, j] = c
    return X, err, hour, list(chip.columns)


def tabformer_behaviour(df, card, merch, nc, n, err, hour, hi):
    t = df.iloc[:hi]
    X = np.zeros((n, 8))
    w = [np.log1p(np.abs(t['amount'].values)), err[:hi], t['has_location'].values == 0,
         (hour[:hi] < 6) | (hour[:hi] > 22), np.log1p(t['n_prior_24h'].values)]
    for ids in (card[:hi], nc + merch[:hi]):
        X[:, 0] += np.bincount(ids, minlength=n)
        for j, v in enumerate(w):
            X[:, j + 1] += np.bincount(ids, weights=v, minlength=n)
    X[:, 1:6] /= np.maximum(X[:, :1], 1)
    X[:, 0] = np.log1p(X[:, 0])
    X[:nc, 6] = 1
    X[:, 7] = X[:, 0] == 0
    return X.astype(np.float32)


def build_tabformer(name, cuts=None, windows=('train', 'all')):
    df, card, merch, nc, nm = tabformer_columns()
    n, m = nc + nm, len(df)
    a, b, c = [int(m * f) for f in (cuts or (0.6, 0.8, 1.0))]
    out = bdir(name)
    y = df['is_fraud'].values.astype(np.int8)
    ef, err, hour, channels = tabformer_edge_features(df, slice(0, a))
    splits = {'train': slice(0, a), 'val': slice(a, b), 'test': slice(b, c)}
    info = {'n': n, 'cards': nc, 'splits': write_splits(out, splits, card, nc + merch, y, ef, card, splits['train'])}
    ch = df['Use Chip'].astype(str).values
    for k, ix in splits.items():
        f = y[ix] == 1
        info['splits'][k].update(start=str(df['timestamp'].iloc[ix.start])[:10], end=str(df['timestamp'].iloc[ix.stop - 1])[:10],
                                 fraud_channel={u: float((ch[ix][f] == u).mean()) for u in channels})
    del ef
    for w in windows:
        hi = a if w == 'train' else c
        G = write_graph(os.path.join(out, f'graph_{w}.npz'), card[:hi], nc + merch[:hi], n)
        beh = tabformer_behaviour(df, card, merch, nc, n, err, hour, hi)
        info[f'graph_{w}'] = write_profiles(os.path.join(out, f'profiles_{w}.npz'), G, beh, n_left=nc)
    return info


# ---------------------------------------------------------------- negative control
def build_control(name='Control'):
    df = pd.read_csv(CONTROL_CSV, usecols=['timestamp', 'sender_account', 'receiver_account', 'amount', 'transaction_type',
                                           'merchant_category', 'location', 'device_used', 'is_fraud',
                                           'time_since_last_transaction', 'spending_deviation_score', 'velocity_score',
                                           'geo_anomaly_score', 'payment_channel'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='ISO8601')
    df = df.sort_values('timestamp', kind='stable').reset_index(drop=True)
    m = len(df)
    a, b = int(m * 0.6), int(m * 0.8)
    acc, inv = np.unique(np.r_[df['sender_account'].values, df['receiver_account'].values], return_inverse=True)
    src, dst, n = inv[:m].astype(np.int64), inv[m:].astype(np.int64), len(acc)
    y = df['is_fraud'].values.astype(np.int8)
    hour = df['timestamp'].dt.hour.values
    oh = pd.get_dummies(df[['transaction_type', 'merchant_category', 'location', 'device_used', 'payment_channel']].astype(str),
                        dtype=np.float32).values
    ef = np.column_stack([np.log1p(df['amount'].values), oh,
                          np.log1p(df['time_since_last_transaction'].fillna(-1).clip(lower=0).values),
                          df['spending_deviation_score'].values, df['velocity_score'].values, df['geo_anomaly_score'].values,
                          np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                          df['timestamp'].dt.dayofweek.values]).astype(np.float32)
    splits = {'train': slice(0, a), 'val': slice(a, b), 'test': slice(b, m)}
    out = bdir(name)
    info = {'n': n, 'splits': write_splits(out, splits, src, dst, y, ef, src, splits['train'])}
    la = np.log1p(df['amount'].values[:a])
    beh = np.zeros((n, 4))
    for ids in (src[:a], dst[:a]):
        beh[:, 0] += np.bincount(ids, minlength=n)
        beh[:, 1] += np.bincount(ids, weights=la, minlength=n)
    beh[:, 1] /= np.maximum(beh[:, 0], 1)
    beh[:, 2] = np.bincount(src[:a], minlength=n) > 0
    beh[:, 0] = np.log1p(beh[:, 0])
    beh[:, 3] = beh[:, 0] == 0
    G = write_graph(os.path.join(out, 'graph_train.npz'), src[:a], dst[:a], n)
    info['graph_train'] = write_profiles(os.path.join(out, 'profiles_train.npz'), G, beh.astype(np.float32))
    return info


# ---------------------------------------------------------------- Elliptic (transactions are nodes)
def build_elliptic(name='Elliptic'):
    raw = os.path.join(paths.DATA, 'elliptic_bitcoin_dataset')
    f = pd.read_csv(os.path.join(raw, 'elliptic_txs_features.csv'), header=None)
    cl = pd.read_csv(os.path.join(raw, 'elliptic_txs_classes.csv')).set_index('txId')['class']
    e = pd.read_csv(os.path.join(raw, 'elliptic_txs_edgelist.csv'))
    ids = pd.Index(f[0].values)
    step = f[1].values.astype(np.int64)
    X = f.iloc[:, 2:].values.astype(np.float32)  # 93 local columns (time step excluded), then 72 one-hop aggregates
    local, agg = X[:, :93], X[:, 93:]
    lab = cl.reindex(ids).map({'1': 1, '2': 0}).fillna(-1).values.astype(np.int8)
    s, t = ids.get_indexer(e['txId1']), ids.get_indexer(e['txId2'])
    assert (step[s] == step[t]).all()
    n = len(ids)
    out = bdir(name)
    G = write_graph(os.path.join(out, 'graph_train.npz'), s, t, n)
    parts = {'train': (1, 28), 'val': (29, 34), 'test': (35, 49)}
    info = {'n': n, 'splits': {}, 'edges_by_split': {}}
    os.makedirs(os.path.join(out, 'tx'), exist_ok=True)
    tr = step <= 28
    ef = scale(local, tr)
    for k, (lo, hi) in parts.items():
        ix = np.nonzero((lab >= 0) & (step >= lo) & (step <= hi))[0]
        for nm, v in (('src', ix), ('dst', ix), ('y', lab[ix]), ('ef', ef[ix]), ('cluster', step[ix])):
            np.save(os.path.join(out, 'tx', f'{k}_{nm}.npy'), v)
        info['splits'][k] = {'rows': len(ix), 'positives': int(lab[ix].sum()), 'prevalence': float(lab[ix].mean()),
                             'clusters': int(len(np.unique(step[ix])))}
        info['edges_by_split'][k] = int(((step[s] >= lo) & (step[s] <= hi)).sum())
    st = np.zeros((n, len(AF.NODE_FEATS)), np.float32)
    for k in np.unique(step):  # every time step is a separate component
        ix, es = np.nonzero(step == k)[0], step[s] == k
        cg = SN.CumulativeGraph(len(ix))
        cg.add(np.searchsorted(ix, s[es]), np.searchsorted(ix, t[es]))
        st[ix] = AF.node_features(cg.graph())[0]
    keep = [j for j in range(st.shape[1]) if st[:, j].std() > 0]
    names = [AF.NODE_FEATS[j] for j in keep]
    sc = scale(np.log1p(np.maximum(st[:, keep], 0)), tr)
    np.savez(os.path.join(out, 'profiles_train.npz'), names=np.array(names), beh=ef, struct=sc,
             reach=sc[:, [names.index(c) for c in REACH]], agg=scale(agg, tr))
    np.save(os.path.join(out, 'step.npy'), step)
    info['graph_train'] = {'active_nodes': int((np.diff(G['gptr']) > 0).sum()), 'directed_pairs': int(len(G['oidx'])),
                           'undirected_edges': int(len(G['gidx']) // 2), 'structure': names}
    return info


# rolling origins on TabFormer: training up to the origin, then two windows of 10% of the transactions
ROLL = {f'roll{i}': (o, o + 0.1, o + 0.2) for i, o in enumerate((0.4, 0.5, 0.6, 0.7, 0.8))}


def main(name):
    t0 = time.time()
    os.makedirs(bdir(name), exist_ok=True)
    if name in ('HI-Small', 'LI-Small'):
        info = build_aml(name)
    elif name == 'TabFormer':
        info = build_tabformer(name)
    elif name in ROLL:
        info = build_tabformer(name, ROLL[name], windows=('train',))
    else:
        info = {'Control': build_control, 'Elliptic': build_elliptic}[name]()
    info['seconds'] = round(time.time() - t0, 1)
    json.dump(info, open(os.path.join(bdir(name), 'info.json'), 'w'), indent=1)
    print(name, json.dumps(info), flush=True)


if __name__ == '__main__':
    for v in sys.argv[1:]:
        main(v)
