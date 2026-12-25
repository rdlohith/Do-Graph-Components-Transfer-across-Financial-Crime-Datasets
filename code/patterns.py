"""
Streaming subgraph-pattern features (Graph Feature Preprocessor, snapml) for every AMLworld transaction.

Transactions are pushed through the extractor in time order in small batches, so the features of a transaction depend
on earlier transactions and on those of its own batch (256 transactions, below one minute of traffic).
snapml has no build for native Windows with this module: run with a Linux Python.
usage: patterns.py CACHE_DIR VARIANT   (reads VARIANT/gfp_in.npy, writes VARIANT/gfp_out.npy)
"""
import os
import sys
import time

import numpy as np
from snapml import GraphFeaturePreprocessor

DAY = 86400
PARAMS = {'num_threads': 12, 'time_window': DAY, 'vertex_stats': True, 'vertex_stats_tw': DAY, 'vertex_stats_cols': [3, 4],
          'fan': True, 'fan_tw': DAY, 'degree': True, 'degree_tw': DAY, 'scatter-gather': True, 'scatter-gather_tw': DAY // 4,
          'temp-cycle': True, 'temp-cycle_tw': DAY, 'lc-cycle': True, 'lc-cycle_tw': DAY, 'lc-cycle_len': 10}
BINS = [2, 3, 4, 5, 6, 8, 11, 16, 26]
for k in ('fan', 'degree', 'scatter-gather', 'temp-cycle', 'lc-cycle'):
    PARAMS[k + '_bins'] = BINS if k != 'lc-cycle' else [2, 3, 4, 5, 6, 8]


def main(cache, variant, limit=None, batch=256):
    X = np.load(os.path.join(cache, variant, 'gfp_in.npy'))[:limit]
    g = GraphFeaturePreprocessor()
    p = g.get_params()
    p.update(PARAMS)
    g.set_params(p)
    out, t0 = None, time.time()
    for a in range(0, len(X), batch):
        F = g.transform(np.ascontiguousarray(X[a:a + batch]))[:, X.shape[1]:]
        if out is None:
            out = np.lib.format.open_memmap(os.path.join(cache, variant, 'gfp_out.npy'), 'w+', np.float32, (len(X), F.shape[1]))
        out[a:a + batch] = F
        if (a // batch) % 1000 == 0:
            print(f'{variant} {a:,} of {len(X):,} rows, {F.shape[1]} features, {time.time() - t0:.0f}s', flush=True)
    out.flush()
    print(variant, 'finished', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
