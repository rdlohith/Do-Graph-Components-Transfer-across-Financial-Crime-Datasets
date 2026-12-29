"""
Training time and model size, written to ../results/cost.json.

Neural models: parameters and median seconds and gradient steps over the seeds, from the run records. XGBoost: one timed fit
of every tuned model on the GPU, with its trees and leaves.   usage: python cost.py
"""
import gc
import glob
import json
import os
import time
from collections import defaultdict

import numpy as np

import boost
import train as T

OUT = os.path.join(T.RUNS, '..', 'cost.json')


def neural():
    out = defaultdict(dict)
    for e in ('main', 'deep'):
        for f in glob.glob(os.path.join(T.RUNS, e, '*.jsonl')):
            g = defaultdict(list)
            for r in map(json.loads, open(f)):
                g[r['model']].append(r)
            for m, rs in g.items():
                med = {k: float(np.median([r[k] for r in rs])) for k in ('seconds', 'steps')}
                out[os.path.basename(f)[:-6]][m] = {'params': rs[0]['params'], **med, 'runs': len(rs)}
    return dict(out)


def trees(done):
    for key, v in json.load(open(boost.PARAMS)).items():
        name, inputs = key.split('/')
        if key in done:
            continue
        b = boost.Booster(name, inputs, 'cuda')
        t0 = time.time()
        m = b.fit(v['params'], 7)
        s = time.time() - t0
        done[key] = {'seconds': round(s, 1), 'trees': m.best_iteration + 1, 'inputs': b.dtr.num_col(),
                     'leaves': sum(t.count('leaf=') for t in m[:m.best_iteration + 1].get_dump())}
        print(key, done[key], flush=True)
        del b, m
        gc.collect()
    return done


if __name__ == '__main__':
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res = {'neural': neural(), 'xgboost': trees(old.get('xgboost', {}))}
    json.dump(res, open(OUT, 'w'), indent=1)
    print('cost written')
