"""
Tunes a neural model with the search XGBoost received: 30 trials of a tree-structured Parzen estimator on validation
PR-AUC (seed 7), then refits the selected configuration with ten seeds. Trials below the median of the earlier ones at
the same step are stopped.
usage: python tune.py DATASET [--models ...] [--trials 30]
"""
import argparse
import json
import os

import optuna
import torch

import train as T

STORE = os.path.join(os.path.dirname(T.RUNS), 'neural_params.json')
MODELS = ['mlp_struct', 'sage_dir', 'gat_struct', 'magat', 'vgat']


def read():
    return json.load(open(STORE)) if os.path.exists(STORE) else {}


def search(data, kind, trials):
    def objective(t):
        cfg = {'hid': t.suggest_categorical('hid', [32, 64, 128]), 'depth': t.suggest_int('depth', 1, 3),
               'lr': t.suggest_float('lr', 5e-4, 1e-2, log=True), 'wd': t.suggest_float('wd', 1e-6, 1e-3, log=True),
               'drop': t.suggest_float('drop', 0.0, 0.5), 'neg': t.suggest_categorical('neg', [10, 30, 100])}

        def report(step, best):
            t.report(best, step)
            if t.should_prune():
                raise optuna.TrialPruned
        try:
            return T.fit(data, kind, 7, cfg, report=report)[3]['val_pr_auc']
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            return 0.0

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=7),
                             pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=200))
    st.optimize(objective, n_trials=trials)
    return {'params': st.best_params, 'val': st.best_value, 'trials': [[t.value, t.params, t.state.name] for t in st.trials]}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--models', nargs='*', default=MODELS)
    ap.add_argument('--trials', type=int, default=30)
    a = ap.parse_args()
    data, log = T.Data(a.dataset), T.Log('tuned', a.dataset)
    for m in a.models:
        key = f'{a.dataset}/{m}'
        if key not in read():
            found = search(data, m, a.trials)
            json.dump({**read(), key: found}, open(STORE, 'w'), indent=1)
            print(key, round(found['val'], 4), found['params'], flush=True)
        T.run(data, log, [m], T.SEEDS, read()[key]['params'])
