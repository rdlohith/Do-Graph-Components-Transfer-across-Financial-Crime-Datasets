"""
Gradient-boosting references: default and tuned XGBoost on the inputs given to the neural models, and on streaming
subgraph-pattern features (AML only). Tuned settings come from 30 trials of a tree-structured Parzen estimator on
validation PR-AUC; the tuned model is refitted with ten seeds.

usage: python boost.py DATASET INPUTS [--default] [--exp boost] [--profiles train|all] [--part sender|receiver|content|timing] [--least 1000]
INPUTS: attr, both (node profiles), patterns, full (profiles and patterns), recent (summary of the latest transactions of
both endpoints), all (everything), agg (Elliptic only)
"""
import argparse
import gc
import json
import os
import pickle
import time

import numpy as np
import optuna
import torch
import xgboost as xgb

import bundles as B
import train as T

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = os.path.join(os.path.dirname(HERE), 'results', 'xgb_params.json')
LEGIT_CAP = 3_000_000
THREADS = int(os.environ.get('XGB_THREADS', 14))
PROFILES, PATTERNS, RECENT = ('both', 'full', 'all'), ('patterns', 'full', 'all'), ('recent', 'all')


class Features:
    def __init__(self, name, inputs, profiles='train', drop=(), part=None):
        self.drop, self.part = list(drop), part
        self.d, self.inputs = B.bdir(name), inputs
        p = np.load(os.path.join(self.d, f'profiles_{profiles}.npz'))
        self.node = np.concatenate([p['beh'], p['struct']], 1) if inputs in PROFILES else p['agg'] if inputs == 'agg' else None
        self.graph_nodes = name == 'Elliptic'
        self.pat, self.start = None, {}
        if inputs in PATTERNS:
            self.pat = np.load(os.path.join(self.d, 'gfp_out.npy'), mmap_mode='r')
            n = 0
            for k in ('train', 'val', 'test', 'tail'):
                self.start[k] = n
                n += len(self.col(k, 'y'))
        self.name, self.recent = name, None
        self.load()

    def load(self):
        if self.inputs in RECENT and self.recent is None:
            import recent
            self.recent = recent.Recent(self.name, 'cuda', self.drop, self.part)

    def release(self):
        """The transaction histories take 3 GB of the card and are not needed while trees are fitted."""
        if self.recent is not None:
            self.recent = None
            gc.collect()
            torch.cuda.empty_cache()

    def col(self, split, c):
        return np.load(os.path.join(self.d, 'tx', f'{split}_{c}.npy'), mmap_mode='r')

    def __call__(self, split, ix):
        parts = [np.asarray(self.col(split, 'ef')[ix])]
        if self.drop:
            parts[0] = np.delete(parts[0], self.drop, 1)
        if self.node is not None:
            s = np.asarray(self.col(split, 'src')[ix])
            if self.graph_nodes:  # a transaction is one node
                return np.concatenate([parts[0], self.node[s][:, parts[0].shape[1]:] if self.inputs == 'both' else self.node[s]], 1)
            parts += [self.node[s], self.node[np.asarray(self.col(split, 'dst')[ix])]]
        if self.pat is not None:
            lo = self.start[split]
            parts.append(np.asarray(self.pat[lo + ix.start:lo + ix.stop] if isinstance(ix, slice) else self.pat[lo + ix]))
        if self.recent is not None:
            parts.append(self.recent(split, ix))
        return np.concatenate(parts, 1)


class Parts(xgb.DataIter):
    """Feeds the rows of a split to XGBoost in pieces, so that wide inputs never exist as one array."""
    STEP = 250_000

    def __init__(self, f, split, ix, y):
        super().__init__()
        self.f, self.split, self.ix, self.y, self.at = f, split, ix, y, 0

    def reset(self):
        self.at = 0

    def next(self, put):
        if self.at >= len(self.ix):
            return False
        ix = self.ix[self.at:self.at + self.STEP]
        put(data=self.f(self.split, ix), label=self.y[ix])
        self.at += self.STEP
        return True


class Stop(xgb.callback.TrainingCallback):
    """Early stopping that never ends a fit before a given number of trees. The best iteration is still taken from all of them."""

    def __init__(self, patience, least):
        self.patience, self.least, self.curve, self.at = patience, least, [], 0

    def after_iteration(self, model, epoch, evals_log):
        self.curve = evals_log['v']['aucpr']
        if self.curve[-1] > self.curve[self.at]:
            self.at = epoch
        return epoch + 1 >= self.least and epoch - self.at >= self.patience

    def after_training(self, model):
        model.set_attr(best_iteration=str(self.at), best_score=str(self.curve[self.at]))
        return model


class Booster:
    def __init__(self, name, inputs, device='cpu', profiles='train', drop=(), part=None, least=0):
        self.f, self.device, self.least = Features(name, inputs, profiles, drop, part), device, least
        self.trials, self.curves = os.path.join(B.CACHE, 'trials', f'{name}_{inputs}.pkl'), {}
        y = np.asarray(self.f.col('train', 'y'))
        neg = np.nonzero(y == 0)[0]
        if len(neg) > LEGIT_CAP:
            neg = np.random.default_rng(7).choice(neg, LEGIT_CAP, replace=False)
        ix = np.sort(np.r_[np.nonzero(y == 1)[0], neg])
        self.spw = len(neg) / (len(ix) - len(neg))
        self.yva = np.asarray(self.f.col('val', 'y'))
        if inputs in ('full', 'recent', 'all'):
            self.dtr = xgb.QuantileDMatrix(Parts(self.f, 'train', ix, y))
            self.dva = self.quantised('val')
            self.f.release()
        else:
            self.dtr = xgb.QuantileDMatrix(self.f('train', ix), label=y[ix])
            self.dva = xgb.QuantileDMatrix(self.f('val', slice(0, len(self.yva))), label=self.yva, ref=self.dtr)

    def quantised(self, split):
        y = np.asarray(self.f.col(split, 'y'))
        return xgb.QuantileDMatrix(Parts(self.f, split, np.arange(len(y)), y), ref=self.dtr)

    def fit(self, params, seed):
        p = {'objective': 'binary:logistic', 'eval_metric': 'aucpr', 'tree_method': 'hist', 'nthread': THREADS,
             'device': self.device, 'seed': seed, 'scale_pos_weight': self.spw, **params}
        if not self.least:
            return xgb.train(p, self.dtr, 3000, evals=[(self.dva, 'v')], early_stopping_rounds=100, verbose_eval=False)
        stop = Stop(100, self.least)
        bst = xgb.train(p, self.dtr, 3000, evals=[(self.dva, 'v')], callbacks=[stop], verbose_eval=False)
        self.curves[seed] = [round(float(v), 5) for v in stop.curve[9::10]]  # validation PR-AUC after every tenth tree
        return bst

    def predict(self, models, split, step=1_000_000):
        """Margins of several models; the rows of a split are computed once, in pieces, because the summary of recent transactions is slow."""
        self.f.load()
        n, step, out = len(self.f.col(split, 'y')), step if self.f.recent is None else Parts.STEP, [[] for _ in models]
        for a in range(0, n, step):
            x = self.f(split, slice(a, min(n, a + step)))
            d = None if self.f.recent is None else xgb.DMatrix(x)
            for o, m in zip(out, models):
                r = (0, m.best_iteration + 1)
                o.append(m.inplace_predict(x, predict_type='margin', iteration_range=r) if d is None else m.predict(d, output_margin=True, iteration_range=r))
        return [np.concatenate(o).astype(np.float32) for o in out]

    def val_ap(self, bst):
        s = bst.predict(self.dva, output_margin=True, iteration_range=(0, bst.best_iteration + 1))
        return T.N.average_precision(torch.from_numpy(s), torch.from_numpy(self.yva))

    def search(self, trials):
        def objective(t):
            return self.val_ap(self.fit({
                'max_depth': t.suggest_int('max_depth', 3, 10), 'eta': t.suggest_float('eta', 0.01, 0.3, log=True),
                'min_child_weight': t.suggest_float('min_child_weight', 1, 100, log=True),
                'subsample': t.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': t.suggest_float('colsample_bytree', 0.5, 1.0),
                'lambda': t.suggest_float('lambda', 1e-3, 10, log=True), 'gamma': t.suggest_float('gamma', 0, 5)}, 7))
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=7))
        os.makedirs(os.path.dirname(self.trials), exist_ok=True)
        if os.path.exists(self.trials):  # an interrupted search goes on where it stopped
            st = pickle.load(open(self.trials, 'rb'))
            print(f'{len(st.trials)} trials taken over', flush=True)

        def keep(s, t):
            print(f'trial {t.number} {t.value:.4f} {t.duration.total_seconds():.0f}s', flush=True)
            with open(self.trials + '.part', 'wb') as f:
                pickle.dump(s, f)
            os.replace(self.trials + '.part', self.trials)
        st.optimize(objective, n_trials=max(0, trials - len(st.trials)), callbacks=[keep])
        return {'params': st.best_params, 'val': st.best_value, 'trials': [[t.value, t.params] for t in st.trials]}


def tensors(*arrays):
    return [torch.from_numpy(np.asarray(a)) for a in arrays]


def main(name, inputs, default, exp, trials, device, profiles, seeds, drop, tag, part, least):
    b = Booster(name, inputs, device, profiles, drop, part, least)
    key = f'{"TabFormer" if name.startswith("roll") else name}/{inputs}'
    if default:
        jobs, params = [(f'xgb_{inputs}', 7)], {'eta': 0.05, 'max_depth': 6}
    else:
        jobs = [(f'xgb_tuned_{inputs}{tag}', s) for s in seeds]
        store = json.load(open(PARAMS)) if os.path.exists(PARAMS) else {}
        if key not in store:
            found = b.search(trials)
            store = json.load(open(PARAMS)) if os.path.exists(PARAMS) else {}
            store[key] = found
            json.dump(store, open(PARAMS, 'w'), indent=1)
            print(key, 'search', found['val'], found['params'], flush=True)
        params = store[key]['params']
    log = T.Log(exp, name)
    splits = ['val', 'test'] + (['tail'] if os.path.exists(os.path.join(b.f.d, 'tx', 'tail_y.npy')) else [])
    fitted = []
    for model, seed in jobs:
        if (model, seed) not in log.done:
            t0 = time.time()
            fitted.append((model, seed, b.fit(params, seed), round(time.time() - t0, 1)))
            print(f'{name} {model} {seed}: {fitted[-1][3]:.0f}s', flush=True)
    b.dtr = None
    scores = {k: b.predict([f[2] for f in fitted], k) for k in splits} if fitted else {}
    for i, (model, seed, bst, seconds) in enumerate(fitted):
        out = {k: scores[k][i] for k in splits}
        rec = {'model': model, 'seed': seed, 'trees': bst.best_iteration + 1, 'seconds': seconds, 'device': device, 'val_pr_auc': b.val_ap(bst)}
        rec.update(T.measures(*tensors(out['val'], b.yva, out['test'], b.f.col('test', 'y'))))
        if seed in b.curves:
            rec.update(least=least, curve=b.curves[seed])
        log.save(rec, **out)
        print(f'{name} {model} {seed}: val {rec["val_pr_auc"]:.4f} test {rec["test_pr_auc"]:.4f} trees {rec["trees"]}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('inputs')
    ap.add_argument('--default', action='store_true')
    ap.add_argument('--exp', default='boost')
    ap.add_argument('--trials', type=int, default=30)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--profiles', default='train')
    ap.add_argument('--seeds', nargs='*', type=int, default=T.SEEDS)
    ap.add_argument('--drop', nargs='*', type=int, default=[], help='columns of the transaction attributes to leave out')
    ap.add_argument('--tag', default='', help='appended to the model name')
    ap.add_argument('--part', help='part of the summary of recent transactions, see recent.py')
    ap.add_argument('--least', type=int, default=0, help='number of trees before early stopping may end a fit')
    a = ap.parse_args()
    main(a.dataset, a.inputs, a.default, a.exp, a.trials, a.device, a.profiles, a.seeds, a.drop, a.tag, a.part, a.least)
