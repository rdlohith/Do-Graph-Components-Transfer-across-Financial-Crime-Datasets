"""Figures of the paper, drawn from ../results/*.json.   usage: python make_figures.py"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from figstyle import PALETTE as C, save

HERE = os.path.dirname(os.path.abspath(__file__))
RES, OUT = os.path.join(HERE, '..', 'results'), os.path.join(HERE, '..', 'figures')
NAMES = {'mlp': 'MLP', 'mlp_struct': 'MLP+struct', 'gcn': 'GCN', 'gin': 'GIN', 'sage': 'GraphSAGE', 'sage_dir': 'SAGE-dir', 'gat': 'GAT',
         'gat_struct': 'GAT+struct', 'magat': 'MAGAT', 'magat_reach': 'MAGAT-reach', 'magat_motif4': 'MAGAT-motif4', 'magat_aux': 'MAGAT-aux', 'vgat': 'VGAT',
         'xgb_tuned_attr': 'XGB: attributes', 'xgb_tuned_both': 'XGB: + both', 'xgb_tuned_agg': 'XGB: all 165', 'xgb_tuned_patterns': 'XGB: + patterns',
         'xgb_tuned_full': 'XGB: + both + patterns', 'xgb_tuned_recent': 'XGB: + recent', 'xgb_tuned_all': 'XGB: all inputs',
         'tabm_attr': 'TabM: attributes', 'tabm_both': 'TabM: + both', 'tabm_agg': 'TabM: all 165', 'tabm_patterns': 'TabM: + patterns',
         'hist': 'History transf.', 'hist_patterns': 'History+patterns'}
HUE = lambda m: C['vermillion'] if m.startswith('xgb') else C['green'] if m.startswith(('tabm', 'hist')) else C['blue']


def load(n):
    return json.load(open(os.path.join(RES, n + '.json')))


def performance():
    M, new = load('main')['models'], load('added')
    M = {d: {**M[d], **new.get(d, {'models': {}})['models']} for d in M}
    fig, ax = plt.subplots(2, 2, figsize=(7.1, 7.9))
    for a, d in zip(ax.flat, ('HI-Small', 'LI-Small', 'TabFormer', 'Elliptic')):
        ms = [m for m in NAMES if m in M[d]]
        for i, m in enumerate(ms):
            v = M[d][m]
            a.plot(v['ci95'], [i, i], color=HUE(m), lw=1.2, alpha=0.55, zorder=2)
            a.scatter(v['per_seed'], [i] * len(v['per_seed']), s=9, color=HUE(m), alpha=0.45, lw=0, zorder=3)
            a.plot([v['mean']] * 2, [i - 0.33, i + 0.33], color='black', lw=1.5, zorder=4)
        a.set_yticks(range(len(ms)), [NAMES[m] for m in ms], fontsize=7)
        a.set_ylim(len(ms) - 0.4, -0.6)
        a.set_xlim(left=0)
        a.set_title(d, loc='left', fontweight='bold')
        a.grid(axis='y', visible=False)
        a.set_xlabel('Test PR-AUC')
    h = [plt.Line2D([], [], color=C[k], marker='o', ms=4, lw=1.2) for k in ('blue', 'vermillion', 'green')] + [plt.Line2D([], [], color='black', marker='|', ms=9, mew=1.5, lw=0)]
    fig.legend(h, ['Ablation ladder', 'Tuned XGBoost', 'Stronger deep models', 'Mean over seeds'], loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, OUT, 'fig_performance')


PAIRS = [('Message passing', [('sage', 'mlp'), ('sage_dir', 'mlp'), ('gat', 'mlp')]), ('Structural inputs', [('mlp_struct', 'mlp'), ('gat_struct', 'gat')]),
         ('Gate', [('magat', 'gat_struct'), ('magat_reach', 'gat_struct'), ('vgat', 'gat_struct')]), ('Against MLP+struct', [('gat_struct', 'mlp_struct'), ('magat', 'mlp_struct'), ('vgat', 'mlp_struct')])]


def components():
    E = {(r['dataset'], r['a'], r['b']): r for r in load('main')['effects']}
    ds = [d for d in ('HI-Small', 'LI-Small', 'TabFormer', 'Elliptic') if (d, 'gat', 'mlp') in E]
    fig, ax = plt.subplots(1, len(ds), figsize=(7.1, 3.0), sharey=True)
    y, lab, cut = [], [], []
    for g, ps in PAIRS:
        for p in ps:
            y.append((len(lab), p))
            lab.append(f'{NAMES[p[0]]} \u2212 {NAMES[p[1]]}')
        cut.append(len(lab) - 0.5)
    for a, d in zip(ax, ds):
        a.axvline(0, color='black', lw=0.8)
        for i, p in y:
            r = E[(d, *p)]
            s = r['p_holm'] < 0.05
            a.plot(r['ci95'], [i, i], color=C['blue'], lw=1.4)
            a.scatter(r['diff'], i, s=26, color=C['blue'] if s else 'white', edgecolor=C['blue'], lw=1.2, zorder=3)
        for c in cut[:-1]:
            a.axhline(c, color='0.85', lw=0.8)
        a.set_title(d, loc='left', fontweight='bold')
        a.grid(axis='y', visible=False)
        a.locator_params(axis='x', nbins=4)
        a.set_xlabel('Difference in PR-AUC')
    ax[0].set_yticks(range(len(lab)), lab, fontsize=7)
    ax[0].set_ylim(len(lab) - 0.5, -0.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, OUT, 'fig_components')


def transductive():
    R = load('trans')
    ds = [d for d in ('HI-Small', 'LI-Small', 'TabFormer') if d in R]
    ms = ['mlp', 'mlp_struct', 'sage', 'sage_dir', 'gat', 'gat_struct', 'magat', 'vgat', 'xgb_tuned_both']
    look = {'train/train': ('Neither', 'o', 'white', 'black'), 'all/train': ('Graph', '^', C['blue'], C['blue']),
            'train/all': ('Profiles', 's', C['vermillion'], C['vermillion']), 'all/all': ('Graph and profiles', 'D', C['green'], C['green'])}
    fig, ax = plt.subplots(1, len(ds), figsize=(7.1, 2.75), sharey=True)
    for a, d in zip(np.atleast_1d(ax), ds):
        for i, m in enumerate(ms):
            x = {c: R[d]['cells'][c][m]['mean'] for c in look if m in R[d]['cells'].get(c, {})}
            a.plot([min(x.values()), max(x.values())], [i, i], color='0.8', lw=1.2, zorder=1)
            for c, v in x.items():
                _, mk, f, e = look[c]
                a.scatter(v, i, marker=mk, s=26, color=f, edgecolor=e, lw=1, zorder=3, alpha=0.9)
        a.set_title(d, loc='left', fontweight='bold')
        a.set_xlim(0, 1.08 * a.get_xlim()[1])
        a.grid(axis='y', visible=False)
        a.set_xlabel('Test PR-AUC')
    np.atleast_1d(ax)[0].set_yticks(range(len(ms)), [NAMES[m] for m in ms], fontsize=7.5)
    np.atleast_1d(ax)[0].set_ylim(len(ms) - 0.5, -0.5)
    h = [plt.Line2D([], [], marker=v[1], color='w', markerfacecolor=v[2], markeredgecolor=v[3], ms=6) for v in look.values()]
    fig.legend(h, [v[0] for v in look.values()], title='Built from all windows:', loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.03), title_fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, OUT, 'fig_transductive')


def windows():
    F = load('nochip')['folds']
    fs = [f'roll{i}' for i in range(5)]
    lines = [('hist', C['green'], 'o'), ('xgb_tuned_recent', C['orange'], 'v'), ('xgb_tuned_attr', C['vermillion'], 's'), ('mlp_struct', C['blue'], '^'), ('vgat', 'black', 'D')]
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.3), sharey=True)
    for a, tag, t in zip(ax, ('', '@nochip'), ('With the channel indicators', 'Without the chip and swipe indicators')):
        a.axvspan(2.5, 4.5, color='0.94', zorder=0)
        for k, (m, c, mk) in enumerate(lines):
            v = [F[f]['models'][m + tag] for f in fs]
            x = np.arange(5) + (k - 2) * 0.06
            a.vlines(x, [q['min'] for q in v], [q['max'] for q in v], color=c, lw=1, alpha=0.6)
            a.plot(x, [q['mean'] for q in v], color=c, marker=mk, ms=5, lw=1.6, label=NAMES[m])
        a.set_title(t, loc='left', fontweight='bold')
        a.set_xticks(range(5), [f'Window {i + 1}\n{s}' for i, s in enumerate(('2013\u201314', '2014\u201315', '2015\u201317', '2017\u201318', '2018\u201320'))], fontsize=7.5)
        a.set_ylim(0, 1)
        a.grid(axis='x', visible=False)
    ax[0].set_ylabel('Test PR-AUC')
    ax[1].text(3.5, 0.95, 'test frauds mostly chip', ha='center', fontsize=7.5, color='0.35')
    ax[0].text(3.5, 0.95, 'test frauds mostly chip', ha='center', fontsize=7.5, color='0.35')
    fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, OUT, 'fig_windows')


if __name__ == '__main__':
    for f in (performance, components, transductive, windows):
        f()
