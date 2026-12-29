"""Writes ../RESULTS.md from the result files.   usage: python make_results.py"""
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
NAMES = {'mlp': 'MLP', 'mlp_struct': 'MLP+struct', 'gcn': 'GCN', 'gin': 'GIN', 'sage': 'GraphSAGE', 'sage_dir': 'SAGE-dir', 'gat': 'GAT',
         'gat_struct': 'GAT+struct', 'magat': 'MAGAT', 'magat_reach': 'MAGAT-reach', 'magat_motif4': 'MAGAT-motif4', 'magat_aux': 'MAGAT-aux', 'vgat': 'VGAT',
         'xgb_attr': 'XGBoost: attributes', 'xgb_both': 'XGBoost: + both', 'xgb_tuned_attr': 'XGBoost: attributes, tuned', 'xgb_tuned_both': 'XGBoost: + both, tuned',
         'xgb_tuned_agg': 'XGBoost: all 165 features, tuned', 'xgb_tuned_patterns': 'XGBoost: + patterns, tuned',
         'xgb_tuned_full': 'XGBoost: + both + patterns, tuned', 'xgb_tuned_recent': 'XGBoost: + recent transactions, tuned', 'xgb_tuned_all': 'XGBoost: all inputs, tuned',
         'tabm_attr': 'TabM: attributes', 'tabm_both': 'TabM: + both',
         'tabm_agg': 'TabM: all 165 features', 'tabm_patterns': 'TabM: + patterns', 'hist': 'History transformer', 'hist_patterns': 'History+patterns',
         'txgnn_frozen': 'Transaction GNN, frozen graph', 'txgnn_daily': 'Transaction GNN, daily updates', 'txgnn_published': 'Transaction GNN, benchmark protocol'}
DATA = ('HI-Small', 'LI-Small', 'TabFormer', 'Elliptic', 'Control')


def load(n):
    p = os.path.join(ROOT, 'results', n + '.json')
    return json.load(open(p)) if os.path.exists(p) else None


def table(head, rows):
    return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(r) + ' |' for r in rows] + ['']


def cell(v, k=3):
    return f'{v["mean"]:.{k}f} [{v["ci95"][0]:.{k}f}, {v["ci95"][1]:.{k}f}]' if v else '–'


def diff(e, k=3):
    return f'{e["diff"]:+.{k}f} [{e["ci95"][0]:+.{k}f}, {e["ci95"][1]:+.{k}f}]' if e else '–'


def main():
    M = load('main')
    ds = [d for d in DATA if d in M['models']]
    digits = {'LI-Small': 4, 'Control': 4}
    out = ['# Results', '', 'Written by `code/make_results.py` from the files in `results/`.', '',
           '## Test PR-AUC', '', 'Mean over seeds with a 95% interval over clusters (sending entities, cards or time steps) and seeds.', '']
    out += table(['Model', *ds], [[n, *(cell(M['models'][d].get(m), digits.get(d, 3)) for d in ds)] for m, n in NAMES.items() if any(m in M['models'][d] for d in ds)])
    out += ['## Paired comparisons', '', 'Difference in test PR-AUC (first model minus second) with its 95% interval and the *p*-value after Holm\'s adjustment over all comparisons.', '']
    out += table(['Dataset', 'Comparison', 'Difference', 'Seeds in favour', 'Adjusted p'],
                 [[e['dataset'], f'{NAMES[e["a"]]} − {NAMES[e["b"]]}', diff(e, digits.get(e['dataset'], 3)), f'{e["seeds_favouring"]}/{e["seeds"]}', f'{e["p_holm"]:.3f}'] for e in M['effects']])
    A = load('added')
    if A:
        out += ['## References added after the main experiment', '', '`recent`: summary of the latest 64 transactions of both endpoints, the ones that the history transformer reads.', '']
        rows = [(d, r) for d in DATA if d in A for r in A[d]['effects']]
        new = {m for d in DATA if d in A for m in A[d]['models'] if m not in M['models'][d]}
        out += table(['Model', *DATA[:4]], [[NAMES[m], *(cell(A[d]['models'].get(m), digits.get(d, 3)) for d in DATA[:4])] for m in NAMES if m in new])
        out += [f'Holm\'s adjustment within these comparisons and the direct tests below ({A["family"]} in all), and jointly with the main family:', '']
        out += table(['Dataset', 'Comparison', 'Difference', 'Seeds in favour', 'Adjusted p', 'Jointly adjusted p'],
                     [[d, f'{NAMES[r["a"]]} − {NAMES[r["b"]]}', diff(r, digits.get(d, 3)), f'{r["seeds_favouring"]}/{r["seeds"]}', f'{r["p_holm"]:.4f}', f'{r["p_holm_joint"]:.4f}'] for d, r in rows])
    D = load('transfer')
    if D:
        out += ['## Direct tests of transfer', '', 'Effect on HI-Small minus the same effect on another dataset, in PR-AUC and as a log ratio of PR-AUC.', '']
        out += table(['Effect', 'Other dataset', 'Difference', 'p', 'Log ratio', 'p'], [[' − '.join(NAMES[m] for m in k.split('|')[0].split('-')), k.split('|')[1], diff(v['absolute']), f'{v["absolute"]["p"]:.4f}',
                                                                                diff(v['log_ratio'], 2), f'{v["log_ratio"]["p"]:.4f}'] for k, v in D.items()])
    T = load('trans')
    if T:
        cs = ('train/train', 'all/train', 'train/all', 'all/all')
        out += ['## Inductive and transductive evaluation', '', 'Windows used for the graph / for the node profiles; mean over five seeds.', '']
        out += table(['Dataset', 'Model', *cs], [[d, NAMES[m], *(f'{T[d]["cells"][c][m]["mean"]:.3f}' if m in T[d]['cells'][c] else '–' for c in cs)] for d in T for m in T[d]['cells']['train/train']])
    TG = load('trans_gates')
    if TG:
        out += ['Difference between models under the same four settings:', '']
        out += table(['Dataset', 'Comparison', *cs], [[d, ' − '.join(NAMES[m] for m in k.split('-')), *(diff(TG[d][c][k]) for c in cs)] for d in TG for k in TG[d][cs[0]]])
    N = load('nochip')
    if N:
        f = [k for k in N['folds'] if k.startswith('roll')]
        out += ['## Rolling windows on TabFormer', '', '`@nochip`: without the chip and swipe indicators.', '']
        out += table(['Model', *(f'Window {i + 1}' for i in range(len(f)))],
                     [[NAMES[m.split('@')[0]] + (' @nochip' if '@' in m else ''), *(f'{N["folds"][k]["models"][m]["mean"]:.3f}' if m in N['folds'][k]['models'] else '–' for k in f)] for m in N['folds'][f[0]]['models']])
    U = load('tuned')
    if U:
        out += ['## Equal tuning', '', 'Shared configuration → after 30 trials per model.', '']
        out += table(['Dataset', 'Model', 'Test PR-AUC'], [[d, NAMES[m], f'{v["mean"]:.{4 if d == "LI-Small" else 3}f} → {U[d]["models"][m]["mean"]:.{4 if d == "LI-Small" else 3}f}'] for d in U for m, v in U[d]['default'].items() if m in U[d]['models']])
        out += ['Differences between the tuned models, unadjusted intervals:', '']
        out += table(['Dataset', 'Comparison', 'Difference'], [[d, ' − '.join(NAMES[k] for k in key.split('-')), diff(e, 4 if d == 'LI-Small' else 3)] for d in U for key, e in U[d]['effects'].items()])
    X = load('crossed')
    if X:
        out += ['Gates on TabFormer with both models at the same tuned configuration:', '']
        out += table(['Gated model', 'Configuration selected for', 'Difference to GAT+struct'], [[*(NAMES[k] for k in key.split('|')), diff(e)] for key, e in X['effects'].items()])
    G = load('gap')
    if G:
        out += ['## Protocol on AMLworld', '', 'Minority-class F1 (%) and PR-AUC over five seeds, with the post-simulation tail removed or kept.', '']
        out += table(['Dataset', 'Graph, tail', 'Model', 'F1', 'PR-AUC'], [[d, k, NAMES[m], f'{100 * v["f1"]:.1f}', cell(v)] for d in G for k in G[d] for m, v in G[d][k]['models'].items()])
    L = load('leak')
    if L:
        out += ['## Planted leak in the control', '']
        out += table(['Model and leak', 'Test PR-AUC', 'Gain'], [[f'`{m}`', cell(v, 4), diff(L['gain'].get(m), 4)] for m, v in L['models'].items()])
    F = load('future')
    if F:
        out += ['## Planted follow-up transactions in the control', '', '`@futureX_W`: the frauds of a share X are followed by three unlabelled transfers of the sender; graph and profiles from window W.', '']
        out += table(['Model and windows', 'Test PR-AUC', 'Gain over the training window'], [[f'`{m}`', cell(v, 4), diff(F['gain'].get(m), 4)] for m, v in F['models'].items()])
    P = load('stall')
    if P:
        out += ['## Stopping rule and skip connection on TabFormer', '', '`@p40`: patience of 40 instead of 200 gradient steps. `@epoch`: batches of 32,768 with ten legitimate rows per fraud and a patience of six epochs (42 steps). `@noskip`: attention layer without its skip connection.', '']
        out += table(['Model', 'Test PR-AUC', 'Range', 'Change'], [[f'`{m}`', cell(v), f'{min(v["per_seed"]):.3f}–{max(v["per_seed"]):.3f}', diff(P['change'].get(m))] for m, v in P['models'].items()])
    Y = load('daily_cards')
    if Y:
        out += ['## Daily updates on TabFormer', '']
        out += table(['Model', 'Frozen after training', 'Updated daily', 'Change'], [[NAMES[m], cell(Y['frozen']['models'][m]), cell(Y['daily']['models'][m]), diff(e)] for m, e in Y['gain'].items()])
    with open(os.path.join(ROOT, 'RESULTS.md'), 'w', encoding='utf8', newline='\n') as f:
        f.write('\n'.join(out))


if __name__ == '__main__':
    main()
