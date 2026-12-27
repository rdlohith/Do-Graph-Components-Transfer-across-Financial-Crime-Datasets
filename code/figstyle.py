"""Figure style: Okabe-Ito colour-blind-safe palette, no titles
(captions carry the message), 300 dpi PNG + vector PDF."""
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73', 'vermillion': '#D55E00',
           'purple': '#CC79A7', 'sky': '#56B4E9', 'yellow': '#F0E442', 'grey': '#7F7F7F', 'black': '#000000'}
CYCLE = [PALETTE[k] for k in ('blue', 'orange', 'green', 'vermillion', 'purple', 'sky', 'grey', 'yellow')]

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.prop_cycle': matplotlib.cycler(color=CYCLE),
    'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.6, 'savefig.bbox': 'tight', 'savefig.dpi': 300,
    'figure.dpi': 110})


def save(fig, folder, name):
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, name + '.png'))
    fig.savefig(os.path.join(folder, name + '.pdf'))
    plt.close(fig)
