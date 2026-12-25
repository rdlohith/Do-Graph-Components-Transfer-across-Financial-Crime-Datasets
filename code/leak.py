"""
Positive control: the account's fraud history is computed over all windows, test labels included, and added to the
negative-control dataset, on which no model can gain otherwise.

profile  the flag sits on the account itself, so every model with node inputs can read it
graph    the flag is replaced by its mean over the account's training neighbours, so only a model that passes messages
         can recover the account's own flag
A share of the accounts has its flag kept; the others are set to zero.
usage: python leak.py [--seeds ...]
"""
import argparse

import torch

import train as T

CASES = [('graph', 1.0), ('profile', 0.01), ('profile', 0.1), ('profile', 1.0), ('graph', 0.1)]
MODELS = ['mlp', 'sage', 'gat', 'vgat']


def flag(data, share):
    f = torch.zeros(data.g.n, device=data.dev)
    for t in data.tx.values():
        bad = t['y'] == 1
        f[t['src'][bad]] = 1
        f[t['dst'][bad]] = 1
    g = torch.Generator(device=data.dev).manual_seed(0)
    return f * (torch.rand(data.g.n, device=data.dev, generator=g) < share)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='*', type=int, default=T.SEEDS[:3])
    a = ap.parse_args()
    data, log = T.Data('Control'), T.Log('leak', 'Control')
    clean = data.prof['beh']
    for where, share in CASES:
        f = flag(data, share).unsqueeze(1)
        if where == 'graph':
            f = data.g.op('mean')[0] @ f
        data.prof['beh'] = torch.cat([clean, (f - f.mean()) / f.std()], 1)
        data.gates.clear()
        T.run(data, log, MODELS, a.seeds, extra={'leak': where, 'share': share}, tag=f'@{where}{share:g}')
