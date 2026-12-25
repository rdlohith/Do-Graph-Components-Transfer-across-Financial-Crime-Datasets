"""
Writes the input of patterns.py: row number, sender, receiver, time in seconds and log amount of every transaction.
usage: python patterns_input.py HI-Small LI-Small
"""
import os
import sys

import numpy as np

import aml_data as A
import bundles as B


def table(name):
    d = A.load(name)
    n = len(d['ts'])
    return np.column_stack([np.arange(n), d['src_acct'], d['dst_acct'], np.asarray(d['ts'], np.float64) * 60,
                            np.log1p(np.asarray(d['amt_paid'], np.float64))])


if __name__ == '__main__':
    for v in sys.argv[1:]:
        np.save(os.path.join(B.bdir(v), 'gfp_in.npy'), table(v))
