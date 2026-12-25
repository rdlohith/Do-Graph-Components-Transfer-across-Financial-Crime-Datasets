"""
IBM AMLworld (HI/LI x Small/Medium/Large) parser and columnar cache.

Each transaction CSV is streamed once with pyarrow and converted to compact,
time-sorted NumPy columns cached under CACHE_DIR/<variant>/. All downstream
experiments read these columns via memory maps, so the full 17 GB Large files are
never materialised as pandas frames.

Entity mapping uses (Bank ID, Account Number) -> Entity ID from the accounts file;
account numbers are not unique across banks (8 duplicates in HI-Small), so a plain
account-number merge is not used.
"""
import json
import os

import paths
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

DATA_DIR = os.path.join(paths.DATA, 'IBM_Transactions_AML')
CACHE_DIR = os.path.join(paths.CACHE, 'aml')
VARIANTS = ['HI-Small', 'LI-Small', 'HI-Medium', 'LI-Medium', 'HI-Large', 'LI-Large']
FORMATS = ['ACH', 'Bitcoin', 'Cash', 'Cheque', 'Credit Card', 'Reinvestment', 'Wire']
T0 = pd.Timestamp('2022-01-01')  # minutes are counted from this instant (a Saturday)
COLS = ['ts', 'src_ent', 'dst_ent', 'src_acct', 'dst_acct', 'from_bank', 'to_bank',
        'amt_recv', 'amt_paid', 'cur_recv', 'cur_paid', 'fmt', 'label']
DTYPES = {'ts': np.int32, 'src_ent': np.int32, 'dst_ent': np.int32, 'src_acct': np.int32,
          'dst_acct': np.int32, 'from_bank': np.int32, 'to_bank': np.int32,
          'amt_recv': np.float32, 'amt_paid': np.float32, 'cur_recv': np.int8,
          'cur_paid': np.int8, 'fmt': np.int8, 'label': np.int8}


def vdir(variant):
    return os.path.join(CACHE_DIR, variant)


def _account_maps(variant):
    acc = pd.read_csv(os.path.join(DATA_DIR, f'{variant}_accounts.csv'),
                      usecols=['Bank ID', 'Account Number', 'Entity ID'],
                      dtype={'Bank ID': np.int64, 'Account Number': str, 'Entity ID': str})
    ent_code, ent_uniques = pd.factorize(acc['Entity ID'])
    acct_code = np.arange(len(acc), dtype=np.int64)
    acct_numbers = acc['Account Number'].values
    dup = acc['Account Number'].duplicated(keep=False).values
    # unique account numbers -> row index; duplicated ones resolved through (bank, account)
    first = ~acc['Account Number'].duplicated(keep='first').values
    index = pd.Index(acct_numbers[first])
    first_rows = acct_code[first]
    pair_map = {(int(b), a): int(i) for b, a, i in
                zip(acc['Bank ID'].values[dup], acct_numbers[dup], acct_code[dup])}
    dup_numbers = set(acct_numbers[dup])
    return {'index': index, 'first_rows': first_rows, 'pair_map': pair_map,
            'dup_numbers': dup_numbers, 'ent_of_acct': ent_code.astype(np.int32),
            'n_entities': len(ent_uniques), 'n_accounts': len(acc)}


def _map_accounts(numbers, banks, maps):
    pos = maps['index'].get_indexer(numbers)
    if (pos < 0).any():
        raise ValueError(f'{(pos < 0).sum()} account numbers missing from accounts file')
    rows = maps['first_rows'][pos]
    if maps['dup_numbers']:
        is_dup = pd.Series(numbers).isin(maps['dup_numbers']).values
        if is_dup.any():
            for k in np.nonzero(is_dup)[0]:
                rows[k] = maps['pair_map'][(int(banks[k]), numbers[k])]
    return rows.astype(np.int32)


def parse_variant(variant, block_size=1 << 27, verbose=True):
    out = vdir(variant)
    meta_path = os.path.join(out, 'meta.json')
    if os.path.exists(meta_path):
        return json.load(open(meta_path))
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    maps = _account_maps(variant)
    names = ['ts', 'from_bank', 'from_acct', 'to_bank', 'to_acct', 'amt_recv', 'cur_recv',
             'amt_paid', 'cur_paid', 'fmt', 'label']
    ropt = pacsv.ReadOptions(block_size=block_size, column_names=names, skip_rows=1)
    copt = pacsv.ConvertOptions(column_types={
        'ts': pa.string(), 'from_bank': pa.int64(), 'from_acct': pa.string(), 'to_bank': pa.int64(),
        'to_acct': pa.string(), 'amt_recv': pa.float64(), 'cur_recv': pa.string(),
        'amt_paid': pa.float64(), 'cur_paid': pa.string(), 'fmt': pa.string(), 'label': pa.int8()})
    raw = {c: open(os.path.join(out, c + '.raw'), 'wb') for c in COLS}
    currencies = []
    n = 0
    reader = pacsv.open_csv(os.path.join(DATA_DIR, f'{variant}_Trans.csv'), read_options=ropt, convert_options=copt)
    base = int(T0.value // 60_000_000_000)
    for batch in reader:
        tsec = pc.cast(pc.strptime(batch.column('ts'), format='%Y/%m/%d %H:%M', unit='s'), pa.int64())
        ts = (tsec.to_numpy() // 60 - base).astype(np.int32)
        fb = batch.column('from_bank').to_numpy().astype(np.int64)
        tb = batch.column('to_bank').to_numpy().astype(np.int64)
        fa = batch.column('from_acct').to_numpy(zero_copy_only=False)
        ta = batch.column('to_acct').to_numpy(zero_copy_only=False)
        sa = _map_accounts(fa, fb, maps)
        da = _map_accounts(ta, tb, maps)
        for col in ('cur_recv', 'cur_paid'):
            for u in pc.unique(batch.column(col)).to_pylist():
                if u not in currencies:
                    currencies.append(u)
        cur_set = pa.array(currencies)
        arrays = {
            'ts': ts, 'src_acct': sa, 'dst_acct': da,
            'src_ent': maps['ent_of_acct'][sa], 'dst_ent': maps['ent_of_acct'][da],
            'from_bank': fb.astype(np.int32), 'to_bank': tb.astype(np.int32),
            'amt_recv': batch.column('amt_recv').to_numpy().astype(np.float32),
            'amt_paid': batch.column('amt_paid').to_numpy().astype(np.float32),
            'cur_recv': pc.index_in(batch.column('cur_recv'), value_set=cur_set).to_numpy().astype(np.int8),
            'cur_paid': pc.index_in(batch.column('cur_paid'), value_set=cur_set).to_numpy().astype(np.int8),
            'fmt': pc.fill_null(pc.index_in(batch.column('fmt'), value_set=pa.array(FORMATS)), -1).to_numpy().astype(np.int8),
            'label': batch.column('label').to_numpy().astype(np.int8),
        }
        if (arrays['fmt'] < 0).any():
            raise ValueError('unknown payment format')
        for c in COLS:
            arrays[c].astype(DTYPES[c], copy=False).tofile(raw[c])
        n += batch.num_rows
        if verbose and (n // batch.num_rows) % 10 == 0:
            print(f'  [{variant}] parsed {n/1e6:.1f}M rows ({time.time()-t0:.0f}s)', flush=True)
    for f in raw.values():
        f.close()
    if verbose:
        print(f'  [{variant}] parse done: {n:,} rows in {time.time()-t0:.0f}s; sorting by time', flush=True)

    ts = np.fromfile(os.path.join(out, 'ts.raw'), dtype=np.int32)
    is_sorted = bool(np.all(ts[1:] >= ts[:-1]))
    order = None if is_sorted else np.argsort(ts, kind='stable').astype(np.int32)
    del ts
    for c in COLS:
        a = np.fromfile(os.path.join(out, c + '.raw'), dtype=DTYPES[c])
        if order is not None:
            a = a[order]
        np.save(os.path.join(out, c + '.npy'), a)
        del a
        os.remove(os.path.join(out, c + '.raw'))
    del order
    lab = np.load(os.path.join(out, 'label.npy'), mmap_mode='r')
    tsm = np.load(os.path.join(out, 'ts.npy'), mmap_mode='r')
    meta = {'variant': variant, 'n_rows': int(n), 'n_entities': int(maps['n_entities']),
            'n_accounts': int(maps['n_accounts']), 'n_illicit': int(lab.sum()),
            'illicit_rate': float(lab.sum() / n), 'currencies': currencies, 'formats': FORMATS,
            'ts_min_minutes': int(tsm[0]), 'ts_max_minutes': int(tsm[-1]), 't0': str(T0),
            'was_sorted': is_sorted, 'parse_seconds': round(time.time() - t0, 1)}
    json.dump(meta, open(meta_path, 'w'), indent=2)
    if verbose:
        print(f'  [{variant}] cached: {json.dumps({k: meta[k] for k in ("n_rows","n_entities","n_illicit","illicit_rate")})}', flush=True)
    return meta


def load(variant, cols=COLS, mmap=True):
    d = vdir(variant)
    return {c: np.load(os.path.join(d, c + '.npy'), mmap_mode='r' if mmap else None) for c in cols}


def meta(variant):
    return json.load(open(os.path.join(vdir(variant), 'meta.json')))


def split_bounds(n, fractions=(0.6, 0.2, 0.2)):
    """Temporal split by row order of the time-sorted stream (train, val, test)."""
    a = int(round(n * fractions[0]))
    b = int(round(n * (fractions[0] + fractions[1])))
    return (0, a), (a, b), (b, n)


if __name__ == '__main__':
    for v in (sys.argv[1:] or VARIANTS):
        m = parse_variant(v)
        print(json.dumps(m), flush=True)
