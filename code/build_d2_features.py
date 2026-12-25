"""
Correct, causal behavioural features for D2 (IBM TabFormer card transactions), with
entity identifiers retained for graph construction (J5).

The earlier pipeline computed rolling statistics with pandas groupby().rolling() on a
time-sorted frame and assigned the group-ordered result back positionally (.values),
which attaches every rolling feature to an unrelated transaction; it also measured time
in kiloseconds (datetime64[us] // 1e9). This builder computes every feature in
(user-card, time) order with explicit index bookkeeping and maps results back.

Per transaction, using only strictly earlier transactions of the same user-card:
  n_prior_1h, n_prior_24h     transaction counts in the trailing 1 h / 24 h
  spend_z                     z-score of the amount vs. the trailing 90-day mean/std (>= 3 priors)
  geo_km                      haversine distance from the mean state centroid of the last 30
                              in-person transactions (online/foreign transactions: no location)
  secs_since_last             seconds since the previous transaction (-1 if none)
  merchant_prior_count        earlier transactions of this user-card at this merchant
  cold_start_spend, cold_start_geo
Output: <FCE_CACHE>/d2/d2_features_v2.parquet (time-sorted) and a validation report.
"""
import json
import math
import os

import paths
import time

import numba as nb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

import us_state_centroids as USC

RAW = os.path.join(paths.DATA, 'credit_card_transactions-ibm_v2.csv')
OUT_DIR = os.path.join(paths.CACHE, 'd2')


@nb.njit(cache=True)
def _rolling(grp, ts, amt, lat, lon, has_loc):
    n = ts.shape[0]
    n1h = np.zeros(n, np.int32)
    n24 = np.zeros(n, np.int32)
    spz = np.zeros(n, np.float32)
    cold = np.ones(n, np.int8)
    geo = np.zeros(n, np.float32)
    cold_geo = np.ones(n, np.int8)
    since = np.full(n, -1.0, np.float64)
    start = 0
    R = 6371.0
    while start < n:
        end = start
        while end < n and grp[end] == grp[start]:
            end += 1
        p1 = start
        p24 = start
        p90 = start
        s = 0.0
        ss = 0.0
        ring_lat = np.zeros(30)
        ring_lon = np.zeros(30)
        nring = 0
        head = 0
        for i in range(start, end):
            t = ts[i]
            while p1 < i and t - ts[p1] > 3600:
                p1 += 1
            while p24 < i and t - ts[p24] > 86400:
                p24 += 1
            while p90 < i and t - ts[p90] > 90 * 86400:
                s -= amt[p90]
                ss -= amt[p90] * amt[p90]
                p90 += 1
            n1h[i] = i - p1
            n24[i] = i - p24
            k = i - p90
            if k >= 3:
                mu = s / k
                var = max(ss / k - mu * mu, 0.0)
                spz[i] = (amt[i] - mu) / (math.sqrt(var) + 1e-5)
                cold[i] = 0
            if i > start:
                since[i] = t - ts[i - 1]
            if nring > 0 and has_loc[i]:
                mlat = 0.0
                mlon = 0.0
                for r in range(nring):
                    mlat += ring_lat[r]
                    mlon += ring_lon[r]
                mlat /= nring
                mlon /= nring
                p_1 = math.radians(mlat)
                p_2 = math.radians(lat[i])
                dphi = p_2 - p_1
                dl = math.radians(lon[i] - mlon)
                a = math.sin(dphi / 2) ** 2 + math.cos(p_1) * math.cos(p_2) * math.sin(dl / 2) ** 2
                geo[i] = 2 * R * math.asin(math.sqrt(min(1.0, a)))
                cold_geo[i] = 0
            # this transaction joins the history
            s += amt[i]
            ss += amt[i] * amt[i]
            if has_loc[i]:
                ring_lat[head] = lat[i]
                ring_lon[head] = lon[i]
                head = (head + 1) % 30
                nring = min(nring + 1, 30)
        start = end
    return n1h, n24, spz, cold, geo, cold_geo, since


def build():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    cols = ['User', 'Card', 'Year', 'Month', 'Day', 'Time', 'Amount', 'Use Chip', 'Merchant Name', 'Merchant City',
            'Merchant State', 'MCC', 'Errors?', 'Is Fraud?']
    import pyarrow.compute as pc
    tbl = pacsv.read_csv(RAW, convert_options=pacsv.ConvertOptions(
        include_columns=cols, column_types={'Merchant Name': pa.int64(), 'Amount': pa.string(), 'Time': pa.string(),
                                            'Merchant State': pa.string(), 'Errors?': pa.string()}))
    n = tbl.num_rows
    df = pd.DataFrame({'User': tbl['User'].to_numpy().astype(np.int32), 'Card': tbl['Card'].to_numpy().astype(np.int8),
                       'MCC': tbl['MCC'].to_numpy().astype(np.int32),
                       'Merchant Name': tbl['Merchant Name'].to_numpy()})
    df['amount'] = pc.cast(pc.replace_substring(tbl['Amount'], '$', ''), pa.float64()).to_numpy()
    hh = pc.cast(pc.utf8_slice_codeunits(tbl['Time'], 0, 2), pa.int64()).to_numpy()
    mm = pc.cast(pc.utf8_slice_codeunits(tbl['Time'], 3, 5), pa.int64()).to_numpy()
    day = pd.to_datetime(dict(year=tbl['Year'].to_numpy(), month=tbl['Month'].to_numpy(), day=tbl['Day'].to_numpy()))
    df['timestamp'] = day + pd.to_timedelta(hh * 60 + mm, unit='min')
    ts = (df['timestamp'].values.astype('datetime64[s]').astype(np.int64))
    uc = (df['User'].values.astype(np.int64) * 10 + df['Card'].values.astype(np.int64))
    for c in ('Use Chip', 'Errors?', 'Merchant State'):
        enc = pc.dictionary_encode(pc.fill_null(tbl[c], 'None')).combine_chunks()
        df[c] = pd.Categorical.from_codes(enc.indices.to_numpy(zero_copy_only=False),
                                          [str(x) for x in enc.dictionary.to_pylist()])
    online = pc.equal(pc.utf8_upper(pc.fill_null(tbl['Merchant City'], '')), 'ONLINE').to_numpy(zero_copy_only=False)
    is_fraud = pc.equal(tbl['Is Fraud?'], 'Yes').to_numpy(zero_copy_only=False)
    del tbl
    cats = list(df['Merchant State'].cat.categories)
    lat_c = np.array([USC.STATE_CENTROIDS.get(s.strip().upper(), (np.nan, np.nan))[0] for s in cats])
    lon_c = np.array([USC.STATE_CENTROIDS.get(s.strip().upper(), (np.nan, np.nan))[1] for s in cats])
    codes = df['Merchant State'].cat.codes.values
    lat = lat_c[codes]
    lon = lon_c[codes]
    has_loc = pd.Series((~online) & np.isfinite(lat))
    lat = np.nan_to_num(lat)
    lon = np.nan_to_num(lon)
    order = np.lexsort((np.arange(n), ts, uc))  # user-card, then time, then file order
    res = _rolling(uc[order], ts[order], df['amount'].values[order], lat[order], lon[order], has_loc.values[order])
    names = ['n_prior_1h', 'n_prior_24h', 'spend_z', 'cold_start_spend', 'geo_km', 'cold_start_geo', 'secs_since_last']
    for nm, arr in zip(names, res):
        full = np.empty(n, dtype=arr.dtype)
        full[order] = arr
        df[nm] = full
    merch = df['Merchant Name'].values
    o2 = np.lexsort((np.arange(n), ts, merch, uc))
    key = np.stack([uc[o2], merch[o2]])
    new_grp = np.r_[True, (key[0, 1:] != key[0, :-1]) | (key[1, 1:] != key[1, :-1])]
    grp_id = np.cumsum(new_grp) - 1
    first = np.flatnonzero(new_grp)
    cnt = np.arange(n) - first[grp_id]
    mpc = np.empty(n, np.int32)
    mpc[o2] = cnt
    df['merchant_prior_count'] = mpc
    df['is_fraud'] = is_fraud.astype(np.int8)
    df['user_card'] = uc
    df['merchant'] = merch
    df['has_location'] = has_loc.values.astype(np.int8)
    keep =['timestamp', 'user_card', 'User', 'merchant', 'amount', 'Use Chip', 'MCC', 'Errors?', 'Merchant State',
            'has_location', 'is_fraud'] + names + ['merchant_prior_count']
    out = df[keep].sort_values('timestamp', kind='stable').reset_index(drop=True)
    out.to_parquet(os.path.join(OUT_DIR, 'd2_features_v2.parquet'), index=False)
    # validation: a transaction whose previous one (same card) was > 1 h earlier must have n_prior_1h == 0
    gap = out['secs_since_last'].values
    v = {'rows': int(n), 'fraud': int(out['is_fraud'].sum()), 'user_cards': int(len(np.unique(uc))),
         'merchants': int(len(np.unique(merch))),
         'check_gap_gt_1h_has_zero_velocity': float((out.loc[gap > 3600, 'n_prior_1h'] == 0).mean()),
         'check_gap_le_1h_has_positive_velocity': float((out.loc[(gap >= 0) & (gap <= 3600), 'n_prior_1h'] > 0).mean()),
         'median_secs_since_last': float(np.median(gap[gap >= 0])),
         'corr_with_fraud': {c: float(np.corrcoef(out[c].astype(float), out['is_fraud'])[0, 1])
                             for c in ['n_prior_1h', 'n_prior_24h', 'spend_z', 'geo_km', 'merchant_prior_count']},
         'seconds': round(time.time() - t0, 1)}
    json.dump(v, open(os.path.join(OUT_DIR, 'd2_features_v2_report.json'), 'w'), indent=2)
    print(json.dumps(v, indent=1))


if __name__ == '__main__':
    build()
