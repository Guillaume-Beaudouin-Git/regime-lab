"""Measure the TIME CONSTANT of a microstructure HMM on real 1-min data.

Counts transitions only. No returns of any strategy are computed, by design:
the programme rule is that an angle is written before the data is touched.
"""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root
import os as _os

# Minute data of the private sibling repository: not in this repository. Point
# REGIME_LAB_PRIVATE_MINUTE at the folder that holds it; without it this script cannot run.
_PRIVATE = _os.environ.get("REGIME_LAB_PRIVATE_MINUTE", "")
if not _PRIVATE:
    raise SystemExit("set REGIME_LAB_PRIVATE_MINUTE to the folder holding the private input data")

import sys, numpy as np, pandas as pd
from hmmlearn.hmm import GaussianHMM

SRC = _PRIVATE.rstrip("/") + "/BTCUSD_M1.csv"
YEAR = sys.argv[1] if len(sys.argv) > 1 else "2024"

df = pd.read_csv(SRC, usecols=["timestamp_utc","open","high","low","close","tick_volume"])
df["dt"] = pd.to_datetime(df["timestamp_utc"])
df = df.drop(columns="timestamp_utc").set_index("dt").sort_index()
df = df.loc[YEAR]
print(f"[{YEAR}] rows={len(df):,}  {df.index[0]} -> {df.index[-1]}")

def features(d, bar):
    """Microstructure features at `bar` minutes. All strictly backward-looking."""
    if bar > 1:
        d = d.resample(f"{bar}min").agg(
            {"open":"first","high":"max","low":"min","close":"last","tick_volume":"sum"}).dropna()
    r = np.log(d["close"]).diff()
    w = max(int(60/bar), 4)                     # ~1h window
    # 1. Parkinson range (a VOLATILITY feature - kept as the control axis)
    park = (np.log(d["high"]/d["low"])**2).rolling(w).mean()**0.5
    # 2. Corwin-Schultz 2-bar high-low spread estimator (a COST feature)
    hl1 = np.log(d["high"]/d["low"])**2
    h2 = d["high"].rolling(2).max(); l2 = d["low"].rolling(2).min()
    g  = np.log(h2/l2)**2
    b  = hl1 + hl1.shift(1)
    k  = 3 - 2*np.sqrt(2)
    alpha = (np.sqrt(2*b)-np.sqrt(b))/k - np.sqrt(g/k)
    cs = (2*(np.exp(alpha)-1)/(1+np.exp(alpha))).clip(lower=0).rolling(w).median()
    # 3. variance ratio VR(bar vs 5*bar) - SCALE-FREE, trend vs consolidation
    v1 = r.rolling(5*w).var()
    v5 = r.rolling(5).sum().rolling(5*w).var()
    vr = np.log((v5/(5*v1)).replace([np.inf,-np.inf], np.nan))
    # 4. first-order autocorrelation of returns over the window (Roll / microstructure sign)
    ac = r.rolling(w).corr(r.shift(1))
    # 5. log relative tick volume vs same-minute-of-day expanding median
    lv = np.log1p(d["tick_volume"])
    lv = lv - lv.rolling(w*24).median()
    # 6. Amihud illiquidity, scale-free-ish
    am = np.log1p(r.abs()/ (d["tick_volume"].replace(0,np.nan)))
    am = am - am.rolling(w*24).median()
    X = pd.concat({"park":park,"cs":cs,"vr":vr,"ac":ac,"lvol":lv,"amihud":am}, axis=1)
    return X.replace([np.inf,-np.inf], np.nan).dropna(), park

out = []
for bar in (1, 5, 15, 60):
    X, park = features(df, bar)
    if len(X) < 5000: 
        print(f"bar={bar}: too few rows ({len(X)})"); continue
    Z = (X - X.mean())/X.std()
    for K in (2, 3, 4):
        m = GaussianHMM(n_components=K, covariance_type="diag", n_iter=40,
                        random_state=0, tol=1e-3)
        m.fit(Z.values)
        s = m.predict(Z.values)
        ntr = int((np.diff(s) != 0).sum())
        span_yr = (X.index[-1]-X.index[0]).total_seconds()/(365.25*86400)
        dwell = len(s)/max(ntr,1) * bar            # minutes
        # is the state just a volatility quantile? -> AUC-free: fraction explained
        pk = park.reindex(X.index)
        q  = pd.qcut(pk.rank(method="first"), K, labels=False)
        agree = float((pd.Series(s, index=X.index).groupby(q).apply(
            lambda g: g.value_counts(normalize=True).iloc[0])*
            pd.Series(q).value_counts(normalize=True).sort_index().values).sum())
        out.append(dict(bar=bar, K=K, n=len(s), transitions=ntr,
                        tr_per_year=ntr/span_yr, tr_per_day=ntr/(span_yr*365.25),
                        median_dwell_min=dwell, vol_quantile_agreement=agree))
        print(f"bar={bar:3d}m K={K}  n={len(s):>8,}  transitions={ntr:>7,}  "
              f"/yr={ntr/span_yr:>10,.0f}  /day={ntr/(span_yr*365.25):>7.1f}  "
              f"mean_dwell={dwell:>7.1f}min  vol-quantile agreement={agree:.3f}")

pd.DataFrame(out).to_csv(f"{_REPO}/pilotage/mesures_brutes/firmes/rentec/timeconstant_btc.csv", index=False)
