"""Stability of the time constant across years/instruments + the cost wall.
Counts and cost quantiles only. No strategy return is computed."""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root
import os as _os

# Minute data of the private sibling repository: not in this repository. Point
# REGIME_LAB_PRIVATE_MINUTE at the folder that holds it; without it this script cannot run.
_PRIVATE = _os.environ.get("REGIME_LAB_PRIVATE_MINUTE", "")
if not _PRIVATE:
    raise SystemExit("set REGIME_LAB_PRIVATE_MINUTE to the folder holding the private input data")

import numpy as np, pandas as pd
from hmmlearn.hmm import GaussianHMM
B = _PRIVATE.rstrip("/") + "/"

def load(sym, yr):
    d = pd.read_csv(B+f"{sym}USD_M1.csv", usecols=["timestamp_utc","high","low","close","tick_volume"])
    d["dt"] = pd.to_datetime(d["timestamp_utc"]); d = d.drop(columns="timestamp_utc").set_index("dt").sort_index()
    return d.loc[yr]

def feats(d, w=60):
    r = np.log(d["close"]).diff()
    park = (np.log(d["high"]/d["low"])**2).rolling(w).mean()**0.5
    hl1 = np.log(d["high"]/d["low"])**2
    g = np.log(d["high"].rolling(2).max()/d["low"].rolling(2).min())**2
    b = hl1 + hl1.shift(1); k = 3-2*np.sqrt(2)
    a = (np.sqrt(2*b)-np.sqrt(b))/k - np.sqrt(g/k)
    cs = (2*(np.exp(a)-1)/(1+np.exp(a))).clip(lower=0)
    v1 = r.rolling(5*w).var(); v5 = r.rolling(5).sum().rolling(5*w).var()
    vr = np.log((v5/(5*v1)).replace([np.inf,-np.inf],np.nan))
    ac = r.rolling(w).corr(r.shift(1))
    lv = np.log1p(d["tick_volume"]); lv = lv - lv.rolling(w*24).median()
    am = np.log1p(r.abs()/d["tick_volume"].replace(0,np.nan)); am = am - am.rolling(w*24).median()
    X = pd.concat({"park":park,"cs":cs.rolling(w).median(),"vr":vr,"ac":ac,"lvol":lv,"amihud":am},axis=1)
    return X.replace([np.inf,-np.inf],np.nan).dropna(), cs

print("=== A. time constant, K=3, 1-min, across years and instruments ===")
rows=[]
for sym, yr in [("BTC","2020"),("BTC","2022"),("BTC","2024"),("BTC","2025"),
                ("ETH","2024"),("SOL","2024"),("DOGE","2024")]:
    try:
        d = load(sym, yr)
    except Exception as e:
        print(sym, yr, "LOAD ERR", e); continue
    X, cs = feats(d)
    Z = (X-X.mean())/X.std()
    m = GaussianHMM(n_components=3, covariance_type="diag", n_iter=30, random_state=0, tol=1e-3)
    m.fit(Z.values); s = m.predict(Z.values)
    ntr = int((np.diff(s)!=0).sum())
    yrs = (X.index[-1]-X.index[0]).total_seconds()/(365.25*86400)
    dur = np.diff(np.flatnonzero(np.diff(s)!=0)) if ntr>2 else np.array([np.nan])
    rows.append(dict(sym=sym, year=yr, n=len(s), tr=ntr, tr_per_yr=ntr/yrs,
                     tr_per_day=ntr/(yrs*365.25), median_dwell_min=float(np.median(dur))))
    print(f"{sym} {yr}: n={len(s):>8,} transitions={ntr:>7,} /yr={ntr/yrs:>9,.0f} "
          f"/day={ntr/(yrs*365.25):>6.1f} median_dwell={np.median(dur):>6.0f}min")
pd.DataFrame(rows).to_csv(f"{_REPO}/pilotage/mesures_brutes/firmes/rentec/stability.csv",index=False)

print("\n=== B. the cost wall: Corwin-Schultz effective half-spread, bps, 1-min bars ===")
for sym in ["BTC","ETH","SOL","DOGE","XLM"]:
    for yr in ["2022","2025"]:
        try: d = load(sym, yr)
        except Exception: continue
        _, cs = feats(d)
        s = (cs.dropna()*1e4)/2.0   # half-spread in bps
        print(f"{sym} {yr}: n={len(s):>8,} half-spread bps  p25={s.quantile(.25):6.2f} "
              f"med={s.median():6.2f} p75={s.quantile(.75):6.2f} p95={s.quantile(.95):7.2f} "
              f"p99={s.quantile(.99):8.2f}  mean={s.mean():6.2f}")
