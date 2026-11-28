"""A-priori power for an EXECUTION study measured in bps, and the oracle ceiling
of within-window cost dispersion. No strategy return is computed."""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root
import os as _os

# Minute data of the private sibling repository: not in this repository. Point
# REGIME_LAB_PRIVATE_MINUTE at the folder that holds it; without it this script cannot run.
_PRIVATE = _os.environ.get("REGIME_LAB_PRIVATE_MINUTE", "")
if not _PRIVATE:
    raise SystemExit("set REGIME_LAB_PRIVATE_MINUTE to the folder holding the private input data")

import sys, numpy as np, pandas as pd
sys.path.insert(0,str(_REPO))
from regime_lab.analysis.bootstrap import stationary_indices
from scipy import stats
B = _PRIVATE.rstrip("/") + "/"

def cs_halfspread_bps(d):
    hl1 = np.log(d["high"]/d["low"])**2
    g = np.log(d["high"].rolling(2).max()/d["low"].rolling(2).min())**2
    b = hl1 + hl1.shift(1); k = 3-2*np.sqrt(2)
    a = (np.sqrt(2*b)-np.sqrt(b))/k - np.sqrt(g/k)
    return (2*(np.exp(a)-1)/(1+np.exp(a))).clip(lower=0)*1e4/2

print("=== ORACLE CEILING: within-60-min dispersion of the cost proxy (bps) ===")
print("mean-min is an EX-POST oracle: an unattainable upper bound, labelled as such.\n")
daily = {}
for sym in ["BTC","ETH","SOL","DOGE"]:
    d = pd.read_csv(B+f"{sym}USD_M1.csv", usecols=["timestamp_utc","high","low","close"])
    d["dt"]=pd.to_datetime(d["timestamp_utc"]); d=d.drop(columns="timestamp_utc").set_index("dt").sort_index()
    d = d.loc["2021":"2026"]
    s = cs_halfspread_bps(d).dropna()
    w = s.groupby(pd.Grouper(freq="60min"))
    agg = pd.DataFrame({"mean":w.mean(),"min":w.min(),"p25":w.quantile(.25),
                        "med":w.median(),"n":w.count()})
    agg = agg[agg["n"]>=50]
    oracle = (agg["mean"]-agg["min"]); realistic = (agg["mean"]-agg["p25"])
    dly = pd.DataFrame({"oracle":oracle,"realistic":realistic}).groupby(
        pd.Grouper(freq="1D")).mean().dropna()
    daily[sym]=dly
    print(f"{sym}: windows={len(agg):,} days={len(dly):,} | per-window ORACLE mean-min "
          f"med={oracle.median():.2f} mean={oracle.mean():.2f} bps | "
          f"REALISTIC mean-p25 med={realistic.median():.2f} mean={realistic.mean():.2f} bps")

print("\n=== MDE: smallest detectable daily-aggregated cost difference, bps/side ===")
print("stationary block bootstrap (Politis-Romano), mean block = 21 days, alpha .05, power .80\n")
z = stats.norm.ppf(0.975)+stats.norm.ppf(0.80)
for sym, dly in daily.items():
    x = dly["realistic"].values
    n = len(x); rng=np.random.default_rng(0); draws=2000
    boots=np.empty(draws)
    for i in range(draws):
        idx = stationary_indices(n, 21, rng)
        boots[i]=x[idx].mean()
    se = boots.std(ddof=1)
    print(f"{sym}: days={n:,}  mean prize={x.mean():.3f} bps  bootstrap SE={se:.4f}  "
          f"MDE={z*se:.3f} bps  -> prize/MDE = {x.mean()/(z*se):.1f}x")

print("\n=== Daily-Sharpe reference MDE, for comparability with the programme ===")
for yrs in (5.6, 8.4, 23.2):
    n = int(yrs*365)                      # crypto trades 24/7
    rng=np.random.default_rng(0)
    r = rng.standard_normal(n)*0.01
    draws=2000; boots=np.empty(draws)
    for i in range(draws):
        idx = stationary_indices(n, 63, rng)
        rr = r[idx]; boots[i]= rr.mean()/rr.std(ddof=1)*np.sqrt(365)
    print(f"{yrs:5.1f} yr ({n:,} sessions @365/yr): MDE on a Sharpe difference "
          f"~ {z*boots.std(ddof=1):.3f}")
