"""Measure only: sample coverage, state time constants, orthogonality to volatility.

No strategy return is computed anywhere in this file. It counts rows, dates and
state transitions, and correlates candidate state variables with each other.
"""
from __future__ import annotations
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import io, re
import numpy as np
import pandas as pd

RAW = f"{_REPO}/data/"
VERIF = f"{_REPO}/data/raw/plans/aqr/"

def wide(path, value="value"):
    df = pd.read_parquet(path)
    return df.pivot(index="period", columns="series_id", values=value).sort_index()

szbm = wide(RAW + "raw/panels/size_bm_25.parquet")
ind  = wide(RAW + "raw/panels/industry_49.parquet")
ff   = wide(RAW + "raw/panels/factors_5.parquet")
feat = pd.read_parquet(RAW + "cache/features.parquet")

print("PANELS")
for n, d in [("size_bm_25", szbm), ("industry_49", ind), ("factors_5", ff)]:
    print(f"  {n:12s} {d.shape[0]} sessions x {d.shape[1]} series, {d.index.min().date()} -> {d.index.max().date()}, "
          f"years={(d.index.max()-d.index.min()).days/365.25:.2f}, nan={int(d.isna().sum().sum())}")

# ---- the June BE/ME table from the Ken French monthly file -------------------
text = open(VERIF + "25_Portfolios_5x5.csv", encoding="latin-1").read().splitlines()
start = next(i for i, l in enumerate(text) if l.startswith(",SMALL LoBM") and i > 5000)
rows = []
for l in text[start + 1:]:
    if not l[:6].isdigit():
        break
    rows.append(l)
beme = pd.read_csv(io.StringIO("\n".join([text[start], *rows])))
beme = beme.rename(columns={beme.columns[0]: "period"})
beme["period"] = pd.to_datetime(beme["period"].astype(str), format="%Y%m")
beme = beme.set_index("period")
beme.columns = [c.strip() for c in beme.columns]
print("\nBE/ME SECTION (Ken French, monthly rows)")
print(f"  {beme.shape[0]} monthly rows x {beme.shape[1]} portfolios, {beme.index.min().date()} -> {beme.index.max().date()}")

# how much of the monthly variation of BE/ME arrives in the June reformation?
chg = np.log(beme).diff().abs()
is_reform = beme.index.month == 7
print(f"  mean |dlog BE/ME| in July (reformation month) : {chg[is_reform].mean().mean():.4f}")
print(f"  mean |dlog BE/ME| in the other eleven months  : {chg[~is_reform].mean().mean():.4f}")
print(f"  ratio                                          : {chg[is_reform].mean().mean()/chg[~is_reform].mean().mean():.2f}x")

# ---- price-updated value spread --------------------------------------------
GROWTH = ["SMALL LoBM", "ME2 BM1", "ME3 BM1", "ME4 BM1", "BIG LoBM"]
VALUE  = ["SMALL HiBM", "ME2 BM5", "ME3 BM5", "ME4 BM5", "BIG HiBM"]
COL = {"SMALL LoBM": "szbm_small_lobm", "ME2 BM1": "szbm_me2_bm1", "ME3 BM1": "szbm_me3_bm1",
       "ME4 BM1": "szbm_me4_bm1", "BIG LoBM": "szbm_big_lobm", "SMALL HiBM": "szbm_small_hibm",
       "ME2 BM5": "szbm_me2_bm5", "ME3 BM5": "szbm_me3_bm5", "ME4 BM5": "szbm_me4_bm5",
       "BIG HiBM": "szbm_big_hibm"}

legs = {}
for leg, names in [("growth", GROWTH), ("value", VALUE)]:
    anchor = beme[names].mean(axis=1)                      # formation-month BE/ME, equal weight over size
    anchor = anchor[anchor.index.month == 7]               # July row = first month of the new formation
    r = szbm[[COL[n] for n in names]].mean(axis=1) / 100.0 # daily simple return of the leg
    out = pd.Series(index=szbm.index, dtype=float)
    for year in range(1990, 2027):
        try:
            a = float(anchor.loc[f"{year}-07-01"])
        except KeyError:
            continue
        window = szbm.index[(szbm.index >= f"{year}-08-01") & (szbm.index < f"{year+1}-08-01")]
        if len(window) == 0:
            continue
        cum = (1 + r.reindex(window)).cumprod()
        out.loc[window] = a / cum                          # ME grows with the return, BE/ME falls
    legs[leg] = out

vs = np.log(legs["value"] / legs["growth"]).rename("value_spread").dropna()
print("\nPRICE-UPDATED VALUE SPREAD (log BE/ME value leg over growth leg)")
print(f"  {len(vs)} daily observations, {vs.index.min().date()} -> {vs.index.max().date()}, "
      f"years={(vs.index.max()-vs.index.min()).days/365.25:.2f}")
print(f"  level: min {vs.min():.3f} median {vs.median():.3f} max {vs.max():.3f}")

# ---- candidate states -------------------------------------------------------
def expanding_median_state(x: pd.Series, min_periods: int = 504) -> pd.Series:
    med = x.expanding(min_periods=min_periods).median()
    return (x > med).astype(float).where(med.notna())

def dwell_filter(state: pd.Series, min_dwell: int) -> pd.Series:
    s = state.dropna()
    out = s.copy()
    last = s.iloc[0]; held = 0
    for i, v in enumerate(s.to_numpy()):
        if v != last and held >= min_dwell:
            last = v; held = 0
        held += 1
        out.iloc[i] = last
    return out

def transitions(state: pd.Series) -> tuple[int, float, float]:
    s = state.dropna()
    n = int((s.diff() != 0).sum() - 1)
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    return n, yrs, n / yrs

nfci = wide(RAW + "raw/macro/fin_nfci.parquet")["fin_nfci"]
baa  = wide(RAW + "raw/macro/fin_baa_spread.parquet")["fin_baa_spread"]
aaa  = wide(RAW + "raw/macro/fin_aaa_spread.parquet")["fin_aaa_spread"]
quality = (baa - aaa).rename("quality_spread")

cands = {
    "NFCI level > expanding median (weekly)": nfci,
    "NFCI 13w change > 0 (weekly)": nfci.diff(13),
    "BAA-AAA quality spread (daily)": quality,
    "xs_dispersion_szbm (daily, on disk)": feat["xs_dispersion_szbm"],
    "xs_dispersion_ind (daily, on disk)": feat["xs_dispersion_ind"],
    "xs_avg_corr (daily, on disk)": feat["xs_avg_corr"],
    "value spread, price-updated (daily)": vs,
    "[placebo] vol_rv_63 (daily)": feat["vol_rv_63"],
}
print("\nTIME CONSTANT of each candidate state, binarised at its own expanding median")
print(f"{'state':42s} {'n':>6s} {'years':>6s} {'raw tr/yr':>10s} {'21d dwell':>10s} {'63d dwell':>10s}")
states = {}
for name, series in cands.items():
    s = series.dropna()
    raw = expanding_median_state(s).dropna()
    n, yrs, per = transitions(raw)
    d21 = transitions(dwell_filter(raw, 21))[2]
    d63 = transitions(dwell_filter(raw, 63))[2]
    states[name] = raw
    print(f"{name:42s} {len(s):6d} {yrs:6.2f} {per:10.3f} {d21:10.3f} {d63:10.3f}")

# ---- orthogonality to volatility -------------------------------------------
logvol = np.log(feat["vol_rv_63"]).rename("log_rv63")
print("\nCORRELATION of the candidate LEVEL with log realised volatility (63d), daily overlap")
for name, series in cands.items():
    j = pd.concat([series.rename("x"), logvol], axis=1).dropna()
    if len(j) < 500:
        print(f"  {name:42s} too short"); continue
    print(f"  {name:42s} rho={j['x'].corr(j['log_rv63']):+.3f}  n={len(j)}")

# state agreement with the study's own A' partition
st = pd.read_parquet(RAW + "cache/states.parquet")["A' sparse jump"].dropna()
print("\nAGREEMENT with A' sparse jump (share of sessions in the same bucket)")
for name, s in states.items():
    j = pd.concat([s.rename("x"), st.rename("a")], axis=1).dropna()
    if len(j) < 500: continue
    print(f"  {name:42s} agree={max((j.x==j.a).mean(), (j.x!=j.a).mean()):.3f} n={len(j)}")
