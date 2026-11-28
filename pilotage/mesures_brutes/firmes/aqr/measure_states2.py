"""Second pass: correct handling of the cached features (they are expanding z-scores,
clipped at +/-5, not levels), plus persistence and tilt turnover.

Still measurement only. No strategy return is computed anywhere in this file.
"""
from __future__ import annotations
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import io
import numpy as np
import pandas as pd

RAW = f"{_REPO}/data/"
VERIF = f"{_REPO}/data/raw/plans/aqr/"

def wide(path):
    df = pd.read_parquet(path)
    return df.pivot(index="period", columns="series_id", values="value").sort_index()

szbm = wide(RAW + "raw/panels/size_bm_25.parquet")
feat = pd.read_parquet(RAW + "cache/features.parquet")
CAL = szbm.index                               # the Ken French trading calendar

# ---- price-updated value spread, rebuilt on the panel calendar --------------
text = open(VERIF + "25_Portfolios_5x5.csv", encoding="latin-1").read().splitlines()
start = next(i for i, l in enumerate(text) if l.startswith(",SMALL LoBM") and i > 5000)
rows = [l for l in text[start + 1:]]
rows = rows[: next(i for i, l in enumerate(rows) if not l[:6].isdigit())]
beme = pd.read_csv(io.StringIO("\n".join([text[start], *rows])))
beme = beme.rename(columns={beme.columns[0]: "period"})
beme["period"] = pd.to_datetime(beme["period"].astype(str), format="%Y%m")
beme = beme.set_index("period"); beme.columns = [c.strip() for c in beme.columns]

GROWTH = ["SMALL LoBM", "ME2 BM1", "ME3 BM1", "ME4 BM1", "BIG LoBM"]
VALUE  = ["SMALL HiBM", "ME2 BM5", "ME3 BM5", "ME4 BM5", "BIG HiBM"]
COL = {"SMALL LoBM":"szbm_small_lobm","ME2 BM1":"szbm_me2_bm1","ME3 BM1":"szbm_me3_bm1",
       "ME4 BM1":"szbm_me4_bm1","BIG LoBM":"szbm_big_lobm","SMALL HiBM":"szbm_small_hibm",
       "ME2 BM5":"szbm_me2_bm5","ME3 BM5":"szbm_me3_bm5","ME4 BM5":"szbm_me4_bm5",
       "BIG HiBM":"szbm_big_hibm"}
legs = {}
for leg, names in [("growth", GROWTH), ("value", VALUE)]:
    anchor = beme[names].mean(axis=1)
    anchor = anchor[anchor.index.month == 7]
    r = szbm[[COL[n] for n in names]].mean(axis=1) / 100.0
    out = pd.Series(index=CAL, dtype=float)
    for year in range(1990, 2027):
        key = pd.Timestamp(f"{year}-07-01")
        if key not in anchor.index: continue
        w = CAL[(CAL >= f"{year}-08-01") & (CAL < f"{year+1}-08-01")]
        if len(w) == 0: continue
        out.loc[w] = float(anchor.loc[key]) / (1 + r.reindex(w)).cumprod()
    legs[leg] = out
vs = np.log(legs["value"] / legs["growth"]).rename("value_spread").dropna()

nfci = wide(RAW + "raw/macro/fin_nfci.parquet")["fin_nfci"]
baa  = wide(RAW + "raw/macro/fin_baa_spread.parquet")["fin_baa_spread"]
aaa  = wide(RAW + "raw/macro/fin_aaa_spread.parquet")["fin_aaa_spread"]

# everything onto the panel calendar, point in time (weekly NFCI forward filled)
cands = {
    "value spread, price-updated": vs.reindex(CAL).ffill(),
    "NFCI level": nfci.reindex(CAL).ffill(),
    "NFCI 13w change": nfci.diff(13).reindex(CAL).ffill(),
    "BAA-AAA quality spread": (baa - aaa).reindex(CAL).ffill(),
    "xs_dispersion_szbm (z, on disk)": feat["xs_dispersion_szbm"].reindex(CAL),
    "xs_dispersion_ind (z, on disk)": feat["xs_dispersion_ind"].reindex(CAL),
    "xs_avg_corr (z, on disk)": feat["xs_avg_corr"].reindex(CAL),
    "[placebo] vol_rv_63 (z, on disk)": feat["vol_rv_63"].reindex(CAL),
}

def ezscore(x, min_periods=504):
    m, s = x.expanding(min_periods).mean(), x.expanding(min_periods).std()
    return ((x - m) / s.replace(0, np.nan)).clip(-3, 3)

def dwell(state, k):
    s = state.dropna(); out = s.to_numpy().copy(); last = out[0]; held = 0
    for i, v in enumerate(s.to_numpy()):
        if v != last and held >= k:
            last = v; held = 0
        held += 1; out[i] = last
    return pd.Series(out, index=s.index)

def tr_per_year(state):
    s = state.dropna()
    return float((s.diff() != 0).sum() - 1) / ((s.index[-1] - s.index[0]).days / 365.25)

def halflife(x):
    y = x.dropna()
    rho = y.autocorr(lag=1)
    return np.log(0.5) / np.log(rho) if 0 < rho < 1 else np.nan

print(f"{'state':34s} {'n':>5s} {'yrs':>5s} {'HL(d)':>7s} {'bin tr/yr':>9s} {'+21d':>6s} {'+63d':>6s} "
      f"{'tilt turn/yr':>12s} {'rho vol':>8s} {'rho VS':>7s}")
vol = cands["[placebo] vol_rv_63 (z, on disk)"]
for name, x in cands.items():
    z = ezscore(x)
    med = x.expanding(504).median()
    b = (x > med).astype(float).where(med.notna()).dropna()
    tilt = (z / 2.0).clip(-1, 1)                    # the continuous tilt the plan would use
    turn = float(tilt.diff().abs().sum()) / ((tilt.dropna().index[-1] - tilt.dropna().index[0]).days / 365.25)
    j = pd.concat([x.rename("a"), vol.rename("b")], axis=1).dropna()
    k = pd.concat([x.rename("a"), cands["value spread, price-updated"].rename("c")], axis=1).dropna()
    print(f"{name:34s} {x.notna().sum():5d} "
          f"{(x.dropna().index[-1]-x.dropna().index[0]).days/365.25:5.1f} {halflife(x):7.1f} "
          f"{tr_per_year(b):9.2f} {tr_per_year(dwell(b,21)):6.2f} {tr_per_year(dwell(b,63)):6.2f} "
          f"{turn:12.2f} {j.a.corr(j.b):+8.3f} {k.a.corr(k.c):+7.3f}")

print("\nVALUE SPREAD, extra detail")
print(f"  daily obs {len(vs)}  {vs.index.min().date()} -> {vs.index.max().date()}")
print(f"  June reformations inside the window: {sum(1 for y in range(1990,2027) if pd.Timestamp(f'{y}-07-01') in beme.index)}")
z = ezscore(vs.reindex(CAL).ffill())
for band in (0.5, 1.0):
    sgn = np.sign(z.where(z.abs() > band)).ffill().dropna()
    print(f"  sign changes of a +/-{band} band tilt: {tr_per_year(sgn):.2f}/yr")
print(f"  share of sessions with |z| > 1 : {(z.abs()>1).mean():.3f}")
print(f"  AR(1) half-life of the level   : {halflife(vs):.0f} sessions ({halflife(vs)/252:.2f} years)")
