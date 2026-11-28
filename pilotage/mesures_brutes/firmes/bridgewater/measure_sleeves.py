"""Sleeve coverage and sample length. Dates and counts only; no return read."""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import numpy as np, pandas as pd
from scipy import stats

P = f"{_REPO}/"
u = pd.read_parquet(P + "data/cache/trend_universe.parquet")

SLEEVES = {
    "equity":      ["^GSPC", "^NDX", "^RUT", "^GDAXI", "^FTSE", "^N225", "^AXJO",
                    "^GSPTSE", "^HSI", "^AEX", "^FCHI", "^IBEX"],
    "duration":    ["SHY", "IEF", "TLT", "AGG"],
    "inflation_linked": ["TIP"],
    "commodity":   ["CL=F", "HO=F", "NG=F", "HG=F", "PL=F", "ZC=F", "ZS=F",
                    "ZW=F", "KC=F", "SB=F", "CT=F"],
    "gold":        ["GC=F", "SI=F"],
    "credit":      ["LQD", "HYG", "EMB"],
    "fx":          ["DX-Y.NYB", "EURUSD=X", "GBPUSD=X", "AUDUSD=X", "JPY=X",
                    "CHF=X", "CAD=X", "NZDUSD=X", "SEK=X", "NOK=X", "MXN=X"],
}

def resolvable(years):
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    d = years - z**2 / 2
    return float("inf") if d <= 0 else float(np.sqrt(z**2 / d))

print(f"{'sleeve':18} {'n':>3} {'latest_start':>12} {'binding':>12}")
starts = {}
for s, cols in SLEEVES.items():
    fv = {c: u[c].first_valid_index() for c in cols}
    late = max(fv, key=lambda c: fv[c])
    starts[s] = fv[late]
    print(f"{s:18} {len(cols):3d} {str(fv[late])[:10]:>12} {late:>12}")

end = u.index[-1]
print(f"\npanel ends {str(end)[:10]}")

CONFIGS = {
    "A: 4 sleeves (eq, dur, TIP, cmd)": ["equity","duration","inflation_linked","commodity"],
    "B: 5 sleeves (+ gold)":            ["equity","duration","inflation_linked","commodity","gold"],
    "C: 6 sleeves (+ credit)":          ["equity","duration","inflation_linked","commodity","gold","credit"],
    "D: 7 sleeves (+ fx)":              ["equity","duration","inflation_linked","commodity","gold","credit","fx"],
    "E: 3 sleeves, no TIP":             ["equity","duration","commodity"],
}
print(f"\n{'configuration':36} {'start':>12} {'years':>6} {'n_instr':>8} {'smallest resolvable SR':>23}")
for name, ss in CONFIGS.items():
    st = max(starts[s] for s in ss)
    n = sum(len(SLEEVES[s]) for s in ss)
    sub = u.loc[u.index >= st]
    yrs = len(sub) / 252.0
    print(f"{name:36} {str(st)[:10]:>12} {yrs:6.1f} {n:8d} {resolvable(yrs):23.3f}")

# overlap with the macro quadrant sample (surprise z usable from 2003-03-26)
q0 = pd.Timestamp("2003-03-26")
for name, ss in CONFIGS.items():
    st = max(max(starts[s] for s in ss), q0)
    sub = u.loc[u.index >= st]
    yrs = len(sub) / 252.0
    print(f"  joint with quadrant | {name:34} start={str(st)[:10]} years={yrs:5.1f} SR_res={resolvable(yrs):.3f}")

print("\n--- reference points quoted by the programme ---")
for y in (23.2, 24.3, 22.8, 18.9, 8.9):
    print(f"  {y:5.1f} years -> smallest resolvable SR {resolvable(y):.3f}")
z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
for sr in (0.70, 0.50, 0.30):
    print(f"  SR {sr:.2f} needs {z**2*(1+sr**2/2)/sr**2:5.1f} years")
