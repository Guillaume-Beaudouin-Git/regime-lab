"""Quadrant from REAL consensus (Philadelphia Fed SPF). Counting only.

For survey quarter q the SPF publishes RGDP2 (nowcast of q) and, one survey
later, RGDP1 (the actual level of q as then known). The gap between the two is
a genuine consensus surprise, and both sides were public at the moment the
later survey landed. Same for CPI, whose columns are annualised rates.

No return is read in this file.
"""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import numpy as np, pandas as pd
S = f"{_REPO}/data/raw/plans/bridgewater_probe/"

def stamp(year, quarter):
    return pd.Period(f"{int(year)}Q{int(quarter)}", freq="Q").to_timestamp()

rg = pd.read_excel(S + "median_rgdp_level.xlsx")
cp = pd.read_excel(S + "median_cpi_level.xlsx")
un = pd.read_excel(S + "median_unemp_level.xlsx")
for d in (rg, cp, un):
    d["q"] = [stamp(y, q) for y, q in zip(d["YEAR"], d["QUARTER"])]
    d.set_index("q", inplace=True)

# growth surprise for quarter q, revealed by the survey of q+1
g = pd.DataFrame(index=rg.index)
g["base"] = rg["RGDP1"]                      # level of q-1, known at survey q
g["nowcast"] = rg["RGDP2"]                   # forecast level of q
g["actual"] = rg["RGDP1"].shift(-1)          # level of q, known at survey q+1
g["surprise"] = (g["actual"] - g["nowcast"]) / g["base"] * 400.0   # annualised pts

i = pd.DataFrame(index=cp.index)
i["nowcast"] = cp["CPI2"]                    # annualised CPI rate expected for q
i["actual"] = cp["CPI1"].shift(-1)           # annualised CPI rate realised in q
i["surprise"] = i["actual"] - i["nowcast"]   # percentage points

panel = pd.DataFrame({"g": g["surprise"], "i": i["surprise"]}).dropna()
# the surprise for quarter q is public at the survey of q+1: mid second month of q+1.
panel["available_at"] = [p + pd.DateOffset(months=4, days=14) for p in panel.index]

print(f"SPF surprise panel: {len(panel)} quarters, "
      f"{panel.index.min():%Y-%m} to {panel.index.max():%Y-%m}")
print(f"  available_at from {panel['available_at'].min():%Y-%m-%d} "
      f"to {panel['available_at'].max():%Y-%m-%d}")
print(f"  growth surprise: mean {panel['g'].mean():+.3f} sd {panel['g'].std():.3f} pts annualised")
print(f"  inflation surprise: mean {panel['i'].mean():+.3f} sd {panel['i'].std():.3f} pts")

for label, start in [("full SPF history", panel.index.min()),
                     ("asset sample (TIP, 2003-12-05)", pd.Timestamp("2003-12-05")),
                     ("credit sample (2007-12-19)", pd.Timestamp("2007-12-19"))]:
    sub = panel.loc[panel["available_at"] >= start].copy()
    lab = (sub["g"] > 0).astype(int) * 2 + (sub["i"] > 0).astype(int)
    ch = int((lab.diff().fillna(0) != 0).sum())
    yrs = (sub["available_at"].max() - sub["available_at"].min()).days / 365.25
    occ = lab.value_counts(normalize=True).sort_index()
    spells = lab.ne(lab.shift()).cumsum(); lens = lab.groupby(spells).size()
    print(f"\n{label}: {len(sub)} quarters, {yrs:.1f} years")
    print(f"  quadrant transitions {ch}  ->  {ch/yrs:.2f} per year")
    print(f"  median spell {lens.median():.1f} quarters, max {lens.max()} quarters")
    print(f"  occupancy (g-,i-) (g-,i+) (g+,i-) (g+,i+) = "
          f"{[round(float(occ.get(k,0.0)),3) for k in (0,1,2,3)]}")
    print(f"  cell counts = {[int((lab==k).sum()) for k in (0,1,2,3)]}")

# persistence: does the quadrant predict itself one quarter ahead?
sub = panel.loc[panel["available_at"] >= pd.Timestamp("2003-12-05")]
lab = (sub["g"] > 0).astype(int) * 2 + (sub["i"] > 0).astype(int)
same = float((lab == lab.shift()).mean())
print(f"\npersistence on the asset sample: P(same quadrant as last quarter) = {same:.3f}"
      f"   (independent draws with this occupancy would give "
      f"{float((lab.value_counts(normalize=True)**2).sum()):.3f})")
