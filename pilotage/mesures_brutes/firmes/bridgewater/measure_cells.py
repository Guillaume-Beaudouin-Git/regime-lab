"""Sessions per quadrant cell on the asset sample. Counting only."""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import numpy as np, pandas as pd
SP = f"{_REPO}/data/raw/plans/bridgewater_probe/"
def stamp(y,q): return pd.Period(f"{int(y)}Q{int(q)}", freq="Q").to_timestamp()
rg = pd.read_excel(SP+"median_rgdp_level.xlsx"); cp = pd.read_excel(SP+"median_cpi_level.xlsx")
for d in (rg,cp):
    d["q"]=[stamp(y,q) for y,q in zip(d["YEAR"],d["QUARTER"])]; d.set_index("q",inplace=True)
g=(rg["RGDP1"].shift(-1)-rg["RGDP2"])/rg["RGDP1"]*400.0
i=cp["CPI1"].shift(-1)-cp["CPI2"]
panel=pd.DataFrame({"g":g,"i":i}).dropna()
panel["available_at"]=[p+pd.DateOffset(months=4,days=14) for p in panel.index]
panel["lab"]=(panel["g"]>0).astype(int)*2+(panel["i"]>0).astype(int)

u=pd.read_parquet(f"{_REPO}/data/cache/trend_universe.parquet")
grid=u.index[u.index>=pd.Timestamp("2003-12-05")]
s=pd.Series(panel["lab"].to_numpy(), index=pd.DatetimeIndex(panel["available_at"]))
daily=s.reindex(grid.union(s.index)).ffill().reindex(grid).dropna().astype(int)
cnt=daily.value_counts().sort_index()
print(f"sessions on the asset sample: {len(daily)}  ({len(daily)/252:.1f} years)")
names={0:"(growth-, inflation-)",1:"(growth-, inflation+)",2:"(growth+, inflation-)",3:"(growth+, inflation+)"}
for k in (0,1,2,3):
    n=int(cnt.get(k,0)); print(f"  {names[k]:26} {n:5d} sessions  {n/len(daily):6.1%}  ~{n/252:.1f} years  "
                               f"{int((panel.loc[panel['available_at']>=pd.Timestamp('2003-12-05'),'lab']==k).sum()):3d} quarters")
# independent blocks: a quarter is the block, so effective n is the quarter count
print(f"\nblocks of independent information = quarters = "
      f"{int((panel['available_at']>=pd.Timestamp('2003-12-05')).sum())}, "
      f"i.e. {int((panel['available_at']>=pd.Timestamp('2003-12-05')).sum())/4:.1f} per cell on average")
# walk-forward folds
n_q=int((panel['available_at']>=pd.Timestamp('2003-12-05')).sum())
for k in (5,6,8):
    print(f"  {k} walk-forward folds -> {n_q/k:.1f} quarters ({n_q/k/4:.1f} years) per fold, "
          f"{len(daily)//k} sessions per fold")
