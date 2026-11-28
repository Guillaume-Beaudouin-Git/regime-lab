from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import pandas as pd, numpy as np
R=f"{_REPO}/"
st=pd.read_parquet(R+"data/cache/states.parquet")
print("states", st.shape, st.index.min().date(), st.index.max().date())
yrs=(st.index.max()-st.index.min()).days/365.25
print("span years %.2f"%yrs)
for c in st.columns:
    s=st[c].dropna()
    tr=int((s.values[1:]!=s.values[:-1]).sum())
    y=(s.index.max()-s.index.min()).days/365.25
    print(f"  {c:22s} n={len(s):5d} transitions={tr:4d} per_year={tr/y:6.3f} uniq={sorted(pd.unique(s))[:6]}")
print()
so=pd.read_parquet(R+"data/cache/states_offline.parquet")
print("states_offline", so.shape, so.index.min().date(), so.index.max().date(), list(so.columns))
print()
f=pd.read_parquet(R+"data/cache/features.parquet")
print("features", f.shape, f.index.min().date(), f.index.max().date())
print(list(f.columns))
