from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import pandas as pd, numpy as np
R=f"{_REPO}/"
for p in ["data/raw/panels/industry_49.parquet","data/raw/panels/size_bm_25.parquet",
          "data/raw/panels/factors_5.parquet","data/raw/prices/cross_asset.parquet",
          "data/raw/references/ref_nber.parquet"]:
    d=pd.read_parquet(R+p)
    print("="*70); print(p, d.shape)
    print(d.head(3).to_string())
    ids=d.series_id.unique()
    print("n series",len(ids), list(ids)[:60])
    print("period range", d.period.min(), d.period.max(), "dtype", d.period.dtype)
    g=d.groupby("series_id").size()
    print("obs per series: min %d max %d"%(g.min(),g.max()))
