from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import pandas as pd, numpy as np
R=f"{_REPO}/"
for p in ["data/cache/trend_universe.parquet","data/cache/trend_universe_m1.parquet",
          "data/raw/panels/industry_49.parquet","data/raw/panels/size_bm_25.parquet",
          "data/raw/panels/factors_5.parquet","data/raw/prices/cross_asset.parquet",
          "data/cache/states.parquet"]:
    try:
        df=pd.read_parquet(R+p)
        print("="*70); print(p)
        print("shape",df.shape,"index",type(df.index).__name__)
        try: print("dates",df.index.min(),"->",df.index.max())
        except Exception as e: print("idx err",e)
        print("cols",list(df.columns)[:60])
    except Exception as e:
        print("="*70); print(p,"FAIL",e)
