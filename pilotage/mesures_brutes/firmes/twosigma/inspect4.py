from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root
import os as _os

# Daily futures of the private sibling repository: not in this repository. Point
# REGIME_LAB_PRIVATE_DAILY at the folder that holds it; without it this script cannot run.
_PRIVATE = _os.environ.get("REGIME_LAB_PRIVATE_DAILY", "")
if not _PRIVATE:
    raise SystemExit("set REGIME_LAB_PRIVATE_DAILY to the folder holding the private input data")

import pandas as pd, glob, os
base=_PRIVATE.rstrip("/") + "/"
for f in sorted(glob.glob(base+"*.parquet")):
    try:
        d=pd.read_parquet(f)
        idx=d.index
        print(os.path.basename(f), d.shape, list(d.columns)[:8])
        if hasattr(idx,'min'): print("   idx", idx.min(), "->", idx.max())
    except Exception as e: print(os.path.basename(f),"FAIL",e)
