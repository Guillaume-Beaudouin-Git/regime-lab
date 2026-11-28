"""Second pass: signal flip rates (cost arithmetic), state occupancy, power curve.
Still no strategy return anywhere."""
from __future__ import annotations
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import numpy as np, pandas as pd
from pathlib import Path
ROOT = _REPO
px = pd.read_parquet(ROOT / "data/cache/trend_universe_m1.parquet")
start = pd.Timestamp("2003-07-16"); sub = slice(start, None)

def sgn(p, lb, sk): return np.sign(p.shift(sk) / p.shift(lb) - 1.0)

print("SIGNAL FLIP RATES (sign changes per instrument per year) — drives incremental cost")
for lb, sk in ((252,21),(126,10),(63,5),(42,1),(21,1)):
    s = sgn(px, lb, sk).loc[sub]
    flips = (s.diff().abs() > 0).sum()            # per instrument, whole sample
    yrs = (s.index[-1]-s.index[0]).days/365.25
    valid = s.notna().sum()
    per_yr = (flips / (valid/252.0)).replace([np.inf,-np.inf], np.nan)
    print(f"  ({lb},{sk}): median {per_yr.median():.2f} flips/yr/instrument, "
          f"mean {per_yr.mean():.2f}, book-level sum {flips.sum()/yrs:.1f} flips/yr over 46")

print("\nSTATE OCCUPANCY of the trend/chop latent (ER63 book-median)")
lp = np.log(px); dlp = lp.diff(); W=63
ER = ((lp-lp.shift(W)).abs()/dlp.abs().rolling(W).sum().replace(0,np.nan))
er = ER.median(axis=1).loc[sub]
q = er.expanding(756).rank(pct=True)
for thr,name in ((0.5,"below expanding median = CHOP"),(0.33,"below expanding 33rd pct"),(0.25,"below expanding 25th pct")):
    st = (q < thr)
    v = st[q.notna()]
    print(f"  {name}: {v.mean()*100:.1f}% of {len(v)} sessions; "
          f"transitions/yr {(v.astype(int).diff().fillna(0)!=0).sum()/((v.index[-1]-v.index[0]).days/365.25):.2f}")

print("\nPOWER — MDE of a paired Sharpe difference vs sample length and leg correlation")
import sys; sys.path.insert(0, str(ROOT))
from regime_lab.analysis.power import minimum_detectable_sharpe_difference
rng = np.random.default_rng(7)
for T_years in (23.2, 20.0, 11.6):
    T = int(T_years*252)
    for rho in (0.98, 0.95, 0.90, 0.80):
        # two legs of a 10%-vol book sharing a common factor at correlation rho
        common = rng.standard_normal(T); ia = rng.standard_normal(T); ib = rng.standard_normal(T)
        a = (np.sqrt(rho)*common + np.sqrt(1-rho)*ia) * 0.10/np.sqrt(252)
        b = (np.sqrt(rho)*common + np.sqrt(1-rho)*ib) * 0.10/np.sqrt(252)
        r = minimum_detectable_sharpe_difference(a, b, mean_block=126, draws=600, seed=3)
        print(f"  T={T_years:>4} yr ({T} sess), leg corr {rho:.2f}: SE {r.se:.3f}  MDE {r.mde:.3f}")
