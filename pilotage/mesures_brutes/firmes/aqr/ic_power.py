"""Power of the conditional information coefficient, the primary statistic.

A selection hypothesis is a statement about conditional ICs, which live on a panel
of N assets x T dates, not on a portfolio Sharpe that lives on T alone. This file
sizes that channel. It reads no return: N and T are counted off the panels, the
rest is closed form.
"""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import numpy as np, pandas as pd
from scipy import stats

z80 = stats.norm.ppf(0.80)
def zab(n_tests, alpha=0.05):
    a1 = 1 - (1 - alpha) ** (1 / n_tests)
    return stats.norm.ppf(1 - a1 / 2) + z80

raw = pd.read_parquet(f"{_REPO}/data/raw/panels/industry_49.parquet")
cal = pd.DatetimeIndex(sorted(raw.period.unique()))
N = raw.series_id.nunique()
months_1990 = len(pd.Series(1, index=cal).resample("ME").size())
print(f"panel: N = {N} industries, {len(cal)} sessions, {months_1990} months, "
      f"{cal.min().date()} -> {cal.max().date()}")
months_1971 = int(round((pd.Timestamp('2026-07-31') - pd.Timestamp('1971-04-08')).days / 365.25 * 12))
print(f"extended to NFCI's start 1971-04-08: {months_1971} months")

se_ic = 1 / np.sqrt(N - 1)            # per-date SE of a cross-sectional rank IC, N assets
print(f"\nper-month SE of one cross-sectional IC with N={N}: {se_ic:.4f}")

for n_tests in (1, 5):
    z = zab(n_tests)
    print(f"\nMDE on an IC DIFFERENCE between two states, n_tests={n_tests}, z+z_beta={z:.4f}")
    for label, T, share in [("1990-2026, balanced states", months_1990, 0.50),
                            ("1990-2026, 30/70 split", months_1990, 0.30),
                            ("1971-2026, balanced states", months_1971, 0.50),
                            ("1971-2026, 30/70 split", months_1971, 0.30)]:
        n1, n0 = T * share, T * (1 - share)
        se = se_ic * np.sqrt(1 / n1 + 1 / n0)
        # a HAC inflation for residual month-to-month dependence in the IC series
        for hac in (1.0, 1.3):
            print(f"  {label:30s} T={T:4d}  HACx{hac:.1f}  SE={se*hac:.4f}  MDE={z*se*hac:.4f}")

print("\nSIGN TEST over complete state episodes (the secondary, episodic criterion)")
for n_ep, p1 in [(44, 0.65), (44, 0.70), (67, 0.65), (67, 0.70)]:
    z = zab(5)
    se0 = np.sqrt(0.25 / n_ep)
    detectable = 0.5 + z * se0
    print(f"  n_episodes={n_ep:3d}: smallest resolvable win rate = {detectable:.3f} "
          f"(target {p1:.2f} -> {'POWERED' if p1 >= detectable else 'UNDERPOWERED'})")
