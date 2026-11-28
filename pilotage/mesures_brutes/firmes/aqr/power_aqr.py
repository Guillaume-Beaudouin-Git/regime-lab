"""A-priori power, with the repository's own estimator.

Uses regime_lab.analysis.power on SYNTHETIC paired series. No real return of any
book on the AQR angle is read here: the only inputs are a sample length, a block
length and an assumed correlation between the two legs of the paired contrast.
"""
from __future__ import annotations
import numpy as np
from scipy import stats
from regime_lab.analysis.power import minimum_detectable_sharpe_difference

SID = lambda n, a=0.05: 1 - (1 - a) ** (1 / n)

def mde(T, rho, mean_block=63, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    # GARCH-ish volatility clustering so the block bootstrap has something to preserve
    h = np.empty(T); h[0] = 1.0
    e = rng.standard_normal(T)
    for t in range(1, T):
        h[t] = 0.02 + 0.10 * (e[t-1] ** 2) * h[t-1] + 0.88 * h[t-1]
    base = e * np.sqrt(h) * 0.10 / np.sqrt(252)
    idio = rng.standard_normal(T) * np.sqrt(h) * 0.10 / np.sqrt(252)
    a = base
    b = rho * base + np.sqrt(max(1 - rho ** 2, 0.0)) * idio
    return minimum_detectable_sharpe_difference(a, b, mean_block=mean_block, draws=2000,
                                                alpha=alpha, seed=seed)

YEARS = {"23.2 y (programme reference)": 5846, "36.0 y (our sample, 1990-08 -> 2026-07)": 9065,
         "36.6 y (full panels, 1990-01 -> 2026-07)": 9212}

print("MDE on the paired Sharpe difference, mean_block = 63 sessions, alpha = 0.05, power = 0.80")
print(f"{'sample':44s} " + " ".join(f"rho={r:<5.2f}" for r in (0.0, 0.90, 0.95, 0.98, 0.99)))
for label, T in YEARS.items():
    row = [f"{mde(T, r).mde:9.3f}" for r in (0.0, 0.90, 0.95, 0.98, 0.99)]
    print(f"{label:44s} " + " ".join(row))

n_tests = 4
a1 = SID(n_tests)
z_adj = stats.norm.ppf(1 - a1 / 2) + stats.norm.ppf(0.80)
z_raw = stats.norm.ppf(1 - 0.05 / 2) + stats.norm.ppf(0.80)
infl = z_adj / z_raw
print(f"\nSidak over the WHOLE tree: n_tests = {n_tests}, alpha_1 = {a1:.6f}, "
      f"z+z_beta = {z_adj:.4f} against {z_raw:.4f}, MDE inflation = {infl:.4f} (+{100*(infl-1):.1f} %)")

print("\nMDE after the tree-wide Sidak inflation, 36.0 years")
for r in (0.90, 0.95, 0.98, 0.99):
    m = mde(9065, r).mde
    print(f"  rho={r:.2f}  raw {m:.3f}  adjusted {m*infl:.3f}   "
          f"{'POWERED for a +0.15 target' if m*infl <= 0.15 else 'UNDERPOWERED for a +0.15 target'}")

print("\nHow many years to resolve a +0.15 paired increment, by leg correlation")
for r in (0.95, 0.98, 0.99):
    m = mde(9065, r).mde * infl
    need = 36.0 * (m / 0.15) ** 2
    print(f"  rho={r:.2f}  adjusted MDE at 36.0 y = {m:.3f} -> needs {need:.1f} years")
