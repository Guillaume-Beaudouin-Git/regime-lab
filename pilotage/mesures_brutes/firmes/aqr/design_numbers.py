"""Every figure quoted in PLAN.md and PRESPEC_AQR.md that is not read off a file."""
import numpy as np
from scipy import stats

def lo_mde(years, z_alpha_beta):
    """Smallest Sharpe resolvable against zero, Lo (2002) standard error."""
    k = z_alpha_beta / np.sqrt(years)
    # S = k * sqrt(1 + S^2/2)  ->  S^2 (1 - k^2/2) = k^2
    return np.sqrt(k**2 / (1 - k**2 / 2))

z80 = stats.norm.ppf(0.80)
print("CALIBRATION against the programme's published reference")
for y, ref in [(23.2, 0.639), (19.9, 0.70)]:
    z = stats.norm.ppf(1 - 0.05/2) + z80
    print(f"  {y} years, alpha 0.05, power 0.80 -> {lo_mde(y, z):.3f}   (programme quotes {ref})")

print("\nSIDAK over the declared tree")
for n in (1, 4, 5, 6):
    a1 = 1 - 0.95 ** (1/n)
    z = stats.norm.ppf(1 - a1/2) + z80
    print(f"  n_tests={n}  alpha_1={a1:.6f}  z+z_beta={z:.4f}")

N = 5
a1 = 1 - 0.95 ** (1/N)
zN = stats.norm.ppf(1 - a1/2) + z80
z1 = stats.norm.ppf(1 - 0.05/2) + z80
print(f"\nSMALLEST RESOLVABLE STANDALONE SHARPE of the timing overlay (n_tests={N})")
for label, y in [("1995-01 -> 2026-07, stored panels, 60m formation", 31.58),
                 ("1990-01 -> 2026-07, stored panels", 36.57),
                 ("1971-04 -> 2026-07, panels extended to NFCI's start", 55.33)]:
    print(f"  {label:52s}  unadjusted {lo_mde(y, z1):.3f}   Sidak-adjusted {lo_mde(y, zN):.3f}")

print("\nCOST: level at which the conditional branch dies")
# w_k,t = 1/3 + delta * s_k * z_t, sum s_k = 0, sum|s_k| = 2, delta = 0.25
# measured tilt turnover of the NFCI 13w-change state: 1.84 units of |dw| per year
for delta, turn in [(0.25, 1.84), (0.50, 1.84)]:
    gross = delta * 2 * turn
    for mde_target in (0.112, 0.177):
        c = mde_target * 0.10 / gross
        print(f"  delta={delta:.2f} -> incremental gross traded {gross:.2f}/yr; "
              f"equals an MDE of {mde_target:.3f} at a round trip of {100*c:.2f} %")
print("  equity round trip assumed by the programme: 0.05 % to 0.10 %")
for delta, turn in [(0.25, 1.84)]:
    gross = delta * 2 * turn
    for c in (0.0005, 0.0010, 0.0020):
        print(f"  delta={delta:.2f}, cost {100*c:.2f} % RT -> drag {100*gross*c:.3f} %/yr "
              f"= {gross*c/0.10:.4f} of Sharpe at a 10 % vol target")

print("\nEPISODE COUNT, the quantity that actually governs the power")
for label, per_year, years in [("A' sparse jump (the refuted object)", 0.532, 24.44),
                               ("NFCI 13-week change", 2.42, 36.3),
                               ("NFCI 13-week change, extended to 1971", 2.42, 55.3),
                               ("NFCI level", 1.27, 36.6),
                               ("value spread, +/-0.5 z band", 0.12, 36.0)]:
    n = per_year * years
    print(f"  {label:42s} {per_year:5.2f}/yr x {years:5.1f} y = {n:5.1f} transitions, "
          f"~{n/2:5.1f} complete episodes")
