"""A-priori power for the tree, and the multiple-testing thresholds. No returns read."""
import numpy as np
from scipy import stats

z80 = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)

def se_sharpe(years, sr=0.50):
    """Lo (2002) standard error of an annualised Sharpe over `years`."""
    return float(np.sqrt((1.0 + sr**2 / 2.0) / years))

def resolvable(years, sr=0.50):
    d = years - z80**2 / 2
    return float("inf") if d <= 0 else float(np.sqrt(z80**2 / d))

print("=== standalone: smallest Sharpe this sample can separate from zero ===")
for name, yrs in [("5-sleeve panel, 2003-12-05 -> 2026-09-10", 23.6),
                  ("6-sleeve with credit, 2007-12-19", 19.4),
                  ("cell (growth+, inflation+) 1675 sessions", 1675/252),
                  ("cell (growth-, inflation+) 1792 sessions", 1792/252),
                  ("cell (growth+, inflation-) 1630 sessions", 1630/252),
                  ("cell (growth-, inflation-)  841 sessions", 841/252)]:
    print(f"  {name:44} {yrs:6.2f} yr -> SR {resolvable(yrs):6.3f}")

print("\n=== paired: two constructions sharing the same sleeves are correlated ===")
print("    MDE = 2.8016 * sqrt(2(1-rho)) * SE_single      (SE at SR=0.50)")
print(f"    {'sample':38} {'SE_single':>10} " + "".join(f"{f'rho={r}':>10}" for r in (0.90,0.95,0.98,0.99)))
for name, yrs in [("full panel 23.6 yr", 23.6),
                  ("one fold of five (4.7 yr)", 23.6/5),
                  ("largest cell (7.1 yr)", 1792/252),
                  ("smallest cell (3.3 yr)", 841/252)]:
    se = se_sharpe(yrs)
    line = f"    {name:38} {se:10.4f} "
    for r in (0.90, 0.95, 0.98, 0.99):
        line += f"{z80*np.sqrt(2*(1-r))*se:10.3f}"
    print(line)

print("\n  reference points measured by the programme:")
print("    K3 sizing, paired MDE measured with power.py : 0.246 (gap +0.068 -> UNDERPOWERED)")
print("    K4 regime, own resolution                    : 0.043 (gap +0.014 -> UNDERPOWERED)")

print("\n=== variance statistic instead of a mean statistic ===")
print("    SE of log(sigma_hat) ~ 1/sqrt(2n); a ratio of two cell variances")
for name, n in [("smallest cell, 841 sessions", 841), ("largest cell, 1792 sessions", 1792),
                ("full panel, 5938 sessions", 5938)]:
    se = np.sqrt(1.0 / (2 * n))
    # block correction: quarters are the independent unit
    n_eff = n / 63.0
    se_b = np.sqrt(1.0 / (2 * n_eff))
    print(f"  {name:32} iid SE {se:7.4f} -> MDE {z80*se:6.3f} | "
          f"blocked at 63d: n_eff {n_eff:5.1f}, SE {se_b:6.4f} -> MDE {z80*se_b:6.3f} (log-ratio)")

print("\n=== multiple testing over the WHOLE tree (Sidak, family alpha 0.05) ===")
for k in (1, 3, 4, 5, 6, 8):
    a = 1 - (1 - 0.05) ** (1.0 / k)
    print(f"  {k:2d} declared tests -> per-test alpha {a:.5f}, two-sided z {stats.norm.ppf(1-a/2):.3f}")

print("\n=== cost arithmetic: when the incremental turnover kills the difference ===")
print("    vehicle.py COST_SCHEDULE headline, round trip, bp:")
print("      equity_index 1.0 | currency 1.0 | fixed_income 1.0 | commodity 1.5 | cash_vehicle 7.5")
print("    the 5-sleeve panel pays cash_vehicle on TIP only (1 of 30), commodity on 13, index on 12, fi on 4")
w = (1*1.0 + 13*1.5 + 12*1.0 + 4*1.0) / 30
print(f"    equal-weight blended round trip                : {w:.3f} bp")
for extra in (2, 4, 8, 16):
    for vol in (0.10,):
        drag = extra * w / 1e4
        print(f"    +{extra:2d} extra round trips/yr -> {drag*100:6.3f}% a year -> "
              f"{drag/vol:6.4f} of Sharpe at a {vol:.0%} vol target")
