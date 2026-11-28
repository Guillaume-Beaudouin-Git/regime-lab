import numpy as np
from scipy import stats
z80 = stats.norm.ppf(0.80); N = 49
z5 = stats.norm.ppf(1 - (1 - 0.95 ** (1/5)) / 2) + z80
se_ic = 1 / np.sqrt(N - 1)
for label, T in [("headline 1990-01 -> 2026-07", 439), ("sealed holdout 1971-04 -> 1989-12", 225),
                 ("both windows joined", 664)]:
    se = se_ic * np.sqrt(2 / (T / 2)) * 1.3
    print(f"{label:36s} T={T:4d} months  SE={se:.4f}  MDE(Sidak n=5, HACx1.3) = {z5*se:.4f}")
