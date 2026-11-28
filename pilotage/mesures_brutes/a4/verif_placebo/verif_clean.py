"""C15 — does anything survive on the burn-in-free sample?"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
OUT = Path(__file__).resolve().parent; sys.path.insert(0, str(OUT))
from verif_placebo import (placebo, sharpe, arm_sr, arm_series, built, idx, raw, ret,
                           rate, unscaled, mult, PERIODS)  # noqa
res = {}
i2 = idx[63:]
print("=" * 78)
print(f"C15  burn-in-free sample {i2.min():%Y-%m-%d}..{i2.max():%Y-%m-%d}, {len(i2)} sessions")
g2 = built["weights"].abs().sum(axis=1).reindex(i2)
print(f"   M3 gross: mean {g2.mean():.3f} median {g2.median():.3f} max {g2.max():.2f}")
s_pin = arm_sr(built["pinned_weights"], i2)
k = float(mult.reindex(i2).mean())
s_const = arm_sr(raw * k, i2)
s_m3 = arm_sr(built["weights"], i2)
print(f"   pinned {s_pin:+.4f}  ->  raw at constant leverage {s_const:+.4f} "
      f"(+{s_const-s_pin:.4f})  ->  M3 {s_m3:+.4f} (+{s_m3-s_const:.4f})")
print(f"   K3 gap on this sample: {s_m3-s_pin:+.4f}  (full sample +0.1310)")
res["C15_decomposition"] = {"pinned": s_pin, "raw_const": s_const, "m3": s_m3,
                            "depinning": s_const-s_pin, "timing": s_m3-s_const,
                            "k3_gap": s_m3-s_pin}
ks = np.random.default_rng(20260921).integers(1, len(i2), size=400)
d = placebo(raw, ret, mult, None, rate, i2, ks, first_row_cost=False)
s = arm_series(built["weights"], i2)
rm = float(s.mean()*PERIODS); rv = float(s.std(ddof=1)*math.sqrt(PERIODS))
print(f"   real: SR {s_m3:+.4f} mean {rm:+.4%} vol {rv:.4%}")
for key, rv_ in (("sharpe", s_m3), ("mean_ann", rm), ("vol_ann", rv)):
    p = float((d[key] < rv_).mean())
    print(f"   pctile in {key:<9} {p:6.1%}  (placebo mean {d[key].mean():+.5f} sd {d[key].std(ddof=1):.5f})")
    res[f"C15_pct_{key}"] = p
print(f"   placebo Sharpe mean {d['sharpe'].mean():+.4f} vs constant-leverage book {s_const:+.4f} "
      f"-> bias {d['sharpe'].mean()-s_const:+.4f}")
res["C15_bias"] = float(d["sharpe"].mean() - s_const)
with open(OUT / "verif_part4.json", "w") as f:
    json.dump(res, f, indent=2, default=str)
print("   written verif_part4.json")
