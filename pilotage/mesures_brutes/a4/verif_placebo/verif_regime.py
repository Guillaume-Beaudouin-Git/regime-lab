"""Part 2 — the regime arm's placebo, and the burn-in contamination of the multiplier."""
from __future__ import annotations
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import importlib.util, json, math, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

REPO = _REPO
sys.path.insert(0, str(REPO))
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
from verif_placebo import (  # noqa: E402
    placebo, sharpe, arm_sr, arm_series, built, idx, raw, ret, rate, unscaled, mult,
    px, PERIODS, R, net_excess,
)
from regime_lab.config import CACHE  # noqa: E402
from regime_lab.extensions.trend import MAX_LEVERAGE, VOL_TARGET  # noqa: E402

spec = importlib.util.spec_from_file_location("ev", OUT.parent / "run_m3_evaluation.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
warnings.filterwarnings("ignore")
res = {}

print("\n" + "=" * 78)
print("C9  the burn-in contamination of the M3 multiplier")
m = mult.reindex(idx)
print(f"   multiplier: median {m.median():.5f}, p95 {m.quantile(.95):.5f}, max {m.max():.5f}")
print(f"   first 5 sessions: {[round(float(v),4) for v in m.iloc[:5]]}")
print(f"   sessions with multiplier > 3x its median: {int((m > 3*m.median()).sum())}, "
      f"all before {m[m > 3*m.median()].index.max():%Y-%m-%d}" if (m > 3*m.median()).any() else "")
pre = unscaled.reindex(px.index)
first_live = idx.min()
n_zero = int((pre.loc[:first_live] == 0).sum())
print(f"   the book-return series used to estimate sigma_63 is identically zero on "
      f"{n_zero} sessions before {first_live:%Y-%m-%d}")
print(f"   so 0.10/sigma_63 is inflated over the first ~63 live sessions; the gross of 43.8")
print(f"   on the opening session is that, not a property of the book.")
res["C9"] = {"mult_median": float(m.median()), "mult_max": float(m.max()),
             "n_gt_3x_median": int((m > 3*m.median()).sum()),
             "zero_book_returns_before_start": n_zero}

print("\n" + "=" * 78)
print("C10  the regime arm")
states_off = pd.read_parquet(CACHE / "states_offline.parquet")["A' sparse jump"]
mult_blend, ratio_blend = ev.regime_multiplier(unscaled, states_off, mode="blend",
                                               min_history=504, min_bucket=63)
idx_reg = mult_blend.reindex(idx).dropna().index
w_reg = raw.mul(mult_blend, axis=0)
real_reg = arm_sr(w_reg, idx_reg)
real_m3_reg = arm_sr(built["weights"], idx_reg)
print(f"   sample {idx_reg.min():%Y-%m-%d}..{idx_reg.max():%Y-%m-%d}, {len(idx_reg)} sessions")
print(f"   M3+regime {real_reg:+.4f}   M3 same dates {real_m3_reg:+.4f}   "
      f"gap {real_reg-real_m3_reg:+.4f}")
s_reg = arm_series(w_reg, idx_reg); s_m3r = arm_series(built["weights"], idx_reg)
print(f"   mean/yr  regime {s_reg.mean()*PERIODS:+.4%}  M3 {s_m3r.mean()*PERIODS:+.4%}  "
      f"ratio {s_reg.mean()/s_m3r.mean():.4f}")
print(f"   vol/yr   regime {s_reg.std(ddof=1)*math.sqrt(PERIODS):.4%}  "
      f"M3 {s_m3r.std(ddof=1)*math.sqrt(PERIODS):.4%}  "
      f"ratio {s_reg.std(ddof=1)/s_m3r.std(ddof=1):.4f}")
print(f"   gross    regime {w_reg.abs().sum(axis=1).reindex(idx_reg).mean():.4f}  "
      f"M3 {built['weights'].abs().sum(axis=1).reindex(idx_reg).mean():.4f}")

other = (VOL_TARGET / (unscaled.rolling(63).std() * math.sqrt(PERIODS)).shift(1)).clip(upper=MAX_LEVERAGE)
ks = np.random.default_rng(20260921).integers(1, len(idx_reg), size=400)
dr = placebo(raw, ret, ratio_blend, other, rate, idx_reg, ks)
d0 = placebo(raw, ret, ratio_blend, other, rate, idx_reg, [0])
print(f"\n   k=0 reproduction of the regime placebo: {d0['sharpe'][0]:+.6f} vs real "
      f"{real_reg:+.6f}, delta {d0['sharpe'][0]-real_reg:+.6f}")
print(f"   (the placebo caps VOL_TARGET/sigma_63 BEFORE multiplying by the ratio; the real")
print(f"    arm caps VOL_TARGET/(sigma_63*ratio) AFTER. Equal only where the cap is inert.)")
rm = float(s_reg.mean()*PERIODS); rv = float(s_reg.std(ddof=1)*math.sqrt(PERIODS))
for key, real_v in (("sharpe", real_reg), ("mean_ann", rm), ("vol_ann", rv)):
    p = float((dr[key] < real_v).mean())
    print(f"   percentile in {key:<9} {p:6.1%}   (placebo mean {dr[key].mean():+.5f}, "
          f"sd {dr[key].std(ddof=1):.5f}, real {real_v:+.5f})")
    res[f"C10_pct_{key}"] = p
print(f"   draws mean gross: min {dr['mean_gross'].min():.4f} max {dr['mean_gross'].max():.4f} "
      f"vs real {w_reg.abs().sum(axis=1).reindex(idx_reg).mean():.4f}")
res["C10"] = {"real_reg": real_reg, "real_m3_same_dates": real_m3_reg,
              "gap": real_reg-real_m3_reg, "k0": float(d0["sharpe"][0]),
              "mean_ratio": float(s_reg.mean()/s_m3r.mean()),
              "vol_ratio": float(s_reg.std(ddof=1)/s_m3r.std(ddof=1))}

print("\n" + "=" * 78)
print("C11  P3 — do the two sides really carry the same gross exposure?")
for name, arm_w, ctl_w, where in (
    ("M3 vs pinned x k", built["weights"], built["pinned_weights"], idx),
    ("regime vs M3 x k", w_reg, built["weights"], idx_reg),
):
    ga = float(arm_w.abs().sum(axis=1).reindex(where).mean())
    gc0 = float(ctl_w.abs().sum(axis=1).reindex(where).mean())
    k = ga / gc0
    wm = ctl_w.reindex(where) * k
    gc = wm.abs().sum(axis=1)
    print(f"   {name:<20} arm mean gross {ga:.4f}   control mean gross {gc.mean():.4f}   "
          f"delta {gc.mean()-ga:+.2e}")
    print(f"   {'':<20} arm median {float(arm_w.abs().sum(axis=1).reindex(where).median()):.4f} "
          f"  control median {gc.median():.4f}   arm sd "
          f"{float(arm_w.abs().sum(axis=1).reindex(where).std()):.4f}  control sd {gc.std():.4f}")
    print(f"   {'':<20} arm SR {arm_sr(arm_w, where):+.4f}   control SR {arm_sr(wm, where):+.4f}   "
          f"control SR unscaled {arm_sr(ctl_w, where):+.4f}")
    res[f"C11_{name}"] = {"arm_gross": ga, "control_gross": float(gc.mean()),
                          "arm_sr": arm_sr(arm_w, where), "control_sr": arm_sr(wm, where)}

print("\n" + "=" * 78)
print("C12  P1 on the sample without the 63-session burn-in, both arms")
for label, w_arm, path, oth, base_idx in (
    ("M3", built["weights"], mult, None, idx),
    ("M3+regime", w_reg, ratio_blend, other, idx_reg),
):
    i2 = base_idx[63:]
    r2 = arm_sr(w_arm, i2)
    kk = np.random.default_rng(20260921).integers(1, len(i2), size=400)
    dd = placebo(raw, ret, path, oth, rate, i2, kk)
    print(f"   {label:<10} real {r2:+.4f}  placebo mean {dd['sharpe'].mean():+.4f} "
          f"sd {dd['sharpe'].std(ddof=1):.4f}  p95 {np.percentile(dd['sharpe'],95):+.4f}  "
          f"pctile {float((dd['sharpe'] < r2).mean()):.1%}")
    res[f"C12_{label}"] = {"real": r2, "pct": float((dd["sharpe"] < r2).mean()),
                           "sd": float(dd["sharpe"].std(ddof=1))}

with open(OUT / "verif_part2.json", "w") as f:
    json.dump(res, f, indent=2, default=str)
print("\n   written verif_part2.json")
