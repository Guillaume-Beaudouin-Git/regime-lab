"""C13 — the regime placebo rotates the ratio on the wrong side of the division."""
from __future__ import annotations
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import importlib.util, json, math, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

REPO = _REPO
sys.path.insert(0, str(REPO)); OUT = Path(__file__).resolve().parent; sys.path.insert(0, str(OUT))
from verif_placebo import placebo, sharpe, arm_sr, arm_series, built, idx, raw, ret, rate, unscaled, PERIODS  # noqa
from regime_lab.config import CACHE  # noqa
from regime_lab.extensions.trend import MAX_LEVERAGE, VOL_TARGET  # noqa
spec = importlib.util.spec_from_file_location("ev", OUT.parent / "run_m3_evaluation.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
warnings.filterwarnings("ignore")
res = {}

states_off = pd.read_parquet(CACHE / "states_offline.parquet")["A' sparse jump"]
mult_blend, ratio = ev.regime_multiplier(unscaled, states_off, mode="blend",
                                         min_history=504, min_bucket=63)
idx_reg = mult_blend.reindex(idx).dropna().index
other = (VOL_TARGET / (unscaled.rolling(63).std() * math.sqrt(PERIODS)).shift(1)).clip(upper=MAX_LEVERAGE)
w_reg = raw.mul(mult_blend, axis=0)
real_reg = arm_sr(w_reg, idx_reg)

print("=" * 78)
print("C13  the identity the regime placebo assumes")
r = ratio.reindex(idx_reg); o = other.reindex(idx_reg); mm = mult_blend.reindex(idx_reg)
print(f"   ratio: median {r.median():.4f}  p05 {r.quantile(.05):.4f}  p95 {r.quantile(.95):.4f}")
print(f"   real multiplier      = clip(V / (sigma63 * ratio))")
print(f"   placebo leverage     = clip(V / sigma63) * rot(ratio)      <-- ratio MULTIPLIES")
print(f"   the two agree only if ratio == 1.")
print(f"   max |clip(V/sigma63)/ratio - real multiplier| = {float((o/r - mm).abs().max()):.3e}"
      f"   (so the cap is inert and the correct placebo path is other / rot(ratio))")
print(f"   max |clip(V/sigma63)*ratio - real multiplier| = {float((o*r - mm).abs().max()):.3e}")
print(f"   corr(o*ratio, real multiplier) = {float(np.corrcoef((o*r).dropna(), mm.reindex((o*r).dropna().index))[0,1]):.4f}")
res["C13_identity"] = {"max_abs_div": float((o/r - mm).abs().max()),
                       "max_abs_mul": float((o*r - mm).abs().max()),
                       "ratio_median": float(r.median()), "ratio_p05": float(r.quantile(.05)),
                       "ratio_p95": float(r.quantile(.95))}

inv_ratio = (1.0 / ratio).rename("inv_ratio")
ks = np.random.default_rng(20260921).integers(1, len(idx_reg), size=400)
print("\n   k = 0 under each convention:")
for lab, path in (("as shipped   (other * rot(ratio))", ratio),
                  ("corrected    (other / rot(ratio))", inv_ratio)):
    d0 = placebo(raw, ret, path, other, rate, idx_reg, [0], first_row_cost=False)
    print(f"     {lab:<36} {d0['sharpe'][0]:+.6f}   delta vs real {d0['sharpe'][0]-real_reg:+.6f}")
    res[f"C13_k0_{'shipped' if path is ratio else 'corrected'}"] = float(d0["sharpe"][0])

print("\n   400 draws under each convention:")
s_reg = arm_series(w_reg, idx_reg)
rm = float(s_reg.mean()*PERIODS); rv = float(s_reg.std(ddof=1)*math.sqrt(PERIODS))
for lab, path in (("as shipped", ratio), ("corrected", inv_ratio)):
    dd = placebo(raw, ret, path, other, rate, idx_reg, ks)
    line = f"     {lab:<12} mean {dd['sharpe'].mean():+.4f} sd {dd['sharpe'].std(ddof=1):.4f} " \
           f"p95 {np.percentile(dd['sharpe'],95):+.4f} real {real_reg:+.4f} " \
           f"pctile(SR) {float((dd['sharpe']<real_reg).mean()):6.1%}"
    print(line)
    print(f"     {'':<12} pctile(mean) {float((dd['mean_ann']<rm).mean()):6.1%}   "
          f"pctile(vol) {float((dd['vol_ann']<rv).mean()):6.1%}")
    res[f"C13_{lab.replace(' ','_')}"] = {
        "mean": float(dd["sharpe"].mean()), "sd": float(dd["sharpe"].std(ddof=1)),
        "pct_sharpe": float((dd["sharpe"] < real_reg).mean()),
        "pct_mean": float((dd["mean_ann"] < rm).mean()),
        "pct_vol": float((dd["vol_ann"] < rv).mean())}

print("\n" + "=" * 78)
print("C14  the same question for M3's own placebo (control: no inversion there)")
d0 = placebo(raw, ret, built["multiplier"], None, rate, idx, [0], first_row_cost=False)
print(f"   k=0 = {d0['sharpe'][0]:+.6f}  vs real {arm_sr(built['weights'], idx):+.6f}  "
      f"delta {d0['sharpe'][0]-arm_sr(built['weights'], idx):+.2e}   -> M3's placebo is exact")

with open(OUT / "verif_part3.json", "w") as f:
    json.dump(res, f, indent=2, default=str)
print("\n   written verif_part3.json")
