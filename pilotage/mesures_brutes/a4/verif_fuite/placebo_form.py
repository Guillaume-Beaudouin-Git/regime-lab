"""F9 — does the regime placebo rotate the same object the regime arm uses?

F7 found a -0.037 offset between the regime arm as evaluated and the same arm run
through the placebo pipeline at zero rotation, against -0.002 for M3. An offset of
that size, on an effect of +0.014, decides the percentile. This asks where it comes
from, by rebuilding both multipliers explicitly.
"""

from __future__ import annotations

from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = _REPO
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(OUT.parent))

from regime_lab.config import CACHE  # noqa: E402
from regime_lab.extensions.trend import MAX_LEVERAGE, VOL_TARGET  # noqa: E402
from regime_lab.extensions.vehicle import (  # noqa: E402
    NO_FUTURES_VEHICLE, cost_bps, unscaled_weights, vol_targeted_book,
)
from run_m3_evaluation import (  # noqa: E402
    DECLARED, SAMPLE, active_window, cash_rate_daily, net_excess, regime_multiplier,
    rotation_placebo, sharpe,
)

warnings.filterwarnings("ignore")
PERIODS = 252
R = "=" * 78
out: dict = {}

px = pd.read_parquet(CACHE / f"{DECLARED['panel_headline']}.parquet").loc[SAMPLE]
built = vol_targeted_book(px)
idx = active_window(built["returns"]).index
ret = px.pct_change()
rate = cash_rate_daily(idx)
raw = unscaled_weights(px)
unscaled = (raw * ret).sum(axis=1)
states_off = pd.read_parquet(CACHE / "states_offline.parquet")[DECLARED["regime_family"]]
kw = {"min_history": DECLARED["regime_min_history"], "min_bucket": DECLARED["regime_min_bucket"]}
mult_blend, ratio_blend = regime_multiplier(unscaled, states_off, mode="blend", **kw)
idx_reg = mult_blend.reindex(idx).dropna().index

print(R)
print("F9  THE REGIME PLACEBO — is the rotated object the arm's own multiplier?")
print(R)

sigma63 = (unscaled.rolling(63).std() * math.sqrt(PERIODS)).shift(1)
sig63_lev = (VOL_TARGET / sigma63.replace(0.0, np.nan)).clip(upper=MAX_LEVERAGE)   # `other`
arm = mult_blend.reindex(idx_reg)                                                   # the arm's own
placebo_form = (sig63_lev * ratio_blend).reindex(idx_reg)                           # what P1 builds at k=0
inverse_form = (sig63_lev / ratio_blend).reindex(idx_reg)                           # ratio as a DIVISOR

print(f"\n  the arm's multiplier   V / (sigma_63 * ratio)   , clipped at {MAX_LEVERAGE}")
print("  the placebo builds     roll(ratio) * clip(V / sigma_63)")
print("  at k = 0 that is       ratio * clip(V / sigma_63)  -- ratio MULTIPLIES leverage,")
print("  where in the arm a ratio above 1 DIVIDES it. The two are not the same function.\n")

cmp = pd.DataFrame({"arm": arm, "placebo_k0": placebo_form, "inverse": inverse_form}).dropna()
print(f"  {'':<22}{'mean':>10}{'median':>10}{'sd':>10}{'corr w/ arm':>13}")
for c in cmp.columns:
    print(f"  {c:<22}{cmp[c].mean():>10.4f}{cmp[c].median():>10.4f}{cmp[c].std():>10.4f}"
          f"{cmp[c].corr(cmp['arm']):>13.4f}")
d_pl = float((cmp["arm"] - cmp["placebo_k0"]).abs().max())
d_inv = float((cmp["arm"] - cmp["inverse"]).abs().max())
print(f"\n  max|arm - placebo_k0|  {d_pl:.4f}")
print(f"  max|arm - inverse_form| {d_inv:.4f}   <- 0 would mean the placebo has the ratio upside down")
out["multiplier_forms"] = {
    "max_abs_arm_minus_placebo_k0": d_pl, "max_abs_arm_minus_inverse": d_inv,
    "corr_arm_placebo": float(cmp["placebo_k0"].corr(cmp["arm"])),
    "corr_arm_inverse": float(cmp["inverse"].corr(cmp["arm"])),
    "mean_arm": float(cmp["arm"].mean()), "mean_placebo_k0": float(cmp["placebo_k0"].mean()),
}

# where the ratio sits relative to 1 decides the direction of the error
above = float((ratio_blend.reindex(idx_reg) > 1).mean())
print(f"\n  ratio > 1 on {above:.1%} of sessions (turbulent bucket more volatile than pooled)")
print("  On those sessions the arm CUTS leverage and the placebo RAISES it.")
out["share_ratio_above_one"] = above

# does the cap bind on the regime arm, which the frozen K6 figure was not measured on?
uncapped_arm = VOL_TARGET / (sigma63 * ratio_blend).replace(0.0, np.nan)
binds = (uncapped_arm.reindex(idx_reg) > MAX_LEVERAGE)
uncapped_pl = sig63_lev * ratio_blend
binds_pl_pre = (VOL_TARGET / sigma63.replace(0.0, np.nan)).reindex(idx_reg) > MAX_LEVERAGE
print(f"\n  cap binds on the REGIME arm's multiplier on {float(binds.mean()):.2%} of its sessions")
print(f"  cap binds inside the placebo's `other` term on {float(binds_pl_pre.mean()):.2%}")
print(f"  (K6's frozen 0.00% was measured on M3's multiplier, not on this one.)")
out["cap_binding_regime_arm"] = float(binds.mean())
out["cap_binding_placebo_other"] = float(binds_pl_pre.mean())

# ---------------------------------------------------------------------------
# a placebo that rotates the arm's OWN multiplier, which is what §11 asks for
# ---------------------------------------------------------------------------
print(f"\n{R}\n  A P1 that rotates only the ratio, inside the arm's own functional form\n")


def net_from_multiplier(mult: pd.Series, index) -> pd.Series:
    w = raw.reindex(index).mul(mult.reindex(index), axis=0)
    g = (w * ret.reindex(index)).sum(axis=1)
    return net_excess(g, w, rate.reindex(index), column="headline")


real = sharpe(net_from_multiplier(mult_blend, idx_reg))
rng = np.random.default_rng(DECLARED["placebo_seed"])
n = len(idx_reg)
r_vals = ratio_blend.reindex(idx_reg).to_numpy(dtype=float)
s_vals = sigma63.reindex(idx_reg).to_numpy(dtype=float)
draws = np.empty(DECLARED["placebo_draws"])
for i, k in enumerate(rng.integers(1, n, size=DECLARED["placebo_draws"])):
    rot = np.roll(r_vals, int(k))
    mm = pd.Series(np.clip(VOL_TARGET / (s_vals * rot), None, MAX_LEVERAGE), index=idx_reg)
    draws[i] = sharpe(net_from_multiplier(mm, idx_reg))
pct = float((draws < real).mean())
print(f"  {'':<34}{'mean':>9}{'sd':>8}{'p95':>9}{'real':>9}{'pctile':>9}")
print(f"  {'ratio rotated INSIDE V/(sigma*ratio)':<34}{draws.mean():>9.3f}{draws.std(ddof=1):>8.3f}"
      f"{np.percentile(draws, 95):>9.3f}{real:>9.3f}{pct:>8.1%}")

draws_rep = rotation_placebo(
    raw, ret, ratio_blend, sig63_lev, rate, idx_reg,
    draws=DECLARED["placebo_draws"], seed=DECLARED["placebo_seed"],
    column="headline", funding="signed")
print(f"  {'as reported (ratio * clip(V/sigma))':<34}{draws_rep.mean():>9.3f}"
      f"{draws_rep.std(ddof=1):>8.3f}{np.percentile(draws_rep, 95):>9.3f}{real:>9.3f}"
      f"{float((draws_rep < real).mean()):>8.1%}")
out["corrected_regime_placebo"] = {
    "mean": float(draws.mean()), "sd": float(draws.std(ddof=1)),
    "p95": float(np.percentile(draws, 95)), "real": real, "percentile": pct,
    "reported_mean": float(draws_rep.mean()), "reported_percentile": float((draws_rep < real).mean()),
}
print(f"\n  The reported placebo mean is {draws_rep.mean():+.3f}; the one built in the arm's")
print(f"  own form is {draws.mean():+.3f}. The unbiasedness check §11 asks for — 'the placebo")
print(f"  mean lands on the unconditional book' — reads against M3 on the same dates")
print(f"  ({sharpe(net_from_multiplier(built['multiplier'], idx_reg)):+.3f}).")
out["m3_same_dates"] = sharpe(net_from_multiplier(built["multiplier"], idx_reg))

# ---------------------------------------------------------------------------
# does the same defect touch the M3 placebo?
# ---------------------------------------------------------------------------
print(f"\n{R}\n  The M3 placebo rotates the multiplier itself, with `other = None`:\n")
real_m3 = sharpe(net_from_multiplier(built["multiplier"], idx))
rng2 = np.random.default_rng(DECLARED["placebo_seed"])
m_vals = built["multiplier"].reindex(idx).to_numpy(dtype=float)
d2 = np.empty(DECLARED["placebo_draws"])
for i, k in enumerate(rng2.integers(1, len(idx), size=DECLARED["placebo_draws"])):
    d2[i] = sharpe(net_from_multiplier(pd.Series(np.roll(m_vals, int(k)), index=idx), idx))
print(f"  rebuilt through the evaluation's own net_excess: mean {d2.mean():+.3f}, "
      f"sd {d2.std(ddof=1):.3f}, real {real_m3:+.3f}, pctile {float((d2 < real_m3).mean()):.1%}")
dr = rotation_placebo(raw, ret, built["multiplier"], None, rate, idx,
                      draws=DECLARED["placebo_draws"], seed=DECLARED["placebo_seed"],
                      column="headline", funding="signed")
print(f"  as reported (numpy pipeline):                   mean {dr.mean():+.3f}, "
      f"sd {dr.std(ddof=1):.3f}, real {real_m3:+.3f}, pctile {float((dr < real_m3).mean()):.1%}")
out["m3_placebo_rebuilt"] = {"mean": float(d2.mean()), "sd": float(d2.std(ddof=1)),
                            "percentile": float((d2 < real_m3).mean()),
                            "reported_mean": float(dr.mean()),
                            "reported_percentile": float((dr < real_m3).mean())}

(OUT / "placebo_form.json").write_text(json.dumps(out, indent=2, default=str))
print(f"\n  written {OUT / 'placebo_form.json'}")
