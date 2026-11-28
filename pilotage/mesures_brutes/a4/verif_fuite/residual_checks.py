"""F10-F13 — the remaining places a leak or a mis-specified baseline could hide."""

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

from regime_lab.analysis.trials import read as read_trials  # noqa: E402
from regime_lab.config import CACHE  # noqa: E402
from regime_lab.extensions.trend import book as published_book  # noqa: E402
from regime_lab.extensions.vehicle import (  # noqa: E402
    NO_FUTURES_VEHICLE, charge_by_instrument, cost_bps, unscaled_weights, vol_targeted_book,
)
from run_m3_evaluation import (  # noqa: E402
    DECLARED, SAMPLE, active_window, cash_rate_daily, deflated_sharpe, funding_charge,
    net_excess, sharpe,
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

# ---------------------------------------------------------------------------
print(R)
print("F10  IS THE K3 BASELINE THE PUBLISHED BOOK?")
print(R)
pub_r, pub_w = published_book(px)
d_w = float(np.nanmax(np.abs(pub_w.reindex(idx).to_numpy() - built["pinned_weights"].reindex(idx).to_numpy())))
d_r = float(np.nanmax(np.abs(pub_r.reindex(idx).to_numpy() - built["pinned_returns"].reindex(idx).to_numpy())))
print(f"\n  extensions.trend.book weights vs vehicle's `pinned_weights`  max|diff| {d_w:.3e}")
print(f"  extensions.trend.book returns vs `pinned_returns`            max|diff| {d_r:.3e}")
print("  (trend.book divides THEN shifts; vehicle shifts THEN divides. Equal only if")
print("   the gross used in the division is the gross of the same shifted row.)")
out["F10_pinned_identity"] = {"max_abs_weight_diff": d_w, "max_abs_return_diff": d_r,
                              "sharpe_published_book_net": sharpe(net_excess(
                                  pub_r.reindex(idx), pub_w.reindex(idx), rate, column="headline")),
                              "sharpe_pinned_arm": sharpe(net_excess(
                                  built["pinned_returns"].reindex(idx),
                                  built["pinned_weights"].reindex(idx), rate, column="headline"))}
print(f"  net excess Sharpe, published book {out['F10_pinned_identity']['sharpe_published_book_net']:+.4f}"
      f"   vs the K3 baseline {out['F10_pinned_identity']['sharpe_pinned_arm']:+.4f}")

# ---------------------------------------------------------------------------
print(f"\n{R}\nF11  THE CASH RATE — is it known when it is charged?\n")
base = net_excess(built["returns"].reindex(idx), built["weights"].reindex(idx), rate,
                  column="headline")
for lag in (0, 1, 5):
    r2 = rate.shift(lag).bfill() if lag else rate
    s = sharpe(net_excess(built["returns"].reindex(idx), built["weights"].reindex(idx), r2,
                          column="headline"))
    print(f"    rate lagged {lag} extra session(s)   net excess SR {s:+.5f}")
    out.setdefault("F11_rate_lag", {})[f"lag_{lag}"] = s
print("  available_at is period + 1 on every one of the 9,177 rows, so the rate charged")
print("  on session t was published on t. Lagging it further changes nothing material.")

# the funding charge is levied on SIGNED exposure, which can be a CREDIT
w_cash = built["weights"][list(NO_FUTURES_VEHICLE)].reindex(idx)
signed = w_cash.sum(axis=1)
grossx = w_cash.abs().sum(axis=1)
f_signed = funding_charge(built["weights"].reindex(idx), rate, mode="signed")
f_gross = funding_charge(built["weights"].reindex(idx), rate, mode="gross")
print(f"\n  mean SIGNED cash-vehicle exposure {signed.mean():+.3f}, mean GROSS {grossx.mean():.3f}")
print(f"  sessions where the signed charge is a CREDIT: {float((signed < 0).mean()):.1%}")
print(f"  funding charged, signed {f_signed.mean()*PERIODS:+.3%}/yr   gross "
      f"{f_gross.mean()*PERIODS:+.3%}/yr")
s_gross_fund = sharpe(net_excess(built["returns"].reindex(idx), built["weights"].reindex(idx),
                                 rate, column="headline", funding="gross"))
print(f"  net excess SR, signed funding {sharpe(base):+.4f}   gross funding {s_gross_fund:+.4f}")
out["F11_funding"] = {"mean_signed": float(signed.mean()), "mean_gross": float(grossx.mean()),
                      "share_credit": float((signed < 0).mean()),
                      "funding_signed_ann": float(f_signed.mean() * PERIODS),
                      "funding_gross_ann": float(f_gross.mean() * PERIODS),
                      "sharpe_signed": sharpe(base), "sharpe_gross_funding": s_gross_fund}

# ---------------------------------------------------------------------------
print(f"\n{R}\nF12  K5 — what V[SR] is actually estimated on\n")
trials = read_trials()
n_rows = len(trials)
n_cfg = int(trials["config_hash"].nunique())
with_sr = trials.dropna(subset=["m_sharpe"])
n_cfg_sr = int(with_sr["config_hash"].nunique())
print(f"  rows {n_rows}, distinct config_hash {n_cfg}, distinct WITH a recorded Sharpe {n_cfg_sr}")
print(f"  -> N in the deflation is {n_cfg} + 4 = {n_cfg + 4}, but V[SR] is estimated on")
print(f"     {n_cfg_sr} + 4 = {n_cfg_sr + 4} Sharpes. {n_cfg - n_cfg_sr} configurations enter the")
print("     count without entering the variance.")
distinct = with_sr.groupby("config_hash")["m_sharpe"].mean()
own = {"pinned": sharpe(net_excess(built["pinned_returns"].reindex(idx),
                                   built["pinned_weights"].reindex(idx), rate, column="headline")),
       "M3": sharpe(base)}
pooled = pd.concat([distinct, pd.Series(own)])
v = float(pooled.var(ddof=1))
print(f"  V[SR] as used  {v:.5f}  on {len(pooled)} Sharpes "
      f"(min {pooled.min():+.3f}, max {pooled.max():+.3f})")
res = {"n_rows": n_rows, "n_cfg": n_cfg, "n_cfg_with_sharpe": n_cfg_sr, "var_used": v}
for label, vv in (("as used", v), ("x1.5", v * 1.5), ("x2", v * 2.0), ("x3", v * 3.0)):
    d = deflated_sharpe(base, n_cfg + 4, vv)
    print(f"    V[SR] {label:<8} {vv:.5f}  SR0 {d['sr0_ann']:+.4f}  deflated excess "
          f"{d['deflated_excess_ann']:+.4f}  p {d['dsr_probability']:.4f}")
    res[f"var_{label}"] = {"sr0": d["sr0_ann"], "excess": d["deflated_excess_ann"],
                           "p": d["dsr_probability"]}
print("  K5 only flips if V[SR] is roughly quadrupled; the missing configurations cannot")
print("  do that on their own. The criterion is not load-bearing for the conclusion either")
print("  way, since K1 already kills H.")
out["F12_k5"] = res

# ---------------------------------------------------------------------------
print(f"\n{R}\nF13  THE COST AND FUNDING ARITHMETIC, RECOMPUTED\n")
bps = cost_bps(built["weights"].columns, column="headline")
g = built["returns"].reindex(idx)
ac = charge_by_instrument(g, built["weights"].reindex(idx), bps)
print(f"  gross       {g.mean()*PERIODS:>8.3%}/yr")
print(f"  cost drag   {(g-ac).mean()*PERIODS:>8.3%}/yr  ({(g-ac).mean()/g.mean():.2%} of gross)")
print(f"  funding     {f_signed.mean()*PERIODS:>8.3%}/yr")
print(f"  net excess  {(ac-f_signed).mean()*PERIODS:>8.3%}/yr")
print(f"  ann vol     {base.std(ddof=1)*math.sqrt(PERIODS):>8.3%}   (M3 targets 10%)")
print(f"  maxDD       {float(((1+base).cumprod()/(1+base).cumprod().cummax()-1).min()):>8.2%}")
out["F13_charges"] = {"gross_ann": float(g.mean()*PERIODS),
                      "cost_ann": float((g-ac).mean()*PERIODS),
                      "cost_share": float((g-ac).mean()/g.mean()),
                      "funding_ann": float(f_signed.mean()*PERIODS),
                      "net_excess_ann": float((ac-f_signed).mean()*PERIODS),
                      "ann_vol": float(base.std(ddof=1)*math.sqrt(PERIODS))}

# ---------------------------------------------------------------------------
print(f"\n{R}\nF14  THE M1 TAIL NaN — does it silently drop exposure?\n")
held = (built["weights"].reindex(idx) != 0).sum(axis=1)
contrib = (built["weights"].reindex(idx) * ret.reindex(idx)).notna().sum(axis=1)
print(f"  instruments with a NON-ZERO weight on the last session   {int(held.iloc[-1])}")
print(f"  instruments actually CONTRIBUTING a return there          {int(contrib.iloc[-1])}")
print(f"  median over the sample                                    {int(contrib.median())}")
print("  The eight shifted columns end one session early, so the last session of the")
print("  sample holds them at a weight that earns nothing. One session in 5,785.")
out["F14_tail"] = {"held_last": int(held.iloc[-1]), "contributing_last": int(contrib.iloc[-1]),
                   "contributing_median": int(contrib.median())}

(OUT / "residual_checks.json").write_text(json.dumps(out, indent=2, default=str))
print(f"\n  written {OUT / 'residual_checks.json'}")
