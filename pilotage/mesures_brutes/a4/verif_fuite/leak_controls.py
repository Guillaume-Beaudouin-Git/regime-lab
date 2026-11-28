"""Independent leakage controls on the M3 evaluation. Reads only; writes to scratchpad.

Angle: leakage. A volatility target reads the book's own volatility, and M1 has just
moved eight price series one session earlier. Both are natural entry points.

Every control is a measurement. Nothing here is read off the evaluation report.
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
sys.path.insert(0, str(REPO))
OUT = Path(__file__).resolve().parent
EVAL = OUT.parent

sys.path.insert(0, str(EVAL))

from regime_lab.config import CACHE, RAW  # noqa: E402
from regime_lab.extensions.repair import FX_LATE, realign_fx  # noqa: E402
from regime_lab.extensions.trend import MAX_LEVERAGE, VOL_TARGET  # noqa: E402
from regime_lab.extensions.vehicle import (  # noqa: E402
    NO_FUTURES_VEHICLE,
    cost_bps,
    unscaled_weights,
    vol_targeted_book,
)

from run_m3_evaluation import (  # noqa: E402
    DECLARED,
    SAMPLE,
    active_window,
    cash_rate_daily,
    net_excess,
    regime_multiplier,
    rotation_placebo,
    sharpe,
)

warnings.filterwarnings("ignore")
PERIODS = 252
R = "=" * 78
out: dict = {}


def bitdiff(a: pd.Series | pd.DataFrame, b: pd.Series | pd.DataFrame) -> float:
    """Max absolute difference over the common, aligned support. 0.0 means bit-equal."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    assert x.shape == y.shape, (x.shape, y.shape)
    both_nan = np.isnan(x) & np.isnan(y)
    d = np.where(both_nan, 0.0, np.abs(x - y))
    return float(np.nanmax(d)) if d.size else 0.0


# ---------------------------------------------------------------------------
print(R)
print("LEAKAGE CONTROLS — independent re-measurement")
print(R)

px = pd.read_parquet(CACHE / f"{DECLARED['panel_headline']}.parquet").loc[SAMPLE]
px_stored_full = pd.read_parquet(CACHE / f"{DECLARED['panel_stored']}.parquet")
built = vol_targeted_book(px)
idx = active_window(built["returns"]).index
ret = px.pct_change()
rate = cash_rate_daily(idx)
raw = unscaled_weights(px)
unscaled = (raw * ret).sum(axis=1)

states_off = pd.read_parquet(CACHE / "states_offline.parquet")[DECLARED["regime_family"]]
states_on = pd.read_parquet(CACHE / "states.parquet")[DECLARED["regime_family"]]
kw = {"min_history": DECLARED["regime_min_history"], "min_bucket": DECLARED["regime_min_bucket"]}
mult_blend, ratio_blend = regime_multiplier(unscaled, states_off, mode="blend", **kw)
idx_reg = mult_blend.reindex(idx).dropna().index

print(f"\n  panel {px.shape}, active {len(idx):,} sessions {idx.min():%Y-%m-%d}..{idx.max():%Y-%m-%d}")
print(f"  M3 net excess Sharpe reproduced: "
      f"{sharpe(net_excess(built['returns'].reindex(idx), built['weights'].reindex(idx), rate, column='headline')):+.4f}")


# ---------------------------------------------------------------------------
# F1 — perturb the panel from T, demand bit-equality strictly before T.
# ---------------------------------------------------------------------------
print(f"\n{R}\nF1  PERTURBATION FROM T — nothing before T may move, at the bit\n")
f1 = {}
rng = np.random.default_rng(12345)
for T in ("2009-01-05", "2015-06-15", "2021-03-01", "2026-06-01"):
    Tt = pd.Timestamp(T)
    per = px.copy()
    block = per.loc[Tt:]
    per.loc[Tt:] = block.to_numpy() * (1.0 + rng.normal(0.0, 0.08, block.shape))

    b2 = vol_targeted_book(per)
    ret2 = per.pct_change()
    raw2 = unscaled_weights(per)
    uns2 = (raw2 * ret2).sum(axis=1)
    m2, _ = regime_multiplier(uns2, states_off, mode="blend", **kw)

    before = idx[idx < Tt]
    r_m3_a = net_excess(built["returns"].reindex(before), built["weights"].reindex(before),
                        rate.reindex(before), column="headline")
    r_m3_b = net_excess(b2["returns"].reindex(before), b2["weights"].reindex(before),
                        rate.reindex(before), column="headline")
    wr_a = raw.mul(mult_blend, axis=0)
    wr_b = raw2.mul(m2, axis=0)
    breg = idx_reg[idx_reg < Tt]
    r_rg_a = net_excess((wr_a.reindex(breg) * ret.reindex(breg)).sum(axis=1),
                        wr_a.reindex(breg), rate.reindex(breg), column="headline")
    r_rg_b = net_excess((wr_b.reindex(breg) * ret2.reindex(breg)).sum(axis=1),
                        wr_b.reindex(breg), rate.reindex(breg), column="headline")

    d = {
        "n_before": int(len(before)),
        "d_prices_before": bitdiff(px.loc[before], per.loc[before]),
        "d_raw_weights": bitdiff(raw.reindex(before), raw2.reindex(before)),
        "d_multiplier": bitdiff(built["multiplier"].reindex(before), b2["multiplier"].reindex(before)),
        "d_m3_net": bitdiff(r_m3_a, r_m3_b),
        "d_regime_mult": bitdiff(mult_blend.reindex(breg), m2.reindex(breg)),
        "d_regime_net": bitdiff(r_rg_a, r_rg_b),
        "d_at_T_m3": float(abs(
            net_excess(built["returns"].reindex(idx), built["weights"].reindex(idx), rate,
                       column="headline").get(Tt, np.nan)
            - net_excess(b2["returns"].reindex(idx), b2["weights"].reindex(idx), rate,
                         column="headline").get(Tt, np.nan))),
    }
    f1[T] = d
    print(f"  T={T}  before={d['n_before']:>5,}  raw_w {d['d_raw_weights']:.3e}  "
          f"mult {d['d_multiplier']:.3e}  M3 net {d['d_m3_net']:.3e}  "
          f"regime mult {d['d_regime_mult']:.3e}  regime net {d['d_regime_net']:.3e}")
    print(f"           control: the shock DOES move the return at T itself by {d['d_at_T_m3']:.3e}")
out["F1_perturbation"] = f1

# single future session only, shocked late — catches any full-sample statistic
print("\n  F1b  a shock on ONE session only (2026-09-09), everything before it checked:")
Tt = pd.Timestamp("2026-09-09")
per = px.copy()
per.loc[Tt] = per.loc[Tt] * 1.5
b2 = vol_targeted_book(per)
ret2 = per.pct_change()
raw2 = unscaled_weights(per)
uns2 = (raw2 * ret2).sum(axis=1)
m2, _ = regime_multiplier(uns2, states_off, mode="blend", **kw)
before = idx[idx < Tt]
breg = idx_reg[idx_reg < Tt]
f1b = {
    "n_before": int(len(before)),
    "d_m3_net": bitdiff(
        net_excess(built["returns"].reindex(before), built["weights"].reindex(before),
                   rate.reindex(before), column="headline"),
        net_excess(b2["returns"].reindex(before), b2["weights"].reindex(before),
                   rate.reindex(before), column="headline")),
    "d_regime_mult": bitdiff(mult_blend.reindex(breg), m2.reindex(breg)),
    "d_pinned_net": bitdiff(
        net_excess(built["pinned_returns"].reindex(before), built["pinned_weights"].reindex(before),
                   rate.reindex(before), column="headline"),
        net_excess(b2["pinned_returns"].reindex(before), b2["pinned_weights"].reindex(before),
                   rate.reindex(before), column="headline")),
}
print(f"       M3 net {f1b['d_m3_net']:.3e}   pinned net {f1b['d_pinned_net']:.3e}   "
      f"regime mult {f1b['d_regime_mult']:.3e}   over {f1b['n_before']:,} sessions")
out["F1b_single_session"] = f1b


# ---------------------------------------------------------------------------
# F2 — the portfolio multiplier: is it one session behind its own estimator?
# ---------------------------------------------------------------------------
print(f"\n{R}\nF2  THE PORTFOLIO MULTIPLIER — reconstructed by hand\n")
sig = unscaled.rolling(63).std() * math.sqrt(PERIODS)
hand_t = (VOL_TARGET / sig.replace(0.0, np.nan)).clip(upper=MAX_LEVERAGE).fillna(0.0)  # NO lag
hand_t1 = (VOL_TARGET / sig.replace(0.0, np.nan)).shift(1).clip(upper=MAX_LEVERAGE).fillna(0.0)
m = built["multiplier"]
f2 = {
    "d_vs_unlagged": bitdiff(m.reindex(idx), hand_t.reindex(idx)),
    "d_vs_lagged1": bitdiff(m.reindex(idx), hand_t1.reindex(idx)),
    "corr_mult_abs_same_day_return": float(m.reindex(idx).corr(unscaled.reindex(idx).abs())),
    "corr_mult_abs_prev_day_return": float(m.reindex(idx).corr(unscaled.reindex(idx).abs().shift(1))),
    "corr_mult_abs_next_day_return": float(m.reindex(idx).corr(unscaled.reindex(idx).abs().shift(-1))),
}
print(f"  multiplier vs hand-built with NO lag      max|diff| {f2['d_vs_unlagged']:.3e}")
print(f"  multiplier vs hand-built lagged one day   max|diff| {f2['d_vs_lagged1']:.3e}  <- must be 0")
print(f"  corr(mult_t, |r_t|)   {f2['corr_mult_abs_same_day_return']:+.4f}")
print(f"  corr(mult_t, |r_t-1|) {f2['corr_mult_abs_prev_day_return']:+.4f}  <- the estimator's own last input")
print(f"  corr(mult_t, |r_t+1|) {f2['corr_mult_abs_next_day_return']:+.4f}")
out["F2_multiplier_lag"] = f2

# does the multiplier know today's return better than an honest estimator can?
# regress |r_t| on mult_t and on mult_{t+1}: an anticipating multiplier would
# track |r_t| at least as well as the one formed the day after.
u = unscaled.reindex(idx).abs()
print(f"  corr(mult_t+1, |r_t|) {float(m.reindex(idx).shift(-1).corr(u)):+.4f}  "
      "<- the multiplier that HAS seen r_t; it must track |r_t| more closely than mult_t")
out["F2_multiplier_lag"]["corr_next_mult_abs_same_day"] = float(m.reindex(idx).shift(-1).corr(u))


# ---------------------------------------------------------------------------
# F3 — signal at T-1, trade at T: once, and only once.
# ---------------------------------------------------------------------------
print(f"\n{R}\nF3  SIGNAL LAG — applied exactly once\n")
sgn = np.sign(px.shift(21) / px.shift(252) - 1.0)
scl = (VOL_TARGET / (ret.rolling(63).std() * math.sqrt(PERIODS))).clip(upper=MAX_LEVERAGE)
hand_raw_lag1 = (sgn * scl).shift(1).fillna(0.0)
hand_raw_lag0 = (sgn * scl).fillna(0.0)
hand_raw_lag2 = (sgn * scl).shift(2).fillna(0.0)
f3 = {
    "d_raw_vs_lag0": bitdiff(raw.reindex(idx), hand_raw_lag0.reindex(idx)),
    "d_raw_vs_lag1": bitdiff(raw.reindex(idx), hand_raw_lag1.reindex(idx)),
    "d_raw_vs_lag2": bitdiff(raw.reindex(idx), hand_raw_lag2.reindex(idx)),
}
print(f"  raw weights vs sign*scale, no lag   {f3['d_raw_vs_lag0']:.3e}")
print(f"  raw weights vs sign*scale, lag 1    {f3['d_raw_vs_lag1']:.3e}  <- must be 0")
print(f"  raw weights vs sign*scale, lag 2    {f3['d_raw_vs_lag2']:.3e}")

lag_rows = {}
for s, label in ((-2, "two sessions early (FORBIDDEN)"), (-1, "same session (FORBIDDEN)"),
                 (0, "as built, lagged one"), (1, "one extra session"), (2, "two extra")):
    w = built["weights"].shift(s) if s else built["weights"]
    rr = net_excess((w.reindex(idx) * ret.reindex(idx)).sum(axis=1), w.reindex(idx), rate,
                    column="headline")
    lag_rows[label] = sharpe(rr)
    print(f"    {label:<32} {sharpe(rr):+.3f}")
f3["shift_ladder"] = lag_rows
print("  A causal chain must decay monotonically as the exposure path is delayed and")
print("  gain when advanced. A flat or inverted ladder would mean the lag is cosmetic.")
out["F3_signal_lag"] = f3


# ---------------------------------------------------------------------------
# F4 — the regime state series: which one, and how much hindsight is in it.
# ---------------------------------------------------------------------------
print(f"\n{R}\nF4  THE STATE SERIES — states_offline vs states\n")
common = states_off.dropna().index.intersection(states_on.dropna().index)
diff_mask = states_off.reindex(common) != states_on.reindex(common)
f4 = {
    "n_common": int(len(common)),
    "n_disagree": int(diff_mask.sum()),
    "share_disagree": float(diff_mask.mean()),
}
print(f"  sessions where the two series disagree: {f4['n_disagree']:,} of {f4['n_common']:,} "
      f"({f4['share_disagree']:.2%})")

# how far ahead does the offline relabelling look? base.py assigns a whole block with
# predict_offline, so the horizon is the distance to the end of the refit block.
runs = []
d = diff_mask.to_numpy()
i = 0
while i < len(d):
    if d[i]:
        j = i
        while j + 1 < len(d) and d[j + 1]:
            j += 1
        runs.append(j - i + 1)
        i = j + 1
    else:
        i += 1
f4["disagreement_runs"] = {"n": len(runs), "max_len": int(max(runs)) if runs else 0,
                           "median_len": float(np.median(runs)) if runs else 0.0}
print(f"  disagreement runs: {len(runs)}, median {f4['disagreement_runs']['median_len']:.0f} "
      f"sessions, longest {f4['disagreement_runs']['max_len']} sessions")
print("  base.py: offline = model.predict_offline(train.tail(252) + block), the block")
print("  running to the NEXT REFIT. The hindsight horizon is the block, not 0-13 days.")

mult_on, _ = regime_multiplier(unscaled, states_on, mode="blend", **kw)
w_off = raw.mul(mult_blend, axis=0)
w_on = raw.mul(mult_on, axis=0)
w_m3 = built["weights"]
s_off = sharpe(net_excess((w_off.reindex(idx_reg) * ret.reindex(idx_reg)).sum(axis=1),
                          w_off.reindex(idx_reg), rate.reindex(idx_reg), column="headline"))
s_on = sharpe(net_excess((w_on.reindex(idx_reg) * ret.reindex(idx_reg)).sum(axis=1),
                         w_on.reindex(idx_reg), rate.reindex(idx_reg), column="headline"))
s_m3 = sharpe(net_excess(built["returns"].reindex(idx_reg), w_m3.reindex(idx_reg),
                         rate.reindex(idx_reg), column="headline"))
f4.update({"sharpe_offline_states": s_off, "sharpe_online_states": s_on,
           "sharpe_m3_same_dates": s_m3,
           "hindsight_worth_in_sharpe": s_off - s_on,
           "gap_offline": s_off - s_m3, "gap_online": s_on - s_m3})
print(f"\n  K4 arm on HINDSIGHT states (headline) {s_off:+.4f}   gap {s_off - s_m3:+.4f}")
print(f"  K4 arm on ONLINE   states (causal)    {s_on:+.4f}   gap {s_on - s_m3:+.4f}")
print(f"  what the hindsight is worth            {s_off - s_on:+.4f} of Sharpe")
print("  The headline arm uses the LEAKY series. For a refutation that is a fortiori")
print("  and the direction confirms it: the leak helps, and the arm still fails.")
out["F4_states"] = f4


# ---------------------------------------------------------------------------
# F5 — the state-conditional sigma: estimated on the past only?
# ---------------------------------------------------------------------------
print(f"\n{R}\nF5  STATE-CONDITIONAL SIGMA — past only?\n")
# Rebuild `picked` by hand with an explicit backward loop, no pandas expanding.
s_series = states_off.reindex(unscaled.index).ffill()
u_np = unscaled.to_numpy(dtype=float)
s_np = s_series.to_numpy(dtype=float)
n = len(u_np)
hand_picked = np.full(n, np.nan)
hand_pool = np.full(n, np.nan)
for t in range(n):
    v = s_np[t]
    if not np.isnan(v):
        sel = u_np[: t + 1][(s_np[: t + 1] == v) & ~np.isnan(u_np[: t + 1])]
        if len(sel) >= DECLARED["regime_min_bucket"]:
            hand_picked[t] = sel.std(ddof=1) * math.sqrt(PERIODS)
    pool = u_np[: t + 1][~np.isnan(u_np[: t + 1])]
    if len(pool) >= DECLARED["regime_min_history"]:
        hand_pool[t] = pool.std(ddof=1) * math.sqrt(PERIODS)
hand_ratio = pd.Series(np.where(np.isnan(hand_picked), 1.0, hand_picked / hand_pool),
                       index=unscaled.index)
hand_ratio = hand_ratio.where(pd.Series(hand_pool, index=unscaled.index).notna()).shift(1)
f5 = {"d_ratio_vs_explicit_backward_loop": bitdiff(ratio_blend.reindex(idx_reg),
                                                   hand_ratio.reindex(idx_reg))}
print(f"  regime ratio vs an explicit strictly-backward loop  max|diff| "
      f"{f5['d_ratio_vs_explicit_backward_loop']:.3e}  <- must be 0")
print("  (the loop at t uses u[0..t] and s[0..t] only, then one shift; if the pandas")
print("   expanding version matched a forward-looking loop it would differ here.)")
# and the ratio must not correlate with what comes after it
f5["corr_ratio_abs_same_day"] = float(ratio_blend.reindex(idx_reg).corr(unscaled.reindex(idx_reg).abs()))
f5["corr_ratio_abs_prev_day"] = float(ratio_blend.reindex(idx_reg).corr(unscaled.reindex(idx_reg).abs().shift(1)))
print(f"  corr(ratio_t, |r_t|) {f5['corr_ratio_abs_same_day']:+.4f}   "
      f"corr(ratio_t, |r_t-1|) {f5['corr_ratio_abs_prev_day']:+.4f}")
out["F5_conditional_sigma"] = f5


# ---------------------------------------------------------------------------
# F6 — M1: does anything downstream reintroduce the session the shift removed?
# ---------------------------------------------------------------------------
print(f"\n{R}\nF6  M1 — the shift(-1), and what reads the prices afterwards\n")
stored = px_stored_full.loc[SAMPLE]
recon = realign_fx(px_stored_full, scope="all").loc[SAMPLE]
f6 = {"d_panel_m1_vs_realign_of_stored": bitdiff(px, recon),
      "shifted_columns": [c for c in FX_LATE if c in px.columns]}
print(f"  the committed headline panel vs realign_fx(stored, 'all')  max|diff| "
      f"{f6['d_panel_m1_vs_realign_of_stored']:.3e}")
print(f"  columns actually moved: {len(f6['shifted_columns'])} -> {f6['shifted_columns']}")
untouched = [c for c in px.columns if c not in FX_LATE]
f6["d_untouched_columns"] = bitdiff(px[untouched], stored[untouched])
print(f"  the other {len(untouched)} columns, M1 panel vs stored: {f6['d_untouched_columns']:.3e}")

# an extra session of freshness on the same eight columns: what does it buy?
ladder = {}
for k, label in ((1, "stored, unrepaired (shift 0)"), (0, "M1 as committed (shift -1)"),
                 (-1, "M1 plus ONE MORE session (shift -2)"),
                 (-2, "M1 plus TWO more (shift -3)")):
    p = px.copy()
    if k != 0:
        for c in f6["shifted_columns"]:
            p[c] = p[c].shift(k)
    b = vol_targeted_book(p)
    ii = active_window(b["returns"]).index
    rr = net_excess(b["returns"].reindex(ii), b["weights"].reindex(ii),
                    cash_rate_daily(ii), column="headline")
    ladder[label] = {"sharpe": sharpe(rr), "n": int(len(ii))}
    print(f"    {label:<34} SR {sharpe(rr):+.4f}   n {len(ii):,}")
f6["freshness_ladder"] = ladder
print("  If M1's direction were wrong, one more session of the same shift would keep")
print("  buying Sharpe. Read the slope, not the level.")

# does the shift leave a NaN that silently deletes exposure?
lastrow = px[f6["shifted_columns"]].tail(3)
f6["nan_tail_per_shifted_column"] = {c: int(px[c].tail(1).isna().sum()) for c in f6["shifted_columns"]}
print(f"  last session NaN on each shifted column: {set(f6['nan_tail_per_shifted_column'].values())}")
n_held = (built["weights"].reindex(idx) != 0).sum(axis=1)
f6["held_last_session"] = int(n_held.iloc[-1])
f6["held_median"] = int(n_held.median())
print(f"  instruments held on the last session {f6['held_last_session']} vs median "
      f"{f6['held_median']} — the shift's NaN tail costs exposure, it does not add it")
out["F6_m1"] = f6


# ---------------------------------------------------------------------------
# F7 — the placebo pipeline: does it reproduce the real arm at zero rotation?
# ---------------------------------------------------------------------------
print(f"\n{R}\nF7  PLACEBO FIDELITY — the pipeline at zero rotation\n")


def placebo_at_k(path, other, index, k):
    raw_np = raw.reindex(index).to_numpy(dtype=float)
    ret_np = np.nan_to_num(ret.reindex(index).to_numpy(dtype=float))
    bps = (cost_bps(raw.columns, column="headline") / 10_000.0).to_numpy(dtype=float)
    cash_mask = np.array([c in NO_FUTURES_VEHICLE for c in raw.columns])
    rate_np = cash_rate_daily(index).to_numpy(dtype=float)
    p = np.nan_to_num(path.reindex(index).to_numpy(dtype=float))
    o = None if other is None else np.nan_to_num(other.reindex(index).to_numpy(dtype=float))
    mm = np.roll(p, k)
    if o is not None:
        mm = mm * o
    w = raw_np * mm[:, None]
    g = np.nansum(w * ret_np, axis=1)
    traded = np.abs(np.diff(w, axis=0, prepend=0.0))
    cost = traded @ bps
    expo = w[:, cash_mask]
    fund = expo.sum(axis=1) * rate_np
    net = g - cost - fund
    return float(net.mean() / net.std(ddof=1) * math.sqrt(PERIODS))


real_m3 = sharpe(net_excess(built["returns"].reindex(idx), built["weights"].reindex(idx),
                            rate, column="headline"))
placebo_k0 = placebo_at_k(built["multiplier"], None, idx, 0)
draws = rotation_placebo(raw, ret, built["multiplier"], None, rate, idx,
                         draws=DECLARED["placebo_draws"], seed=DECLARED["placebo_seed"],
                         column="headline", funding="signed")
pct = float((draws < real_m3).mean())
pct_fixed = float((draws < placebo_k0).mean())
f7 = {"real_arm_sharpe": real_m3, "placebo_pipeline_at_k0": placebo_k0,
      "pipeline_offset": placebo_k0 - real_m3,
      "percentile_as_reported": pct, "percentile_like_for_like": pct_fixed}
print(f"  real arm, evaluation pipeline            {real_m3:+.5f}")
print(f"  SAME arm through the PLACEBO pipeline    {placebo_k0:+.5f}")
print(f"  offset introduced by the pipeline        {placebo_k0 - real_m3:+.5f}")
print(f"  percentile as reported (real vs draws)   {pct:.1%}")
print(f"  percentile like-for-like (k0 vs draws)   {pct_fixed:.1%}")
print("  The placebo charges the opening position (np.diff(..., prepend=0.0)); the real")
print("  arm does not (weights.diff() leaves the first row NaN -> 0). One session.")
out["F7_placebo_fidelity"] = f7

# and the regime placebo, same check
sig63 = (VOL_TARGET / (unscaled.rolling(63).std() * math.sqrt(PERIODS)).shift(1)).clip(upper=MAX_LEVERAGE)
real_reg = sharpe(net_excess((w_off.reindex(idx_reg) * ret.reindex(idx_reg)).sum(axis=1),
                             w_off.reindex(idx_reg), rate.reindex(idx_reg), column="headline"))
reg_k0 = placebo_at_k(ratio_blend, sig63, idx_reg, 0)
draws_r = rotation_placebo(raw, ret, ratio_blend, sig63, rate, idx_reg,
                           draws=DECLARED["placebo_draws"], seed=DECLARED["placebo_seed"],
                           column="headline", funding="signed")
f7["regime"] = {"real": real_reg, "pipeline_k0": reg_k0, "offset": reg_k0 - real_reg,
                "percentile_as_reported": float((draws_r < real_reg).mean()),
                "percentile_like_for_like": float((draws_r < reg_k0).mean())}
print(f"\n  regime arm real {real_reg:+.5f}   pipeline at k0 {reg_k0:+.5f}   "
      f"offset {reg_k0 - real_reg:+.5f}")
print(f"  percentile reported {float((draws_r < real_reg).mean()):.1%}   "
      f"like-for-like {float((draws_r < reg_k0).mean()):.1%}")

# is k=0 reachable? rng.integers(1, n) excludes 0 -- but does it include near-zero rotations
# that barely disturb the calendar?
rr = np.random.default_rng(DECLARED["placebo_seed"]).integers(1, len(idx), size=DECLARED["placebo_draws"])
f7["rotation_draws"] = {"min_k": int(rr.min()), "n_under_21": int((np.minimum(rr, len(idx) - rr) < 21).sum()),
                        "n_under_5": int((np.minimum(rr, len(idx) - rr) < 5).sum())}
print(f"  rotation offsets: smallest |k| in the 400 draws "
      f"{int(np.minimum(rr, len(idx) - rr).min())}, draws with |k| < 21: "
      f"{f7['rotation_draws']['n_under_21']}")
out["F7_placebo_fidelity"] = f7


# ---------------------------------------------------------------------------
# F8 — a book that cannot know anything: the destructive test.
# ---------------------------------------------------------------------------
print(f"\n{R}\nF8  DESTRUCTIVE CONTROL — a multiplier built on FUTURE volatility\n")
sig_fwd = (unscaled[::-1].rolling(63).std()[::-1]) * math.sqrt(PERIODS)   # forward 63d vol
m_fwd = (VOL_TARGET / sig_fwd.replace(0.0, np.nan)).clip(upper=MAX_LEVERAGE).fillna(0.0)
w_fwd = raw.mul(m_fwd, axis=0)
r_fwd = net_excess((w_fwd.reindex(idx) * ret.reindex(idx)).sum(axis=1), w_fwd.reindex(idx),
                   rate, column="headline")
f8 = {"forward_looking_multiplier_sharpe": sharpe(r_fwd), "committed_sharpe": real_m3,
      "what_a_leak_would_be_worth": sharpe(r_fwd) - real_m3}
print(f"  multiplier from the NEXT 63 sessions' volatility  {sharpe(r_fwd):+.3f}")
print(f"  the committed, causal multiplier                  {real_m3:+.3f}")
print(f"  what a 63-session leak of this kind is worth      {sharpe(r_fwd) - real_m3:+.3f}")
print("  Scale reference: the headline sits far from what a leak of this shape buys,")
print("  which is the only way to say the absence of a leak means something.")
out["F8_destructive"] = f8


(OUT / "leak_controls.json").write_text(json.dumps(out, indent=2, default=str))
print(f"\n{R}\n  written {OUT / 'leak_controls.json'}\n{R}")
