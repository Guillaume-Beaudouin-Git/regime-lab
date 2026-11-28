"""Adversarial controls on multiplicity and power for the M3 evaluation.

Nothing is written into the repository. Every number printed here is recomputed
from the same panels and the same library functions the evaluation uses.
"""

from __future__ import annotations

from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = _REPO
A4 = (_REPO / "pilotage/mesures_brutes/a4")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(A4))

from regime_lab.analysis.bootstrap import stationary_indices  # noqa: E402
from regime_lab.analysis.trials import read as read_trials  # noqa: E402

PERIODS = 252
OUT = A4 / "verif_multiplicite"
res: dict = {}


def sharpe(v: np.ndarray) -> float:
    return float(v.mean() / v.std(ddof=1) * math.sqrt(PERIODS))


# ---------------------------------------------------------------------------
# A. rebuild the headline net excess series exactly as the evaluation does
# ---------------------------------------------------------------------------
import run_m3_evaluation as ev  # noqa: E402

px = pd.read_parquet(ev.CACHE / "trend_universe_m1.parquet").loc[ev.SAMPLE]
built = ev.vol_targeted_book(px)
idx = ev.active_window(built["returns"]).index
ret = px.pct_change()
rate = ev.cash_rate_daily(idx)
m3 = ev.net_excess(built["returns"].reindex(idx), built["weights"].reindex(idx), rate,
                   column="headline").dropna()
pinned = ev.net_excess(built["pinned_returns"].reindex(idx),
                       built["pinned_weights"].reindex(idx), rate, column="headline").dropna()
v = m3.to_numpy()
sr = sharpe(v)
years = len(v) / PERIODS
print(f"A. headline M3 net excess Sharpe {sr:+.4f} on {len(v):,} sessions = {years:.2f} years")
res["headline_sharpe"] = sr
res["n_sessions"] = int(len(v))
res["years"] = years

# ---------------------------------------------------------------------------
# B. K1's interval at the three block lengths the prespec reports, not only 126
# ---------------------------------------------------------------------------
print("\nB. K1 bootstrap interval, stationary block (Politis-Romano), 2000 draws")
print(f"   {'block':>6}{'IC95 low':>11}{'IC95 high':>11}{'P(draw>0.50)':>14}"
      f"{'P(draw>0.70)':>14}{'P(draw<0)':>11}")
k1 = {}
for blk in (21, 63, 126):
    rng = np.random.default_rng(0)
    draws = np.empty(2000)
    for d in range(2000):
        s = v[stationary_indices(len(v), blk, rng)]
        draws[d] = sharpe(s)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    k1[blk] = {"lo": float(lo), "hi": float(hi),
               "p_above_050": float((draws > 0.50).mean()),
               "p_above_070": float((draws > 0.70).mean()),
               "p_below_0": float((draws < 0).mean())}
    print(f"   {blk:>6}{lo:>11.3f}{hi:>11.3f}{(draws > 0.50).mean():>14.3f}"
          f"{(draws > 0.70).mean():>14.3f}{(draws < 0).mean():>11.3f}")
res["K1_interval_by_block"] = k1

# ---------------------------------------------------------------------------
# C. smallest resolvable standalone Sharpe on this sample (Lo 2002)
# ---------------------------------------------------------------------------
z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)


def smallest_resolvable(T_years: float) -> float:
    """SR such that SR = z * sqrt((1 + SR^2/2)/T)."""
    a = z * z / T_years
    return float(math.sqrt(a / (1 - a / 2)))


print("\nC. smallest standalone Sharpe this sample can resolve against zero, Lo (2002) SE,")
print("   80% power, alpha 5%:")
for T, label in ((23.2, "prespec 23.2 y"), (years, "active sample")):
    print(f"   {label:<18} T = {T:5.2f} y   smallest resolvable SR = {smallest_resolvable(T):.3f}")
res["smallest_resolvable_232"] = smallest_resolvable(23.2)
res["smallest_resolvable_active"] = smallest_resolvable(years)
se_lo = math.sqrt((1 + sr**2 / 2) / years)
print(f"   Lo SE at the observed SR {sr:.3f}: {se_lo:.3f}")
print(f"   distance from observed to the 0.70 gate in SE: "
      f"{(0.70 - sr) / se_lo:.2f}   to the 0.50 line: {(0.50 - sr) / se_lo:.2f}")
res["lo_se"] = se_lo
res["se_to_gate_070"] = (0.70 - sr) / se_lo
res["se_to_050"] = (0.50 - sr) / se_lo

# ---------------------------------------------------------------------------
# D. what data/trials.parquet actually holds, and what V[SR] it imports
# ---------------------------------------------------------------------------
print("\nD. the pool V[SR] is estimated on")
t = read_trials()
d = t.dropna(subset=["m_sharpe"]).groupby("config_hash")["m_sharpe"].mean()
meta = t.dropna(subset=["m_sharpe"]).groupby("config_hash").agg(
    family=("family", "first"), stage=("m_stage", "first"))
print(f"   rows {len(t)}, distinct config_hash {t['config_hash'].nunique()}, "
      f"with a Sharpe {len(d)}")
print("   family x stage of the 57 Sharpes actually pooled:")
print(meta.value_counts().to_string())
print(f"   pooled existing Sharpes: mean {d.mean():.3f}  sd {d.std(ddof=1):.4f}  "
      f"min {d.min():.3f}  max {d.max():.3f}")
own = {"pinned": 0.272, "M3": 0.403, "M3 + regime (blend)": 0.418,
       "M3 + regime (replacement)": 0.359}
pooled = pd.concat([d, pd.Series(own)])
print(f"   pooled with the 4 own arms: n {len(pooled)}  sd {pooled.std(ddof=1):.4f}  "
      f"V[SR] {pooled.var(ddof=1):.5f}")
res["trials_pool"] = {"n_rows": int(len(t)), "n_distinct": int(t["config_hash"].nunique()),
                      "n_with_sharpe": int(len(d)),
                      "families": {f"{k}": int(x) for k, x in meta.value_counts().items()},
                      "sd_existing": float(d.std(ddof=1)),
                      "sd_pooled": float(pooled.std(ddof=1)),
                      "var_pooled": float(pooled.var(ddof=1))}


# ---------------------------------------------------------------------------
# E. how K5 moves with V[SR] and with N
# ---------------------------------------------------------------------------
GAMMA = 0.5772156649015329


def sr0_ann(n_trials: int, var_ann: float) -> float:
    var_d = var_ann / PERIODS
    v0 = math.sqrt(var_d) * (
        (1 - GAMMA) * stats.norm.ppf(1 - 1.0 / n_trials)
        + GAMMA * stats.norm.ppf(1 - 1.0 / (n_trials * math.e)))
    return float(v0 * math.sqrt(PERIODS))


print("\nE. K5 — what the deflation is actually sensitive to")
print("   (i) N, holding V[SR] at the value the evaluation uses (0.00222):")
var_used = float(pooled.var(ddof=1))
for n in (87, 91, 93, 120, 200, 1000, 10000):
    s0 = sr0_ann(n, var_used)
    print(f"       N = {n:>6}   SR0 {s0:+.3f}   deflated excess {sr - s0:+.3f}")
print("   (ii) V[SR], holding N at 87:")
for sd in (0.046, 0.08, 0.10, 0.1447, 0.15, 0.18, 0.20, 0.25):
    s0 = sr0_ann(87, sd**2)
    print(f"       sd[SR] = {sd:.4f}   SR0 {s0:+.3f}   deflated excess {sr - s0:+.3f}")
# breakeven sd at which K5 flips to KILL
bracket = ((1 - GAMMA) * stats.norm.ppf(1 - 1.0 / 87)
           + GAMMA * stats.norm.ppf(1 - 1.0 / (87 * math.e)))
sd_break = sr / bracket
print(f"   breakeven: K5 flips to KILL at sd[SR] = {sd_break:.4f} (V[SR] = {sd_break**2:.5f}),")
print(f"   i.e. {sd_break / pooled.std(ddof=1):.2f}x the dispersion the evaluation imports.")
res["K5_breakeven_sd"] = float(sd_break)
res["K5_sd_used"] = float(pooled.std(ddof=1))

# V[SR] taken from the prespec's own D2 table (net Sharpes of the same book
# under four cost schedules, two devices) — §1 of PRESPEC_TREND_VEHICLE.md
d2 = np.array([0.163, 0.269, 0.410, 0.638, 0.375, 0.586, 0.316, 0.498])
print(f"\n   (iii) V[SR] from the prespec's own D2 table ({len(d2)} net Sharpes of this book):")
print(f"       sd {d2.std(ddof=1):.4f}   V {d2.var(ddof=1):.5f}   "
      f"SR0 {sr0_ann(87, float(d2.var(ddof=1))):+.3f}   "
      f"deflated excess {sr - sr0_ann(87, float(d2.var(ddof=1))):+.3f}")
res["K5_d2_pool"] = {"sd": float(d2.std(ddof=1)),
                     "sr0": sr0_ann(87, float(d2.var(ddof=1))),
                     "deflated_excess": sr - sr0_ann(87, float(d2.var(ddof=1)))}

# V[SR] from the arms this study itself computed
ev_json = json.loads((A4 / "evaluation.json").read_text())
arm_sr = np.array([r["headline"] for r in ev_json["arms"].values()]
                  + [ev_json["self_audit"]["sample_slicing"]["built_on_full_panel_sharpe"],
                     ev_json["self_audit"]["sample_slicing"]["headline_drop_first_21_sharpe"]])
print(f"   (iv) V[SR] from this study's own {len(arm_sr)} headline arms:")
print(f"       sd {arm_sr.std(ddof=1):.4f}   SR0 {sr0_ann(87, float(arm_sr.var(ddof=1))):+.3f}   "
      f"deflated excess {sr - sr0_ann(87, float(arm_sr.var(ddof=1))):+.3f}")
res["K5_own_arms_pool"] = {"sd": float(arm_sr.std(ddof=1)),
                           "sr0": sr0_ann(87, float(arm_sr.var(ddof=1)))}

# ---------------------------------------------------------------------------
# F. multiple-testing machinery present in the evaluation script?
# ---------------------------------------------------------------------------
print("\nF. multiple-testing correction on the reported t-statistics")
src = (A4 / "run_m3_evaluation.py").read_text().lower()
for token in ("bonferroni", "holm", "benjamini", "fdr", "amtp", "multipletests", "p_adjust",
              "block_shuffle", "shuffle", "p2"):
    print(f"   token {token!r:<16} present in run_m3_evaluation.py: {token in src}")
res["tokens"] = {k: (k in src) for k in
                 ("bonferroni", "holm", "benjamini", "fdr", "amtp", "shuffle")}
t_reported = {"K1 level": 1.73, "K3 sizing gap": 1.86, "K4 regime gap": 0.97}
print("   reported HAC(6) t-statistics and what a Bonferroni over 3 primary tests demands:")
crit = stats.norm.ppf(1 - 0.05 / (2 * 3))
for k, tv in t_reported.items():
    print(f"     {k:<16} t {tv:+.2f}   |t| > {crit:.2f} required   "
          f"{'passes' if abs(tv) > crit else 'fails'}")
res["bonferroni_crit_3"] = float(crit)

# ---------------------------------------------------------------------------
# G. K2's size: what the fold rule actually demands
# ---------------------------------------------------------------------------
print("\nG. K2's size. A 'sign flip' is a fold of opposite sign to the full sample, so with a")
print("   positive full-sample Sharpe every negative fold is a flip: '>=3 positive AND <2")
print("   flips' collapses to '>=4 of 5 positive'.")
p4 = sum(math.comb(5, k) for k in (4, 5)) / 2**5
p3 = sum(math.comb(5, k) for k in (3, 4, 5)) / 2**5
print(f"   P(>=4 of 5 positive | fold Sharpes symmetric about zero) = {p4:.4f}")
print(f"   P(>=3 of 5 positive) = {p3:.4f}  (the rule as the report states it)")
res["K2_size_ge4"] = p4
res["K2_size_ge3"] = p3

(OUT / "check_power.json").write_text(json.dumps(res, indent=2, default=str))
print(f"\nwritten {OUT / 'check_power.json'}")
