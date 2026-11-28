"""Does the study's own resampling decide the two legs of the gate it declares failed,
and what does K5 read under the two readings and the alternative V[SR] pools.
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
OUT = A4 / "verif_multiplicite"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(A4))

from regime_lab.analysis.bootstrap import stationary_indices  # noqa: E402
import run_m3_evaluation as ev  # noqa: E402

PERIODS = 252
res: dict = {}

px = pd.read_parquet(ev.CACHE / "trend_universe_m1.parquet").loc[ev.SAMPLE]
built = ev.vol_targeted_book(px)
idx = ev.active_window(built["returns"]).index
rate = ev.cash_rate_daily(idx)
m3 = ev.net_excess(built["returns"].reindex(idx), built["weights"].reindex(idx), rate,
                   column="headline").dropna()
v = m3.to_numpy()
sr = float(v.mean() / v.std(ddof=1) * math.sqrt(PERIODS))
dd = float(((1 + pd.Series(v)).cumprod() / (1 + pd.Series(v)).cumprod().cummax() - 1).min())
print(f"observed  Sharpe {sr:+.4f}   maxDD {dd:.2%}")

print("\nA. the two RESEARCH_PASS legs under the study's own stationary block bootstrap")
print(f"   {'block':>6}{'P(SR>0.70)':>12}{'P(SR>0.50)':>12}{'P(maxDD>-25%)':>15}"
      f"{'maxDD p2.5':>12}{'maxDD p97.5':>13}")
gate = {}
for blk in (21, 63, 126):
    rng = np.random.default_rng(0)
    srs = np.empty(2000)
    dds = np.empty(2000)
    for d in range(2000):
        s = v[stationary_indices(len(v), blk, rng)]
        srs[d] = s.mean() / s.std(ddof=1) * math.sqrt(PERIODS)
        c = (1 + pd.Series(s)).cumprod()
        dds[d] = (c / c.cummax() - 1).min()
    lo, hi = np.percentile(dds, [2.5, 97.5])
    gate[blk] = {"p_sr_gt_070": float((srs > 0.70).mean()),
                 "p_sr_gt_050": float((srs > 0.50).mean()),
                 "p_dd_gt_m25": float((dds > -0.25).mean()),
                 "dd_ci": [float(lo), float(hi)]}
    print(f"   {blk:>6}{(srs > 0.70).mean():>12.3f}{(srs > 0.50).mean():>12.3f}"
          f"{(dds > -0.25).mean():>15.3f}{lo:>12.1%}{hi:>13.1%}")
res["gate_legs"] = gate

# ---------------------------------------------------------------------------
print("\nB. K5 under the two readings of '§8 DSR <= 0' and four V[SR] pools, N = 87")
GAMMA = 0.5772156649015329


def dsr(returns: np.ndarray, n_trials: int, var_ann: float) -> tuple[float, float]:
    r = returns
    t = len(r)
    sr_d = r.mean() / r.std(ddof=1)
    var_d = var_ann / PERIODS
    sr0_d = math.sqrt(var_d) * ((1 - GAMMA) * stats.norm.ppf(1 - 1.0 / n_trials)
                                + GAMMA * stats.norm.ppf(1 - 1.0 / (n_trials * math.e)))
    sk = float(stats.skew(r))
    ku = float(stats.kurtosis(r, fisher=False))
    den = math.sqrt(max(1e-12, 1 - sk * sr_d + (ku - 1) / 4.0 * sr_d**2))
    z = (sr_d - sr0_d) * math.sqrt(t - 1) / den
    return float((sr_d - sr0_d) * math.sqrt(PERIODS)), float(stats.norm.cdf(z))


pools = {
    "trials.parquet + 4 own (the reading taken)": 0.0022178,
    "prespec §1 D2 (8 net Sharpes of this book)":
        float(np.var([0.163, 0.269, 0.410, 0.638, 0.375, 0.586, 0.316, 0.498], ddof=1)),
    "prespec §1 D1+D2 (13 Sharpes of this book)":
        float(np.var([0.163, 0.269, 0.410, 0.638, 0.375, 0.586, 0.316, 0.498,
                      0.510, 0.261, 0.520, 0.413, 0.145], ddof=1)),
    "the 15 constructions this run built": None,
}
ej = json.loads((A4 / "evaluation.json").read_text())
arms = [r["headline"] for r in ej["arms"].values()]
sa = ej["self_audit"]
run_pool = arms + [sa["sample_slicing"]["built_on_full_panel_sharpe"],
                   sa["sample_slicing"]["headline_drop_first_21_sharpe"],
                   ej["placebos"]["P1"]["P1_M3"]["unconditional_reference"],
                   ej["placebos"]["P3"]["M3 vs constant exposure"]["matched_sharpe"],
                   ej["placebos"]["P3"]["regime vs M3 rescaled"]["matched_sharpe"],
                   sa["lag_integrity"]["same session (FORBIDDEN)"],
                   sa["lag_integrity"]["one extra session"]]
pools["the 15 constructions this run built"] = float(np.var(run_pool, ddof=1))

print(f"   {'V[SR] pool':<45}{'sd':>8}{'SR-SR0':>9}{'DSR prob':>10}"
      f"{'K5 excess':>11}{'K5 prob>.95':>13}")
k5 = {}
for name, var in pools.items():
    ex, pr = dsr(v, 87, var)
    k5[name] = {"sd": math.sqrt(var), "excess": ex, "prob": pr,
                "verdict_excess": "PASS" if ex > 0 else "KILL",
                "verdict_prob_095": "PASS" if pr > 0.95 else "KILL"}
    print(f"   {name:<45}{math.sqrt(var):>8.4f}{ex:>9.3f}{pr:>10.4f}"
          f"{'PASS' if ex > 0 else 'KILL':>11}{'PASS' if pr > 0.95 else 'KILL':>13}")
res["K5_readings"] = k5

print("\nC. the trial count under §12's own letter")
for n, label in ((87, "reported headline"), (90, "+ truncated defective, §3-faithful, drop21"),
                 (91, "reported conservative")):
    ex, pr = dsr(v, n, 0.0022178)
    print(f"   N = {n:>3} ({label:<42}) SR0 {sr - ex:+.3f}  excess {ex:+.3f}  prob {pr:.4f}")
res["count_sensitivity"] = {n: dsr(v, n, 0.0022178) for n in (87, 90, 91)}

(OUT / "check_gate.json").write_text(json.dumps(res, indent=2, default=str))
print(f"\nwritten {OUT / 'check_gate.json'}")
