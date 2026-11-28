"""How many Sharpe comparisons the evaluation actually looked at, counted by
instrumenting its own primitives, plus the V[SR] pools the deflation could have used.
"""

from __future__ import annotations

from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import io
import json
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from scipy import stats

REPO = _REPO
A4 = (_REPO / "pilotage/mesures_brutes/a4")
OUT = A4 / "verif_multiplicite"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(A4))

import run_m3_evaluation as ev  # noqa: E402

calls = {"sharpe": 0, "hac_t": 0, "mde": 0}
_sharpe, _hac, _mde = ev.sharpe, ev.hac_t, ev.minimum_detectable_sharpe_difference


def c_sharpe(x):
    calls["sharpe"] += 1
    return _sharpe(x)


def c_hac(x, lags=6):
    calls["hac_t"] += 1
    return _hac(x, lags)


def c_mde(*a, **k):
    calls["mde"] += 1
    return _mde(*a, **k)


ev.sharpe, ev.hac_t, ev.minimum_detectable_sharpe_difference = c_sharpe, c_hac, c_mde
ev.OUT = OUT  # never touch the evaluation's own artefacts
buf = io.StringIO()
with redirect_stdout(buf):
    ev.main()

# the placebo loop computes its Sharpes inline, not through ev.sharpe
placebo_sharpes = 2 * ev.DECLARED["placebo_draws"]
print("COUNT OF COMPARISONS ACTUALLY COMPUTED IN ONE RUN OF run_m3_evaluation.py")
print(f"   calls to sharpe()                        {calls['sharpe']:>6}")
print(f"   of which inside the bootstrap loops      "
      f"{0:>6}   (bootstrap draws compute Sharpe inline)")
print(f"   Sharpes computed inside the two placebos {placebo_sharpes:>6}")
print(f"   calls to hac_t()                         {calls['hac_t']:>6}")
print(f"   calls to minimum_detectable_sharpe_diff  {calls['mde']:>6}")
print(f"   bootstrap Sharpe evaluations (K1 CI)     {ev.DECLARED['bootstrap_draws']:>6}")
print(f"   bootstrap paired evaluations (6 MDEs)    "
      f"{calls['mde'] * ev.DECLARED['bootstrap_draws'] * 2:>6}")
print(f"\n   configurations the deflation counts as trials of this study: 4 (N = 87)")
print(f"   configurations the 'conservative' count uses: 8 (N = 91)")
print("   configurations the run actually built and read a Sharpe on:")
built = ["pinned", "M3", "M3 M1-sensitivity", "M3 stored panel", "M3 + regime (blend)",
         "M3 + regime (replacement)", "M3 + regime (online states)",
         "M3 + regime (truncated, defective)", "sec.9(k) signal on the whole panel",
         "sec.9(k) first 21 sessions dropped", "P1 constant-multiplier reference",
         "P3 matched control for M3", "P3 matched control for the regime arm",
         "lag integrity: same-session", "lag integrity: one extra session",
         "pinned x3 (scale-invariance probe)"]
for i, b in enumerate(built, 1):
    print(f"     {i:>2}. {b}")
print(f"   total distinct constructions: {len(built)}")

# ---- V[SR] pools the deflation could have used -----------------------------
GAMMA = 0.5772156649015329
SR = 0.4029


def sr0(n, var):
    vd = var / 252
    return float(math.sqrt(vd) * ((1 - GAMMA) * stats.norm.ppf(1 - 1 / n)
                                  + GAMMA * stats.norm.ppf(1 - 1 / (n * math.e))) * math.sqrt(252))


pools = {
    "trials.parquet + 4 own (what K5 uses)": None,
    "prespec §1 D2, 8 net Sharpes of this book":
        [0.163, 0.269, 0.410, 0.638, 0.375, 0.586, 0.316, 0.498],
    "prespec §1 D1+D2, 13 Sharpes of this book":
        [0.163, 0.269, 0.410, 0.638, 0.375, 0.586, 0.316, 0.498,
         0.510, 0.261, 0.520, 0.413, 0.145],
    "the 16 constructions this run built":
        None,
}
ev_json = json.loads((OUT / "evaluation.json").read_text())
arms = [r["headline"] for r in ev_json["arms"].values()]
sa = ev_json["self_audit"]
run_pool = arms + [sa["sample_slicing"]["built_on_full_panel_sharpe"],
                   sa["sample_slicing"]["headline_drop_first_21_sharpe"],
                   ev_json["placebos"]["P1"]["P1_M3"]["unconditional_reference"],
                   ev_json["placebos"]["P3"]["M3 vs constant exposure"]["matched_sharpe"],
                   ev_json["placebos"]["P3"]["regime vs M3 rescaled"]["matched_sharpe"],
                   sa["lag_integrity"]["same session (FORBIDDEN)"],
                   sa["lag_integrity"]["one extra session"]]
pools["the 16 constructions this run built"] = run_pool
pools["trials.parquet + 4 own (what K5 uses)"] = None

print("\nWHAT V[SR] DECIDES K5")
print(f"   {'pool':<45}{'n':>4}{'sd[SR]':>9}{'SR0':>8}{'SR-SR0':>9}{'K5':>7}")
rows = {}
for name, vals in pools.items():
    if vals is None:
        var = 0.0022178
        n = 61
        sd = math.sqrt(var)
    else:
        a = np.asarray(vals, dtype=float)
        var, n, sd = float(a.var(ddof=1)), len(a), float(a.std(ddof=1))
    s0 = sr0(87, var)
    rows[name] = {"n": n, "sd": sd, "sr0": s0, "excess": SR - s0,
                  "verdict": "PASS" if SR - s0 > 0 else "KILL"}
    print(f"   {name:<45}{n:>4}{sd:>9.4f}{s0:>8.3f}{SR - s0:>9.3f}"
          f"{'PASS' if SR - s0 > 0 else 'KILL':>7}")

(OUT / "check_count.json").write_text(json.dumps(
    {"calls": calls, "placebo_sharpes": placebo_sharpes,
     "constructions": built, "vsr_pools": rows}, indent=2))
print(f"\nwritten {OUT / 'check_count.json'}")
