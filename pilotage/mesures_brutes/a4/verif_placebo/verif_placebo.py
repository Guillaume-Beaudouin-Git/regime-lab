"""Adversarial re-measurement of P1 / P3 and of the exposure question.

Reads only. Writes only inside this directory.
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

from regime_lab.config import CACHE, RAW  # noqa: E402
from regime_lab.extensions.trend import MAX_LEVERAGE, VOL_TARGET  # noqa: E402
from regime_lab.extensions.vehicle import (  # noqa: E402
    NO_FUTURES_VEHICLE, charge_by_instrument, cost_bps, turnover,
    unscaled_weights, vol_targeted_book,
)

warnings.filterwarnings("ignore")
PERIODS = 252
SAMPLE = slice("2003-07-17", "2026-09-10")
R = "-" * 78
res: dict = {}


def sharpe(x) -> float:
    v = np.asarray(pd.Series(x).dropna(), dtype=float)
    s = v.std(ddof=1)
    return float(v.mean() / s * math.sqrt(PERIODS)) if s > 0 else float("nan")


def cash_rate_daily(index):
    raw = pd.read_parquet(RAW / "macro" / "rate_cash_3m.parquet")
    series = (raw.assign(available_at=pd.to_datetime(raw["available_at"]))
              .sort_values("available_at").drop_duplicates("available_at", keep="last")
              .set_index("available_at")["value"])
    return (series.reindex(series.index.union(index)).ffill().reindex(index) / 100.0) / PERIODS


def funding_charge(weights, rate, *, mode="signed"):
    cash = [c for c in weights.columns if c in NO_FUTURES_VEHICLE]
    expo = weights[cash].sum(axis=1) if mode == "signed" else weights[cash].abs().sum(axis=1)
    return expo * rate.reindex(weights.index)


def net_excess(gross_returns, weights, rate, *, column="headline", all_cash=False, funding="signed"):
    bps = cost_bps(weights.columns, column=column, all_cash=all_cash)
    after = charge_by_instrument(gross_returns, weights, bps)
    return after - funding_charge(weights, rate, mode=funding)


def active_window(series):
    live = series.dropna()
    return live[live.index >= live.ne(0.0).idxmax()]


# ---------------------------------------------------------------- panels
px = pd.read_parquet(CACHE / "trend_universe_m1.parquet").loc[SAMPLE]
built = vol_targeted_book(px)
idx = active_window(built["returns"]).index
ret = px.pct_change()
rate = cash_rate_daily(idx)
raw = unscaled_weights(px)
unscaled = (raw * ret).sum(axis=1)

print(R)
print(f"panel {px.shape}, active {idx.min():%Y-%m-%d}..{idx.max():%Y-%m-%d}, {len(idx)} sessions")

def arm_sr(w, where, column="headline"):
    w = w.reindex(where)
    g = (w * ret.reindex(where)).sum(axis=1)
    return sharpe(net_excess(g, w, rate.reindex(where), column=column))

def arm_series(w, where, column="headline"):
    w = w.reindex(where)
    g = (w * ret.reindex(where)).sum(axis=1)
    return net_excess(g, w, rate.reindex(where), column=column)

real_m3 = arm_sr(built["weights"], idx)
real_pin = arm_sr(built["pinned_weights"], idx)
mult = built["multiplier"]
gross_m3 = built["weights"].abs().sum(axis=1).reindex(idx)
gross_pin = built["pinned_weights"].abs().sum(axis=1).reindex(idx)
gross_raw = raw.abs().sum(axis=1).reindex(idx)

print(f"M3 net excess SR {real_m3:+.4f}   pinned {real_pin:+.4f}   gap {real_m3-real_pin:+.4f}")
print(f"M3 gross exposure  mean {gross_m3.mean():.3f}  median {gross_m3.median():.3f} "
      f"p95 {gross_m3.quantile(.95):.3f}  max {gross_m3.max():.2f} on {gross_m3.idxmax():%Y-%m-%d}")
print(f"pinned gross       mean {gross_pin.mean():.6f} sd {gross_pin.std():.2e}")
print(f"raw (unpinned, multiplier=1) gross mean {gross_raw.mean():.3f} median {gross_raw.median():.3f}")
res["level"] = {"m3": real_m3, "pinned": real_pin, "gap": real_m3 - real_pin,
                "gross_m3_mean": float(gross_m3.mean()), "gross_m3_median": float(gross_m3.median()),
                "gross_m3_max": float(gross_m3.max()), "gross_m3_max_date": str(gross_m3.idxmax().date()),
                "gross_pinned_mean": float(gross_pin.mean()), "gross_pinned_sd": float(gross_pin.std()),
                "gross_raw_mean": float(gross_raw.mean())}

# ------------------------------------------------- C5 : THE DECIDING TEST
print("\n" + R)
print("C5  constant-exposure books at M3's own gross, several definitions")
rows = {}
for label, w0, target_gross in (
    ("pinned (gross=1) x k -> mean 3.20", built["pinned_weights"], gross_m3.mean()),
    ("pinned (gross=1) x k -> median 3.08", built["pinned_weights"], gross_m3.median()),
    ("raw weights x constant multiplier -> mean gross 3.20", raw, gross_m3.mean()),
    ("raw weights x constant multiplier -> median gross 3.08", raw, gross_m3.median()),
    ("raw x mean(multiplier) (script's r_const)", raw, None),
):
    g0 = w0.abs().sum(axis=1).reindex(idx)
    k = float(mult.reindex(idx).mean()) if target_gross is None else target_gross / float(g0.mean())
    w = w0.reindex(idx) * k
    s = arm_sr(w, idx)
    gg = w.abs().sum(axis=1)
    rows[label] = {"k": k, "sharpe": s, "mean_gross": float(gg.mean()),
                   "median_gross": float(gg.median()), "sd_gross": float(gg.std())}
    print(f"   {label:<52} k={k:8.4f}  SR {s:+.4f}  mean gross {gg.mean():6.3f} "
          f"median {gg.median():6.3f} sd {gg.std():6.3f}")
res["C5_constant_exposure"] = rows
print(f"\n   decomposition of the +{real_m3-real_pin:.3f} K3 gap:")
s_rawconst = rows["raw x mean(multiplier) (script's r_const)"]["sharpe"]
print(f"     pinned {real_pin:+.4f}  ->  raw at CONSTANT leverage {s_rawconst:+.4f}   "
      f"(+{s_rawconst-real_pin:.4f} : de-pinning alone, no vol targeting)")
print(f"     raw at constant {s_rawconst:+.4f}  ->  M3 {real_m3:+.4f}   "
      f"(+{real_m3-s_rawconst:.4f} : the time variation of the leverage, i.e. M3 proper)")
res["C5_decomposition"] = {"pinned": real_pin, "raw_constant": s_rawconst, "m3": real_m3,
                           "depinning": s_rawconst - real_pin, "vol_targeting": real_m3 - s_rawconst}

# scale invariance, own measurement
inv = []
for c in (0.5, 3.0, 3.2, 17.0):
    inv.append(abs(arm_sr(built["pinned_weights"] * c, idx) - real_pin))
    inv.append(abs(arm_sr(built["weights"] * c, idx) - real_m3))
print(f"\n   scale-invariance residual, max over 8 rescalings: {max(inv):.3e}")
res["C5_scale_invariance_max_residual"] = float(max(inv))

# ------------------------------------------------- placebo, re-implemented
def placebo(raw_df, ret_df, path, other, rate_s, index, ks, *,
            column="headline", funding="signed", first_row_cost=True, charge=True):
    """Same rotation as run_m3_evaluation.rotation_placebo, with diagnostics.

    first_row_cost=True reproduces the script (np.diff prepend=0: the opening
    position is charged). False reproduces charge_by_instrument, which fills the
    first diff with 0 and charges nothing on the first session.
    """
    raw_np = raw_df.reindex(index).to_numpy(dtype=float)
    ret_np = np.nan_to_num(ret_df.reindex(index).to_numpy(dtype=float))
    bps = (cost_bps(raw_df.columns, column=column) / 10_000.0).to_numpy(dtype=float)
    cash_mask = np.array([c in NO_FUTURES_VEHICLE for c in raw_df.columns])
    rate_np = rate_s.reindex(index).to_numpy(dtype=float)
    p = np.nan_to_num(path.reindex(index).to_numpy(dtype=float))
    o = None if other is None else np.nan_to_num(other.reindex(index).to_numpy(dtype=float))
    out = {k: np.empty(len(ks)) for k in
           ("sharpe", "mean_ann", "vol_ann", "mean_gross", "median_gross", "turnover", "cost_ann")}
    for i, k in enumerate(ks):
        m = np.roll(p, int(k))
        if o is not None:
            m = m * o
        w = raw_np * m[:, None]
        gross_r = np.nansum(w * ret_np, axis=1)
        traded = np.abs(np.diff(w, axis=0, prepend=0.0))
        if not first_row_cost:
            traded[0] = 0.0
        cost = traded @ bps
        expo = w[:, cash_mask]
        fund = (expo.sum(axis=1) if funding == "signed" else np.abs(expo).sum(axis=1)) * rate_np
        net = gross_r - (cost + fund if charge else 0.0)
        g = np.abs(w).sum(axis=1)
        out["sharpe"][i] = net.mean() / net.std(ddof=1) * math.sqrt(PERIODS)
        out["mean_ann"][i] = net.mean() * PERIODS
        out["vol_ann"][i] = net.std(ddof=1) * math.sqrt(PERIODS)
        out["mean_gross"][i] = g.mean()
        out["median_gross"][i] = np.median(g)
        out["turnover"][i] = np.abs(np.diff(w, axis=0, prepend=0.0)).sum(axis=1).mean() * PERIODS
        out["cost_ann"][i] = cost.mean() * PERIODS
    return out


SEED = 20260921
DRAWS = 400
rng = np.random.default_rng(SEED)
ks_script = rng.integers(1, len(idx), size=DRAWS)

print("\n" + R)
print("C1  does the placebo at k=0 reproduce the real arm?  (exchangeability)")
for fr, lab in ((True, "script convention (prepend=0, opening charged)"),
                (False, "charge_by_instrument convention (first diff = 0)")):
    d0 = placebo(raw, ret, mult, None, rate, idx, [0], first_row_cost=fr)
    print(f"   k=0, {lab:<48} SR {d0['sharpe'][0]:+.6f}   "
          f"delta vs real {d0['sharpe'][0]-real_m3:+.6f}")
    res[f"C1_k0_{'script' if fr else 'matched'}"] = float(d0["sharpe"][0])
res["C1_real_m3"] = real_m3

print("\n" + R)
print("C2  the 400 draws")
print(f"   unique rotations among {DRAWS} draws: {len(np.unique(ks_script))}")
d = placebo(raw, ret, mult, None, rate, idx, ks_script)
pct_s = float((d["sharpe"] < real_m3).mean())
print(f"   reproduced   mean {d['sharpe'].mean():+.4f}  sd {d['sharpe'].std(ddof=1):.4f}  "
      f"p95 {np.percentile(d['sharpe'],95):+.4f}  real {real_m3:+.4f}  pctile {pct_s:.1%}")
res["C2"] = {"unique_k": int(len(np.unique(ks_script))), "mean": float(d["sharpe"].mean()),
             "sd": float(d["sharpe"].std(ddof=1)), "p95": float(np.percentile(d["sharpe"], 95)),
             "percentile": pct_s}

print("\n" + R)
print("C3  does the rotation preserve the autocorrelation of the leverage path?")
pv = np.nan_to_num(mult.reindex(idx).to_numpy(dtype=float))
def acf(x, lags):
    x = x - x.mean()
    den = (x * x).sum()
    return np.array([float((x[l:] * x[:-l]).sum() / den) for l in lags])
lags = list(range(1, 21))
a0 = acf(pv, lags)
devs = []
for k in ks_script[:50]:
    devs.append(np.abs(acf(np.roll(pv, int(k)), lags) - a0).max())
print(f"   linear sample ACF lags 1..20, max |deviation| over 50 rotations: {max(devs):.4f}")
print(f"   (ACF(1) of the real path = {a0[0]:.4f}; a rotation preserves the CIRCULAR ACF")
print( "    exactly, the linear one only up to the seam)")
print(f"   marginal preserved exactly: sorted values identical for k=1 -> "
      f"{np.array_equal(np.sort(pv), np.sort(np.roll(pv,1)))}")
res["C3"] = {"acf1": float(a0[0]), "max_acf_deviation_lags1_20": float(max(devs))}

print("\n" + R)
print("C4  is every draw really exposure-matched?  (the report says it is)")
print(f"   real arm mean gross                 {gross_m3.mean():.4f}")
print(f"   draws mean gross: min {d['mean_gross'].min():.4f}  p05 {np.percentile(d['mean_gross'],5):.4f}"
      f"  median {np.median(d['mean_gross']):.4f}  p95 {np.percentile(d['mean_gross'],95):.4f}"
      f"  max {d['mean_gross'].max():.4f}")
print(f"   sd across draws {d['mean_gross'].std(ddof=1):.4f}  "
      f"= {d['mean_gross'].std(ddof=1)/gross_m3.mean():.2%} of the real level")
print(f"   share of draws within 1% of the real mean gross: "
      f"{float((np.abs(d['mean_gross']/gross_m3.mean()-1)<0.01).mean()):.1%}")
print(f"   mean multiplier is preserved exactly: {float(np.roll(pv,7).mean()):.6f} vs {pv.mean():.6f}")
res["C4"] = {"real_mean_gross": float(gross_m3.mean()),
             "draw_mean_gross_min": float(d["mean_gross"].min()),
             "draw_mean_gross_max": float(d["mean_gross"].max()),
             "draw_mean_gross_sd": float(d["mean_gross"].std(ddof=1)),
             "share_within_1pct": float((np.abs(d["mean_gross"]/gross_m3.mean()-1) < 0.01).mean())}

print("\n" + R)
print("C6  percentile in SHARPE vs in MEAN vs in VOL  (the split that felled T3)")
real_net_m3 = arm_series(built["weights"], idx)
real_mean_m3 = float(real_net_m3.mean() * PERIODS)
real_vol_m3 = float(real_net_m3.std(ddof=1) * math.sqrt(PERIODS))
print(f"   M3 real: SR {real_m3:+.4f}  mean {real_mean_m3:+.4%}/yr  vol {real_vol_m3:.4%}")
for key, real_v, higher in (("sharpe", real_m3, True), ("mean_ann", real_mean_m3, True),
                            ("vol_ann", real_vol_m3, False)):
    p = float((d[key] < real_v).mean())
    print(f"   percentile in {key:<9} {p:6.1%}   (placebo mean {d[key].mean():+.4f}, "
          f"sd {d[key].std(ddof=1):.4f})")
    res[f"C6_M3_pct_{key}"] = p
print(f"   turnover  real {turnover(built['weights'].reindex(idx)):.2f}/yr, "
      f"placebo mean {d['turnover'].mean():.2f}, cost real vs placebo "
      f"{float((arm_series(built['weights'], idx)*0).sum()):.0f}")

print("\n" + R)
print("C7  where does the placebo's downward bias come from?")
d_gross = placebo(raw, ret, mult, None, rate, idx, ks_script, charge=False)
w_c = raw.reindex(idx) * float(mult.reindex(idx).mean())
g_c = (w_c * ret.reindex(idx)).sum(axis=1)
sr_c_gross = sharpe(g_c)
sr_c_net = sharpe(net_excess(g_c, w_c, rate))
print(f"   constant-leverage book: gross SR {sr_c_gross:+.4f}, net excess SR {sr_c_net:+.4f}")
print(f"   placebo, no cost/funding: mean {d_gross['sharpe'].mean():+.4f}  "
      f"-> bias vs constant book {d_gross['sharpe'].mean()-sr_c_gross:+.4f}")
print(f"   placebo, net:             mean {d['sharpe'].mean():+.4f}  "
      f"-> bias vs constant book {d['sharpe'].mean()-sr_c_net:+.4f}")
print(f"   so of the {d['sharpe'].mean()-sr_c_net:+.4f} bias, "
      f"{d_gross['sharpe'].mean()-sr_c_gross:+.4f} is the variance a random leverage adds and "
      f"{(d['sharpe'].mean()-sr_c_net)-(d_gross['sharpe'].mean()-sr_c_gross):+.4f} is cost/funding.")
print(f"   placebo turnover mean {d['turnover'].mean():.2f}/yr vs real "
      f"{turnover(built['weights'].reindex(idx)):.2f}/yr vs constant-leverage "
      f"{turnover(w_c):.2f}/yr")
res["C7"] = {"const_gross_sr": sr_c_gross, "const_net_sr": sr_c_net,
             "placebo_gross_mean": float(d_gross["sharpe"].mean()),
             "placebo_net_mean": float(d["sharpe"].mean()),
             "turnover_real": float(turnover(built["weights"].reindex(idx))),
             "turnover_placebo_mean": float(d["turnover"].mean()),
             "turnover_const": float(turnover(w_c))}

print("\n" + R)
print("C8  is the percentile stable?  cost convention, seeds, draw count, first session")
d_match = placebo(raw, ret, mult, None, rate, idx, ks_script, first_row_cost=False)
print(f"   consistent cost convention (draws also exempt on the opening): "
      f"pctile {float((d_match['sharpe'] < real_m3).mean()):.1%}")
res["C8_pct_consistent_cost"] = float((d_match["sharpe"] < real_m3).mean())
for s in (1, 7, 12345):
    kk = np.random.default_rng(s).integers(1, len(idx), size=DRAWS)
    dd = placebo(raw, ret, mult, None, rate, idx, kk)
    print(f"   seed {s:<6} 400 draws  mean {dd['sharpe'].mean():+.4f} sd {dd['sharpe'].std(ddof=1):.4f} "
          f"pctile {float((dd['sharpe'] < real_m3).mean()):.1%}")
    res[f"C8_seed_{s}"] = float((dd["sharpe"] < real_m3).mean())
kk = np.random.default_rng(SEED).integers(1, len(idx), size=4000)
d4 = placebo(raw, ret, mult, None, rate, idx, kk)
print(f"   4000 draws           mean {d4['sharpe'].mean():+.4f} sd {d4['sharpe'].std(ddof=1):.4f} "
      f"pctile {float((d4['sharpe'] < real_m3).mean()):.1%}")
res["C8_4000_draws_pct"] = float((d4["sharpe"] < real_m3).mean())
idx2 = idx[1:]
real2 = arm_sr(built["weights"], idx2)
d2 = placebo(raw, ret, mult, None, rate, idx2, ks_script % (len(idx2) - 1) + 1)
print(f"   drop the first session (gross 43.8 artefact): real {real2:+.4f}, "
      f"placebo mean {d2['sharpe'].mean():+.4f} sd {d2['sharpe'].std(ddof=1):.4f} "
      f"pctile {float((d2['sharpe'] < real2).mean()):.1%}")
res["C8_drop_first"] = {"real": real2, "pct": float((d2["sharpe"] < real2).mean())}
idx3 = idx[63:]
real3 = arm_sr(built["weights"], idx3)
d3 = placebo(raw, ret, mult, None, rate, idx3, ks_script % (len(idx3) - 1) + 1)
print(f"   drop the first 63 sessions:                  real {real3:+.4f}, "
      f"placebo mean {d3['sharpe'].mean():+.4f} sd {d3['sharpe'].std(ddof=1):.4f} "
      f"pctile {float((d3['sharpe'] < real3).mean()):.1%}")
res["C8_drop_63"] = {"real": real3, "pct": float((d3["sharpe"] < real3).mean())}

with open(OUT / "verif_part1.json", "w") as f:
    json.dump(res, f, indent=2, default=str)
print("\n   written verif_part1.json")
