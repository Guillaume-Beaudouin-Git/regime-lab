"""Second control: the ALL_CASH column, the 'whole gross financed' claim, the
equity sleeve's missing dividend, the free first session, and what financing the
three unfinanced total-return ETFs does to the open §8(k) reserve.

Reads only. Writes into the scratchpad.
"""

from __future__ import annotations

from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

REPO = _REPO
sys.path.insert(0, str(REPO))
OUT = Path(__file__).resolve().parent

from regime_lab.config import CACHE, RAW  # noqa: E402
from regime_lab.extensions.vehicle import (  # noqa: E402
    NO_FUTURES_VEHICLE,
    cost_bps,
    cost_class,
    unscaled_weights,
    vol_targeted_book,
)

PERIODS = 252
SAMPLE = slice("2003-07-17", "2026-09-10")
UNFUNDED_TR = ["TLT", "IEF", "SHY"]


def sharpe(x) -> float:
    v = np.asarray(pd.Series(x).dropna(), dtype=float)
    s = v.std(ddof=1)
    return float(v.mean() / s * math.sqrt(PERIODS)) if s > 0 else float("nan")


def hac_t(x) -> float:
    v = pd.Series(x).dropna().to_numpy()
    return float(sm.OLS(v, np.ones(len(v))).fit(
        cov_type="HAC", cov_kwds={"maxlags": 6}).tvalues[0])


def max_drawdown(x) -> float:
    c = (1.0 + pd.Series(x).dropna()).cumprod()
    return float((c / c.cummax() - 1.0).min())


def cash_rate_daily(index) -> pd.Series:
    raw = pd.read_parquet(RAW / "macro" / "rate_cash_3m.parquet")
    s = (raw.assign(available_at=pd.to_datetime(raw["available_at"]))
         .sort_values("available_at").drop_duplicates("available_at", keep="last")
         .set_index("available_at")["value"])
    return (s.reindex(s.index.union(index)).ffill().reindex(index) / 100.0) / PERIODS


def active_window(series: pd.Series) -> pd.Series:
    live = series.dropna()
    return live[live.index >= live.ne(0.0).idxmax()]


lines: list[str] = []


def say(t: str = "") -> None:
    print(t)
    lines.append(t)


def net(g, w, rate, *, column="headline", all_cash=False, funded=None, mode="signed"):
    bps = cost_bps(w.columns, column=column, all_cash=all_cash)
    drag = w.diff().abs().fillna(0.0).mul(bps / 10_000.0, axis=1).sum(axis=1)
    cols = [c for c in w.columns if c in (NO_FUTURES_VEHICLE if funded is None else funded)]
    expo = w[cols].sum(axis=1) if mode == "signed" else w[cols].abs().sum(axis=1)
    return g - drag - expo * rate


say("=" * 78)
say("CONTROL 2 — ALL_CASH, 'whole gross financed', dividends, first session")
say("=" * 78)

px = pd.read_parquet(CACHE / "trend_universe_m1.parquet").loc[SAMPLE]
built = vol_targeted_book(px)
idx = active_window(built["returns"]).index
rate = cash_rate_daily(idx)
W3, G3 = built["weights"].reindex(idx), built["returns"].reindex(idx)
WP, GP = built["pinned_weights"].reindex(idx), built["pinned_returns"].reindex(idx)
ALL46 = list(px.columns)

# ---------------------------------------------------------------------------
say("\n" + "-" * 78)
say("C9. The ALL_CASH column is only half literal")
say("-" * 78)
say("   §6's literal reading puts all 46 instruments on a non-futures vehicle.")
say("   The published ALL_CASH column prices all 46 at 7.5 bp but still finances")
say("   only 8 of them: the other 38 stay 'excess by construction', i.e. futures.")
rows = []
for nm, (g, w) in {"M3": (G3, W3), "pinned": (GP, WP)}.items():
    rows.append({
        "arm": nm,
        "ALL_CASH_as_published": sharpe(net(g, w, rate, all_cash=True)),
        "ALL_CASH_all46_financed": sharpe(net(g, w, rate, all_cash=True, funded=ALL46)),
        "headline_all46_financed": sharpe(net(g, w, rate, funded=ALL46)),
    })
say(pd.DataFrame(rows).set_index("arm").to_string(float_format=lambda v: f"{v:12.4f}"))

say("\n" + "-" * 78)
say("C10. What the script calls `funding=gross`, against what DECLARED says it is")
say("-" * 78)
say("   DECLARED: \"The literal alternative - every unit of gross must be financed,")
say("   D1's 0.145 - is reported alongside as `funding=gross`\".")
say("   vehicle.funding_charge(mode='gross') charges weights[the 8].abs(), i.e. the")
say("   gross of EIGHT instruments, never the gross of the book.")
for nm, (g, w) in {"M3": (G3, W3), "pinned": (GP, WP)}.items():
    eight_abs = sharpe(net(g, w, rate, mode="gross"))
    all46_abs = sharpe(net(g, w, rate, funded=ALL46, mode="gross"))
    say(f"   {nm:<8} published funding=gross {eight_abs:+.4f}   "
        f"whole book gross financed {all46_abs:+.4f}")
    say(f"            mean |exposure| of the 8 {float(w[[c for c in w.columns if c in NO_FUTURES_VEHICLE]].abs().sum(axis=1).mean()):.3f}"
        f"   mean |exposure| of the book {float(w.abs().sum(axis=1).mean()):.3f}")

# ---------------------------------------------------------------------------
say("\n" + "-" * 78)
say("C11. The equity sleeve: price indices, so dividends are missing")
say("-" * 78)
sp_p = pd.read_parquet(CACHE / "shu_sp500.parquet")["price"]
sp_tr = pd.read_parquet(CACHE / "shu_sp500_tr.parquet")["total_return"]
common = sp_p.pct_change().dropna().index.intersection(sp_tr.dropna().index)
common = common[(common >= idx.min()) & (common <= idx.max())]
yield_ann = float((sp_tr.reindex(common) - sp_p.pct_change().reindex(common)).mean() * PERIODS)
say(f"   S&P 500 total return minus price return, measured in this repo's own cache")
say(f"   (shu_sp500_tr.parquet vs shu_sp500.parquet), {len(common):,} sessions:")
say(f"     dividend yield  {yield_ann * 100:+.2f} %/yr   vs 3-month cash {float(rate.mean() * PERIODS * 100):.2f} %/yr")
eq = [c for c in px.columns if c.startswith("^")]
say(f"   equity price indices in the book: {len(eq)}")
for nm, w in {"M3": W3, "pinned": WP}.items():
    s_signed = w[eq].sum(axis=1)
    say(f"   {nm:<8} mean SIGNED equity exposure {float(s_signed.mean()):+.4f}, "
        f"mean |exposure| {float(w[eq].abs().sum(axis=1).mean()):.4f} "
        f"({float(w[eq].abs().sum(axis=1).mean() / w.abs().sum(axis=1).mean()):.1%} of gross)")
    say(f"            an index future's excess return adds (q - r): at the S&P's own "
        f"{yield_ann * 100:.2f}% yield that is {float((s_signed * (yield_ann / PERIODS - rate)).mean() * PERIODS * 100):+.3f} %/yr")
say("   The sign is OPPOSITE to the ETF omission: the equity sleeve is understated,")
say("   the bond-ETF sleeve overstated. Neither is modelled; they do not cancel by")
say("   construction, and only the S&P's own yield is measurable inside this repo.")

# ---------------------------------------------------------------------------
say("\n" + "-" * 78)
say("C12. The first session of every arm establishes its position free of charge")
say("-" * 78)
for nm, w in {"M3": W3, "pinned": WP}.items():
    bps = cost_bps(w.columns, column="headline")
    first = float((w.iloc[0].abs() * bps / 10_000.0).sum())
    say(f"   {nm:<8} gross on the first session {float(w.iloc[0].abs().sum()):8.2f}   "
        f"uncharged entry cost {first * 100:.4f}%  "
        f"({first / len(idx) * PERIODS * 100:+.4f} %/yr over the sample)")
say("   weights.diff().fillna(0.0) in charge_by_instrument zeroes the first row.")
say("   It lands on 2004-07-07, the session whose gross is 43.8x.")

# ---------------------------------------------------------------------------
say("\n" + "-" * 78)
say("C13. The §8(k) reserve, re-measured with the three ETFs financed")
say("-" * 78)
px_full = pd.read_parquet(CACHE / "trend_universe_m1.parquet")
bf = vol_targeted_book(px_full)
idx_f = active_window(bf["returns"].loc[SAMPLE]).index
rate_f = cash_rate_daily(idx_f)
Wf, Gf = bf["weights"].reindex(idx_f), bf["returns"].reindex(idx_f)
Wpf, Gpf = bf["pinned_weights"].reindex(idx_f), bf["pinned_returns"].reindex(idx_f)
EIGHT = list(NO_FUTURES_VEHICLE)
ELEVEN = EIGHT + UNFUNDED_TR

pub = sharpe(net(Gf, Wf, rate_f))
fix = sharpe(net(Gf, Wf, rate_f, funded=ELEVEN))
say(f"   §3-faithful construction, {len(idx_f):,} sessions from {idx_f.min():%Y-%m-%d}")
say(f"     as published (8 financed)      {pub:+.4f}   -> misses 0.50 by {pub - 0.50:+.4f}")
say(f"     with TLT, IEF, SHY financed    {fix:+.4f}   -> misses 0.50 by {fix - 0.50:+.4f}")
say(f"     annual net excess              {net(Gf, Wf, rate_f).mean() * PERIODS * 100:.3f}% "
    f"-> {net(Gf, Wf, rate_f, funded=ELEVEN).mean() * PERIODS * 100:.3f}%")
say(f"     HAC(6) t                       {hac_t(net(Gf, Wf, rate_f)):+.3f} "
    f"-> {hac_t(net(Gf, Wf, rate_f, funded=ELEVEN)):+.3f}")
say(f"     maxDD                          {max_drawdown(net(Gf, Wf, rate_f)):.2%}")
say(f"     conservative column            {sharpe(net(Gf, Wf, rate_f, column='conservative')):+.4f} "
    f"-> {sharpe(net(Gf, Wf, rate_f, column='conservative', funded=ELEVEN)):+.4f}")
say(f"     pinned                         {sharpe(net(Gpf, Wpf, rate_f)):+.4f} "
    f"-> {sharpe(net(Gpf, Wpf, rate_f, funded=ELEVEN)):+.4f}")
say(f"     K3 gap                         "
    f"{sharpe(net(Gf, Wf, rate_f)) - sharpe(net(Gpf, Wpf, rate_f)):+.4f} -> "
    f"{sharpe(net(Gf, Wf, rate_f, funded=ELEVEN)) - sharpe(net(Gpf, Wpf, rate_f, funded=ELEVEN)):+.4f}")

# ---------------------------------------------------------------------------
say("\n" + "-" * 78)
say("C14. K4, re-measured with the three ETFs financed, on its own dates")
say("-" * 78)
sys.path.insert(0, str(_REPO / "pilotage" / "mesures_brutes" / "a4"))
from run_m3_evaluation import regime_multiplier  # noqa: E402

ret = px.pct_change()
raw = unscaled_weights(px)
unscaled = (raw * ret).sum(axis=1)
states_off = pd.read_parquet(CACHE / "states_offline.parquet")["A' sparse jump"]
mult_blend, _ = regime_multiplier(unscaled, states_off, mode="blend",
                                  min_history=504, min_bucket=63)
idx_r = mult_blend.reindex(idx).dropna().index
Wr = raw.mul(mult_blend, axis=0).reindex(idx_r)
Gr = (Wr * ret.reindex(idx_r)).sum(axis=1)
rate_r = rate.reindex(idx_r)
W3r, G3r = W3.reindex(idx_r), G3.reindex(idx_r)
for lab, funded in (("as published (8)", EIGHT), ("with TLT/IEF/SHY financed (11)", ELEVEN)):
    a = sharpe(net(Gr, Wr, rate_r, funded=funded))
    b = sharpe(net(G3r, W3r, rate_r, funded=funded))
    say(f"   {lab:<32} regime {a:+.4f}  M3 same dates {b:+.4f}  gap {a - b:+.4f}  "
        f"n={len(idx_r):,}")

(OUT / "check_costs2.txt").write_text("\n".join(lines))
print(f"\nwritten {OUT / 'check_costs2.txt'}")
