"""Adversarial control on the cost model and the excess-return convention.

Reads only. Writes into the scratchpad. Nothing touches the repository.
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
    COST_SCHEDULE,
    NO_FUTURES_VEHICLE,
    charge_by_instrument,
    cost_bps,
    cost_class,
    turnover,
    unscaled_weights,
    vol_targeted_book,
)

PERIODS = 252
SAMPLE = slice("2003-07-17", "2026-09-10")


def sharpe(x) -> float:
    v = np.asarray(pd.Series(x).dropna(), dtype=float)
    s = v.std(ddof=1)
    return float(v.mean() / s * math.sqrt(PERIODS)) if s > 0 else float("nan")


def hac_t(x: pd.Series, lags: int = 6) -> float:
    v = pd.Series(x).dropna().to_numpy()
    fit = sm.OLS(v, np.ones(len(v))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(fit.tvalues[0])


def cash_rate_daily(index, *, date_column: str = "available_at") -> pd.Series:
    raw = pd.read_parquet(RAW / "macro" / "rate_cash_3m.parquet")
    s = (
        raw.assign(**{date_column: pd.to_datetime(raw[date_column])})
        .sort_values(date_column)
        .drop_duplicates(date_column, keep="last")
        .set_index(date_column)["value"]
    )
    return (s.reindex(s.index.union(index)).ffill().reindex(index) / 100.0) / PERIODS


def active_window(series: pd.Series) -> pd.Series:
    live = series.dropna()
    return live[live.index >= live.ne(0.0).idxmax()]


lines: list[str] = []


def say(txt: str = "") -> None:
    print(txt)
    lines.append(txt)


# ---------------------------------------------------------------------------
say("=" * 78)
say("CONTROL — COSTS AND EXCESS RETURNS")
say("=" * 78)

px = pd.read_parquet(CACHE / "trend_universe_m1.parquet").loc[SAMPLE]
built = vol_targeted_book(px)
idx = active_window(built["returns"]).index
ret = px.pct_change()
rate = cash_rate_daily(idx)

say(f"\nsample {idx.min():%Y-%m-%d} .. {idx.max():%Y-%m-%d}, {len(idx):,} sessions")

W = {"pinned": built["pinned_weights"].reindex(idx), "M3": built["weights"].reindex(idx)}
G = {"pinned": built["pinned_returns"].reindex(idx), "M3": built["returns"].reindex(idx)}

# ---------------------------------------------------------------------------
say("\n" + "-" * 78)
say("C1. The decomposition gross -> cost -> funding -> net excess")
say("-" * 78)
rows = []
for name in ("M3", "pinned"):
    w, g = W[name], G[name]
    bps = cost_bps(w.columns, column="headline")
    drag = w.diff().abs().fillna(0.0).mul(bps / 10_000.0, axis=1).sum(axis=1)
    cash_cols = [c for c in w.columns if c in NO_FUTURES_VEHICLE]
    fund = w[cash_cols].sum(axis=1) * rate
    net = g - drag - fund
    rows.append({
        "arm": name,
        "gross_ann": g.mean() * PERIODS,
        "cost_ann": drag.mean() * PERIODS,
        "fund_ann": fund.mean() * PERIODS,
        "net_ann": net.mean() * PERIODS,
        "cost_share_of_gross": drag.mean() / g.mean(),
        "turnover": turnover(w),
        "SR_net_excess": sharpe(net),
        "SR_gross": sharpe(g),
        "SR_net_not_excess": sharpe(g - drag),
        "mean_gross_expo": w.abs().sum(axis=1).mean(),
    })
dec = pd.DataFrame(rows).set_index("arm")
say(dec.to_string(float_format=lambda v: f"{v:12.4f}"))
say("\n   Claimed by the report: gross 6.67%, cost 1.57%, funding 0.71%, net 4.39%/yr,")
say("   cost = 23.5% of gross, turnover 58.92 (M3) / 15.36 (pinned).")

# is the number identical to the module's own path?
mod_net = charge_by_instrument(G["M3"], W["M3"], cost_bps(W["M3"].columns, column="headline"))
mod_net = mod_net - (W["M3"][[c for c in W["M3"].columns if c in NO_FUTURES_VEHICLE]].sum(axis=1) * rate)
say(f"\n   my recomputation vs the module's own: max |diff| "
    f"{float((mod_net - (G['M3'] - (W['M3'].diff().abs().fillna(0.0).mul(cost_bps(W['M3'].columns)/1e4, axis=1).sum(axis=1)) - (W['M3'][[c for c in W['M3'].columns if c in NO_FUTURES_VEHICLE]].sum(axis=1)*rate))).abs().max()):.3e}")

# ---------------------------------------------------------------------------
say("\n" + "-" * 78)
say("C2. Is the return series of each instrument an EXCESS return?")
say("-" * 78)
say("   scripts/fetch_trend_universe.py downloads with auto_adjust=True, so every")
say("   ETF column is a TOTAL return series (coupons and dividends reinvested).")
say("   A total return contains the cash rate; an excess return does not.")
etfs = ["TLT", "IEF", "SHY", "AGG", "TIP", "LQD", "HYG", "EMB", "BWX"]
drift = {}
for c in etfs:
    r = ret[c].loc[idx].dropna()
    drift[c] = {
        "ann_drift_%": float(r.mean() * PERIODS * 100),
        "ann_vol_%": float(r.std(ddof=1) * math.sqrt(PERIODS) * 100),
        "financed?": c in NO_FUTURES_VEHICLE,
        "cost_class": cost_class(c),
        "cost_bp": COST_SCHEDULE[cost_class(c)]["headline"],
    }
say(pd.DataFrame(drift).T.to_string())
say(f"\n   mean 3-month cash rate over the sample: "
    f"{float(rate.mean() * PERIODS * 100):.2f}%/yr")
say("   SHY is a 1-3y Treasury ETF: a price-only series would drift near 0%/yr.")

# ---------------------------------------------------------------------------
say("\n" + "-" * 78)
say("C3. The three total-return ETFs that are NEVER financed")
say("-" * 78)
unfunded = ["TLT", "IEF", "SHY"]
for name in ("M3", "pinned"):
    w = W[name]
    e_signed = w[unfunded].sum(axis=1)
    e_abs = w[unfunded].abs().sum(axis=1)
    charge = (e_signed * rate).mean() * PERIODS
    say(f"\n   {name}:")
    say(f"     mean SIGNED exposure to TLT+IEF+SHY   {float(e_signed.mean()):+.4f}")
    say(f"     mean ABS    exposure to TLT+IEF+SHY   {float(e_abs.mean()):.4f}"
        f"   ({float(e_abs.mean() / w.abs().sum(axis=1).mean()):.1%} of book gross)")
    say(f"     share of sessions net long             {float((e_signed > 0).mean()):.1%}")
    say(f"     OMITTED funding charge                 {charge * 100:+.3f} %/yr")
    for c in unfunded:
        say(f"       {c:<5} mean signed w {float(w[c].mean()):+.4f}   "
            f"omitted charge {float((w[c] * rate).mean() * PERIODS * 100):+.3f} %/yr")

say("\n   Corrected net excess Sharpe if the three are financed like the other eight:")
corr_rows = []
for name in ("M3", "pinned"):
    w, g = W[name], G[name]
    bps = cost_bps(w.columns, column="headline")
    drag = w.diff().abs().fillna(0.0).mul(bps / 10_000.0, axis=1).sum(axis=1)
    cash_cols = [c for c in w.columns if c in NO_FUTURES_VEHICLE]
    fund_8 = w[cash_cols].sum(axis=1) * rate
    fund_11 = w[cash_cols + unfunded].sum(axis=1) * rate
    net8, net11 = g - drag - fund_8, g - drag - fund_11
    corr_rows.append({
        "arm": name,
        "SR_as_published": sharpe(net8),
        "SR_financing_11": sharpe(net11),
        "delta_SR": sharpe(net11) - sharpe(net8),
        "ann_net_8_%": net8.mean() * PERIODS * 100,
        "ann_net_11_%": net11.mean() * PERIODS * 100,
        "hac_t_8": hac_t(net8),
        "hac_t_11": hac_t(net11),
    })
cor = pd.DataFrame(corr_rows).set_index("arm")
say(cor.to_string(float_format=lambda v: f"{v:11.4f}"))
say(f"\n   K3 gap (M3 - pinned) as published : "
    f"{cor.loc['M3','SR_as_published'] - cor.loc['pinned','SR_as_published']:+.4f}")
say(f"   K3 gap with the three financed     : "
    f"{cor.loc['M3','SR_financing_11'] - cor.loc['pinned','SR_financing_11']:+.4f}")

# ---------------------------------------------------------------------------
say("\n" + "-" * 78)
say("C4. The FX sleeve: spot returns carry no interest differential")
say("-" * 78)
fx = [c for c in px.columns if c.endswith("=X")]
w = W["M3"]
say(f"   {len(fx)} spot FX series: {', '.join(fx)}")
say(f"   mean ABS exposure   {float(w[fx].abs().sum(axis=1).mean()):.4f}"
    f"   ({float(w[fx].abs().sum(axis=1).mean() / w.abs().sum(axis=1).mean()):.1%} of book gross)")
say(f"   share of book turnover "
    f"{float(w[fx].diff().abs().sum(axis=1).mean() / w.diff().abs().sum(axis=1).mean()):.1%}")
say("   A currency future's excess return = spot change + the forward points, i.e.")
say("   the two-currency rate differential. The panel holds spot only, so that term")
say("   is absent for all ten. Two of the eight financed instruments (NOK=X, SEK=X)")
say("   are charged the USD 3-month rate on a SPOT series that already excludes it.")
nok_sek = ["NOK=X", "SEK=X"]
say(f"\n   NOK=X + SEK=X mean signed exposure {float(w[nok_sek].sum(axis=1).mean()):+.4f}, "
    f"charge {float((w[nok_sek].sum(axis=1) * rate).mean() * PERIODS * 100):+.3f} %/yr")

# ---------------------------------------------------------------------------
say("\n" + "-" * 78)
say("C5. available_at vs period on the cash rate")
say("-" * 78)
raw_rate = pd.read_parquet(RAW / "macro" / "rate_cash_3m.parquet")
d = (pd.to_datetime(raw_rate["available_at"]) - pd.to_datetime(raw_rate["period"])).dt.days
say(f"   available_at - period: min {d.min()} max {d.max()} median {d.median()}, "
    f"identical on {int((d == 0).sum())} of {len(d)} rows")
rate_period = cash_rate_daily(idx, date_column="period")
say(f"   max |rate(available_at) - rate(period)| daily "
    f"{float((rate - rate_period).abs().max()):.3e}")
w, g = W["M3"], G["M3"]
bps = cost_bps(w.columns, column="headline")
drag = w.diff().abs().fillna(0.0).mul(bps / 10_000.0, axis=1).sum(axis=1)
cash_cols = [c for c in w.columns if c in NO_FUTURES_VEHICLE]
sr_avail = sharpe(g - drag - w[cash_cols].sum(axis=1) * rate)
sr_period = sharpe(g - drag - w[cash_cols].sum(axis=1) * rate_period)
say(f"   net excess Sharpe using available_at {sr_avail:+.4f}, using period {sr_period:+.4f}, "
    f"difference {sr_avail - sr_period:+.5f}")

# ---------------------------------------------------------------------------
say("\n" + "-" * 78)
say("C6. Where the cost actually falls, per instrument and per class")
say("-" * 78)
for name in ("M3", "pinned"):
    w = W[name]
    bps = cost_bps(w.columns, column="headline")
    per = w.diff().abs().fillna(0.0).mul(bps / 10_000.0, axis=1).mean() * PERIODS * 100
    tvr = w.diff().abs().fillna(0.0).mean() * PERIODS
    tab = pd.DataFrame({"class": [cost_class(c) for c in w.columns],
                        "bp": bps.values, "turnover": tvr.values,
                        "cost_%/yr": per.values}, index=w.columns)
    by = tab.groupby("class")[["turnover", "cost_%/yr"]].sum()
    by["share_of_cost"] = by["cost_%/yr"] / by["cost_%/yr"].sum()
    by["share_of_turnover"] = by["turnover"] / by["turnover"].sum()
    say(f"\n   {name}  (total turnover {tvr.sum():.2f}/yr, total cost {per.sum():.3f} %/yr, "
        f"implied mean rate {per.sum()/tvr.sum()*100:.2f} bp)")
    say(by.to_string(float_format=lambda v: f"{v:10.4f}"))
    say("   top 6 instruments by cost:")
    say(tab.sort_values("cost_%/yr", ascending=False).head(6).to_string(
        float_format=lambda v: f"{v:10.4f}"))

# ---------------------------------------------------------------------------
say("\n" + "-" * 78)
say("C7. The three cost columns, ALL_CASH, and the sign")
say("-" * 78)
rows = []
for name in ("M3", "pinned"):
    w, g = W[name], G[name]
    cash_cols = [c for c in w.columns if c in NO_FUTURES_VEHICLE]
    fund = w[cash_cols].sum(axis=1) * rate
    row = {"arm": name}
    for col in ("headline", "conservative", "stress"):
        bps = cost_bps(w.columns, column=col)
        drag = w.diff().abs().fillna(0.0).mul(bps / 10_000.0, axis=1).sum(axis=1)
        row[col] = sharpe(g - drag - fund)
    bps = cost_bps(w.columns, column="headline", all_cash=True)
    drag = w.diff().abs().fillna(0.0).mul(bps / 10_000.0, axis=1).sum(axis=1)
    row["ALL_CASH"] = sharpe(g - drag - fund)
    row["sign_moves_head_to_cons"] = np.sign(row["headline"]) != np.sign(row["conservative"])
    rows.append(row)
say(pd.DataFrame(rows).set_index("arm").to_string())

# gap between arms in each column, same dates
say("\n   K3 gap (M3 - pinned) by column, identical dates:")
gaps = {}
for col in ("headline", "conservative", "stress"):
    vals = {}
    for name in ("M3", "pinned"):
        w, g = W[name], G[name]
        cash_cols = [c for c in w.columns if c in NO_FUTURES_VEHICLE]
        bps = cost_bps(w.columns, column=col)
        drag = w.diff().abs().fillna(0.0).mul(bps / 10_000.0, axis=1).sum(axis=1)
        vals[name] = sharpe(g - drag - w[cash_cols].sum(axis=1) * rate)
    gaps[col] = vals["M3"] - vals["pinned"]
    say(f"     {col:<14} {vals['M3']:+.4f} - {vals['pinned']:+.4f} = {gaps[col]:+.4f}")

# ---------------------------------------------------------------------------
say("\n" + "-" * 78)
say("C8. Same-sample check on every pair the report compares")
say("-" * 78)
say(f"   M3 and pinned share the index exactly: "
    f"{W['M3'].index.equals(W['pinned'].index)}, n={len(idx):,}")
say(f"   M3 net and pinned net non-null counts: "
    f"{int(G['M3'].notna().sum())} and {int(G['pinned'].notna().sum())}")

(OUT / "check_costs.txt").write_text("\n".join(lines))
print(f"\nwritten {OUT / 'check_costs.txt'}")
