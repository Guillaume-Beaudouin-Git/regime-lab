"""Audit of the two headline claims: how much they owe to the opponent they were given.

An adversarial review of 2026-11-28 reproduced every headline number of the main study
and found no look-ahead in the states. It then asked what the numbers are measured
AGAINST, and found that the two headline comparisons flatter the classifier:

    "+3.93 points of R2 on forward volatility beyond a past-volatility rule"
        The control is the percentile RANK of the S&P 500's 21-session volatility
        (`evaluation/predictive.py`). A rank is capped at one: it throws away how far
        2008 and 2020 went. A binary state that is "on" in exactly those episodes
        picks up the magnitude the rank discarded.
    "93.2% balanced accuracy against 84.0% for the best one-line volatility rule"
        "Best" is the better of two rules, both on a 21-session window.

This script measures both, from committed functions, on the published sample. It is
POST HOC and not pre-registered: the list below was fixed after the review's own
search (about thirty rules scored against NBER), so nothing here is a fair race. The
rows are there to show how far the headline moves when its opponent changes, and each
family of alternatives is shown whole, never by its best member alone: the four credit
rules, the four lags, the six controls. No strategy return is read and no trial is
logged.

Sections
    0  the published figures, recomputed; the script stops if they do not reproduce
    1  the state's incremental R2 on forward volatility, under six controls and four
       HAC lags
    2  one-line rules in the state's place, under the published control and under the
       level of the same volatility
    3  one-line rules against NBER, on the models' own days
    4  the classifier since April 2022
    5  the drawdown reference, as committed and as it should be computed
    6  three defects of the inputs, measured

Usage:
    .venv/bin/python scripts/audit_headline_baselines.py > docs/artifacts/audit_baselines.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_b1_regime_coupling as b1  # noqa: E402

from regime_lab.config import CACHE  # noqa: E402
from regime_lab.data import store  # noqa: E402
from regime_lab.evaluation import predictive, reliability  # noqa: E402
from regime_lab.evaluation.predictive import (  # noqa: E402
    forward_volatility,
    volatility_quantile_placebo,
)
from regime_lab.extensions.crisis import volatility_tail_rule  # noqa: E402
from regime_lab.strategies.book import base_book, panels  # noqa: E402

RULE = "=" * 92
FAMILY = "A' sparse jump"
OOS_START = "2002-04-01"
HORIZON = 21
LAGS = (21, 63, 126, 252)
PUBLISHED = {"ba": 0.932, "kappa": 0.53, "vol": 3.93, "t_vol": -3.40, "ret": 0.030, "t_ret": 0.27}
SIDAK_FIVE = 2.57   # two-sided 5% over the five model families


def increment(frame: pd.DataFrame, controls: list[str], *, lag: int = HORIZON,
              regressor: str = "state", target: str = "fwd") -> tuple[float, float, float]:
    """(R2 of the controls, R2 added by the regressor in points, its HAC t)."""
    y = frame[target].to_numpy()
    base = sm.OLS(y, sm.add_constant(frame[controls].to_numpy())).fit()
    full = sm.OLS(y, sm.add_constant(frame[[*controls, regressor]].to_numpy())).fit(
        cov_type="HAC", cov_kwds={"maxlags": lag})
    return float(base.rsquared), 100.0 * float(full.rsquared - base.rsquared), float(
        full.tvalues[-1])


def score(labels: pd.Series, nber: pd.Series) -> dict[str, float]:
    """Stress is the label's lowest value, as in `measure_vol_rule_nber.py`."""
    s = labels.dropna()
    ref = nber.reindex(s.index)
    keep = ref.notna()
    s, ref = s[keep], ref[keep]
    out = reliability.external_validation(s, ref)
    stress = (s == s.min()).to_numpy()
    recession = (ref == 1.0).to_numpy()
    return {
        "ba": 100 * out["balanced_accuracy"], "kappa": out["kappa"],
        "recall": 100 * stress[recession].mean(), "spec": 100 * (~stress[~recession]).mean(),
        "stress": 100 * stress.mean(), "changes": int((s.diff().abs() > 0).sum()), "n": len(s),
    }


def main() -> None:
    online = pd.read_parquet(CACHE / "states.parquet")
    price_panel, macro_panel = panels()
    book = base_book()
    oos = online.dropna(how="all").index
    returns = book.reindex(oos).dropna()
    oos = returns.index
    state = online[FAMILY].reindex(oos)
    equity = price_panel["eq_us_large"]
    realised = (equity.reindex(oos).pct_change().rolling(21).std() * np.sqrt(252)).reindex(oos)

    print(RULE)
    print("AUDIT OF THE HEADLINE CLAIMS — what the classifier is measured against")
    print(RULE)
    print("\n   post hoc, not pre-registered; no strategy return read; no trial logged")

    # ---------------------------------------------------------------- 0
    vol = predictive.incremental_information(state, returns, realised, horizon=HORIZON,
                                             target="volatility")
    ret = predictive.incremental_information(state, returns, realised, horizon=HORIZON,
                                             target="return")
    print(f"\n{RULE}\n0.  THE PUBLISHED FIGURES, RECOMPUTED\n")
    print(f"   forward volatility: +{100 * vol['incremental']:.3f} points, t {vol['t_state']:.2f}"
          f"   (published +{PUBLISHED['vol']}, t {PUBLISHED['t_vol']})   n {vol['n']:,}")
    print(f"   forward returns:    +{100 * ret['incremental']:.3f} point,  t {ret['t_state']:.2f}"
          f"   (published +{PUBLISHED['ret']}, t {PUBLISHED['t_ret']})")
    if (abs(100 * vol["incremental"] - PUBLISHED["vol"]) > 0.006
            or abs(vol["t_state"] - PUBLISHED["t_vol"]) > 0.006):
        raise SystemExit("the published volatility figure does not reproduce: no audit")

    # ---------------------------------------------------------------- 1
    book_vol = {w: returns.rolling(w).std() * np.sqrt(252) for w in (5, 21, 63)}
    wide = pd.DataFrame({
        "state": state,
        "fwd": forward_volatility(returns, HORIZON),
        "rank": realised.rank(pct=True),
        "rank_causal": realised.expanding(252).rank(pct=True),
        "level": realised,
        "log": np.log(realised.where(realised > 0)),
        "har1": returns.abs() * np.sqrt(252),
        "har5": book_vol[5], "har21": book_vol[21], "har63": book_vol[63],
        "vix": price_panel["vol_vix"].reindex(oos),
    })
    frame = wide.dropna()
    controls = {
        "rank of S&P 21d vol (published)": ["rank"],
        "the same rank, expanding (causal)": ["rank_causal"],
        "level of S&P 21d vol": ["level"],
        "log of S&P 21d vol": ["log"],
        "the book's own HAR (1/5/21/63)": ["har1", "har5", "har21", "har63"],
        "the book's HAR and the VIX": ["har1", "har5", "har21", "har63", "vix"],
    }
    print(f"\n{RULE}\n1.  THE STATE'S INCREMENT ON FORWARD VOLATILITY, BY CONTROL\n")
    print("   Points of R2 added by the state, then its HAC t at four lags, each control on")
    runs = int((state != state.shift()).sum())
    in_stress = state == state.min()
    episodes = int((in_stress & ~in_stress.shift(fill_value=False)).sum())
    print("   every session where it exists. The published lag is 21; the state's mean run is")
    print(f"   {len(state) / runs:.0f} sessions ({runs} runs, {episodes} of them in stress)."
          f" Sidak over the five families asks for |t| >= {SIDAK_FIVE}. Last")
    print(f"   column: the same increment on the {len(frame):,} sessions common to all six.\n")
    header = "".join(f"{'t' + str(k):>8}" for k in LAGS)
    print(f"   {'control':<36}{'n':>7}{'R2 ctrl':>9}{'state':>9}{header}{'common':>10}")
    for name, columns in controls.items():
        own = wide[["state", "fwd", *columns]].dropna()
        base, added, _ = increment(own, columns)
        ts = "".join(f"{increment(own, columns, lag=lag)[2]:>8.2f}" for lag in LAGS)
        common = increment(frame, columns)[1]
        print(f"   {name:<36}{len(own):>7,}{100 * base:>8.1f}%{added:>+8.2f}p{ts}{common:>+9.2f}p")

    # ---------------------------------------------------------------- 2
    us = b1.us_prices("eq_us_large")
    us.index = pd.to_datetime(us.index)
    us_returns = us.pct_change()

    def carried(series: pd.Series) -> pd.Series:
        """A rule computed on US sessions, carried over holidays like the states."""
        return series.reindex(series.index.union(oos)).ffill().reindex(oos)

    vol126 = us_returns.rolling(126).std()
    q126 = vol126.expanding(252).quantile(0.8)
    drawdown = equity / equity.rolling(252).max() - 1.0          # on the full history
    spreads = {
        "Baa-Aaa": macro_panel["fin_baa_spread"] - macro_panel["fin_aaa_spread"],
        "Baa-10y": macro_panel["fin_baa_spread"],
    }
    calm_rules = {    # 1 = calm, like the model's state
        "median split of 21d vol (the published placebo)":
            volatility_quantile_placebo(returns).reindex(oos),
        "126d vol below its expanding 80th percentile":
            carried((vol126 < q126).astype(float).where(q126.notna())),
        "S&P within 10% of its 252d high":
            (drawdown >= -0.10).astype(float).where(drawdown.notna()).reindex(oos),
        "Baa-Aaa below its expanding 90th percentile":
            (spreads["Baa-Aaa"] <= spreads["Baa-Aaa"].expanding(252).quantile(0.9)
             ).astype(float).reindex(oos),
    }
    print(f"\n{RULE}\n2.  ONE-LINE RULES IN THE STATE'S PLACE (HAC lag 21)\n")
    print(f"   {'regressor':<50}{'beyond the rank':>20}{'beyond the level':>20}")
    rows = {FAMILY + " (the classifier)": state, **calm_rules}
    for name, rule in rows.items():
        f2 = pd.DataFrame({"state": rule, "fwd": wide["fwd"], "rank": wide["rank"],
                           "level": wide["level"]}).dropna()
        cells = ""
        for control in ("rank", "level"):
            _, added, t = increment(f2, [control])
            cells += f"{added:>+10.2f}p t{t:>+6.2f} "
        print(f"   {name:<50}{cells}")

    # ---------------------------------------------------------------- 3
    index = online.loc[OOS_START:, FAMILY].dropna().index
    raw = store.read("references", "ref_nber").set_index("period")["value"]
    nber = pd.Series(raw.reindex(index.to_period("M").to_timestamp()).to_numpy(), index=index)

    def on_index(series: pd.Series) -> pd.Series:
        return series.reindex(series.index.union(index)).ffill().reindex(index)

    stress_rules = {   # 0 = stress, so that the lowest value is the stress label
        "21d vol above its expanding median (published)":
            on_index(volatility_quantile_placebo(us_returns)),
        "21d vol above its expanding 80th pct (published, 'best')":
            on_index(volatility_tail_rule(us_returns)),
        "126d vol above its expanding 80th pct":
            on_index((vol126 < q126).astype(float).where(q126.notna())),
        "S&P more than 10% below its 252d high":
            (drawdown >= -0.10).astype(float).where(drawdown.notna()).reindex(index),
    }
    for label, spread in spreads.items():
        for q in (0.8, 0.9):
            level = spread.expanding(252).quantile(q)
            stress_rules[f"{label} above its expanding {int(q * 100)}th pct"] = (
                (spread <= level).astype(float).where(level.notna()).reindex(index))
    print(f"\n{RULE}\n3.  ONE-LINE RULES AGAINST NBER, ON THE MODELS' OWN DAYS\n")
    print(f"   {index[0]:%Y-%m-%d} to {index[-1]:%Y-%m-%d}. The four credit rules are one family;")
    print("   read them together.\n")
    print(f"   {'label':<58}{'bal.acc':>8}{'kappa':>7}{'recall':>8}{'spec':>7}{'stress':>8}"
          f"{'changes':>8}")
    model = score(online[FAMILY].reindex(index), nber)
    if abs(model["ba"] / 100 - PUBLISHED["ba"]) > 0.0006 or abs(
            model["kappa"] - PUBLISHED["kappa"]) > 0.006:
        raise SystemExit("the published classification figure does not reproduce: no audit")
    for name, row in ({FAMILY + " (the classifier)": model}
                      | {k: score(v, nber) for k, v in stress_rules.items()}).items():
        print(f"   {name:<58}{row['ba']:>7.1f}%{row['kappa']:>7.2f}{row['recall']:>7.1f}%"
              f"{row['spec']:>6.1f}%{row['stress']:>7.1f}%{row['changes']:>8}")
    print(f"\n   {model['n']:,} scored days, {int((nber == 1.0).sum())} of them in a recession")

    # ---------------------------------------------------------------- 4
    recent = state.loc["2022-04-01":]
    changes = state.dropna().diff().abs() > 0
    last_change = changes[changes].index.max()
    early = wide[["state", "fwd", "rank", "level"]].dropna().loc[:"2022-03-31"]
    print(f"\n{RULE}\n4.  THE CLASSIFIER SINCE APRIL 2022\n")
    print(f"   last change of state: {last_change:%Y-%m-%d}")
    print(f"   sessions since 2022-04-01: {len(recent):,}; in stress: "
          f"{int((recent == recent.min()).sum()) if recent.nunique() > 1 else 0}")
    for name in ("rank of S&P 21d vol (published)", "level of S&P 21d vol"):
        _, added, t = increment(early, controls[name])
        print(f"   increment before April 2022, {name}: {added:+.2f} points, t {t:.2f}")

    # ---------------------------------------------------------------- 5
    committed = reliability.drawdown_reference(equity.reindex(oos))
    full = reliability.drawdown_reference(equity).where(drawdown.notna()).reindex(oos)
    first_year = oos[:251]
    print(f"\n{RULE}\n5.  THE DRAWDOWN REFERENCE\n")
    print("   run_evaluation.py builds it on the out-of-sample prices only, so the 252-session")
    print("   high does not exist for the first 251 days and they all read 'no stress'.")
    print(f"   those 251 days, as committed: {int(committed.reindex(first_year).sum())} in "
          f"stress; on the full history: {int(full.reindex(first_year).sum())}")
    for label, reference in (("as committed", committed), ("on the full history", full)):
        out = reliability.external_validation(state, reference)
        print(f"   {FAMILY} against the drawdown reference, {label}: "
              f"{100 * out['balanced_accuracy']:.1f}% balanced accuracy, kappa {out['kappa']:.2f}")

    # ---------------------------------------------------------------- 6
    print(f"\n{RULE}\n6.  THREE DEFECTS OF THE INPUTS, MEASURED\n")
    production = macro_panel["macro_indpro"].dropna()
    releases = production[production.diff().abs() > 0]
    moves = releases.pct_change()
    print("   industrial production, first-release level: one-release moves beyond 8%")
    print("   (2020 apart, these are changes of base year, not of production)")
    for date in moves[moves.abs() > 0.08].index:
        position = releases.index.get_loc(date)
        print(f"      {releases.index[position - 1]:%Y-%m-%d} {releases.iloc[position - 1]:7.2f}"
              f"  ->  {date:%Y-%m-%d} {releases.iloc[position]:7.2f}   {moves[date]:+.1%}")
    growth = production.pct_change(252)
    for start, end in (("2002-12-17", "2003-12-16"), ("2005-11-17", "2006-11-16"),
                       ("2010-07-15", "2011-07-14")):
        part = growth.loc[start:end]
        print(f"   mac_indpro_yoy, {start} to {end}: mean {part.mean():+.1%}")

    last_state = online.dropna(how="all").index.max()
    panel_end = pd.to_datetime(store.read("panels", "industry_49")["period"]).max()
    stale = oos[(oos > panel_end) & (oos <= last_state)]
    features = pd.read_parquet(CACHE / "features.parquet")
    print(f"\n   Ken French panels end {panel_end:%Y-%m-%d}; states run to {last_state:%Y-%m-%d}: "
          f"{len(stale)} sessions on carried-forward returns")
    if "xs_breadth_63" in features and len(stale):
        breadth = features["xs_breadth_63"]
        print(f"   xs_breadth_63 on {panel_end:%Y-%m-%d}: {breadth.asof(panel_end):+.2f}; on "
              f"{stale[-1]:%Y-%m-%d}: {breadth.asof(stale[-1]):+.2f}")

    exported = online.loc[OOS_START:].dropna(how="all")
    flat = equity.reindex(exported.index).pct_change().eq(0.0)
    on_flat = {column: int(((exported[column].diff().abs() > 0) & flat).sum())
               for column in exported.columns}
    print(f"\n   out-of-sample days {len(exported):,}; with an S&P return of exactly zero "
          f"(US holidays): {int(flat.sum())}")
    print(f"   changes of state that fall on such a day: {on_flat}")
    print(f"\n{RULE}")


if __name__ == "__main__":
    main()
