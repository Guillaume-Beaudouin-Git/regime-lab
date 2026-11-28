"""AHL level C — in a detected consolidation, fade the 5-day move. C0 gates, C1 closes.

The construction is frozen in `docs/PRESPEC_AHL.md` §4, §5 and §10, locked at `92e4e9e`:

    leg R        -sign(P[t] / P[t-5] - 1), cross-sectionally demeaned
    leg S        sign(P[t-21] / P[t-252] - 1), the base book of `extensions/trend.py`
    state A      level A's, unchanged: BOCPD on ER63, the segment's posterior mean against
                 its expanding median, 21-session dwell, lagged one session
    the device   in the trending state every instrument carries S; in the consolidating
                 state it carries R. Risk scales untouched, signal at T-1

C0 asks whether the unconditional reversal premium, gross of costs, is positive over
2016-2026. KC0: at or below zero, level C is dead and the tree closes. C1, only if C0
passes, asks whether the consolidating state improves the reversal leg by at least the
MDE, "same placebos, same correction". KC1 is "as KA2": a portfolio gap in net excess
Sharpe below 0.331 is UNDERPOWERED, reported as such, never a pass. §9 declares C1
underpowered in advance and lists it as reported, never as the gate.

THE GATE, AND WHAT HAPPENED TO IT. C0 was read on 2026-09-22 (+0.067 of gross Sharpe,
t 0.22) by a script that was never committed and is not in the rescued scratchpad: only
its printed output survives. `scripts/audit_ahl_c0_gate.py` runs the constructions that
the frozen text admits, and their neighbours, and none returns that figure. The gate is
therefore recomputed here from the frozen text, and that reading is the one of record
from now on:

    the gate     leg R standing alone in the §5 construction: the demeaned sign times
                 0.10 / sigma_63 capped at 3.0, lagged one session, the whole book at
                 its own 10% volatility target by `vehicle.portfolio_scalar`. Gross of
                 costs. 2016-01-01 to the end of the panel
    its t        HAC lag 6 on the daily return, the hard rule

The same book with gross pinned to one and with no portfolio scaling, and the leg as the
device holds it, are printed beside it, as is the declared sensitivity panel of §11.
They are reported and not chosen between.

THE OPERATIONALISATION OF C1. §10 names the question and not the statistic, so everything
below was fixed in this file, and committed, before any number of C1 existed. Where a
choice was open, the one inherited from committed code was taken.

    the base     the M3 headline book of `extensions/vehicle.py` on the 46 instruments,
                 the committed construction, exactly as levels A and B read it
    leg R held   on a session, the demeaned sign is taken across the instruments the
                 base holds on that session, scaled by the same 0.10 / sigma_63, then
                 rescaled so that its gross equals the gross the base carries on that
                 session. §10 writes the same step for level B: "renormalised to the
                 same gross so P-E holds"
    the arm      the base's own exposure on trending sessions, leg R on consolidating
                 ones, both multiplied by THE BASE'S portfolio multiplier. The device
                 changes the sign pattern and nothing else: gross exposure is identical
                 to the base's session by session, so P-E holds by construction and not
                 by tolerance. The arm's own volatility is then an outcome. It is
                 printed, and a Sharpe gap is split into its mean and its volatility
                 parts, because a gain through the denominator is not a gain
    C1           Sharpe(arm) - Sharpe(base), net of headline costs and in excess of
                 cash, over the sessions where state A exists. Stated direction:
                 positive. The conservative and stress columns are printed beside it
    its MDE      by the procedure §9 fixes and levels A and B applied: stationary block
                 bootstrap over dates, both arms on the same index path, blocks 21 / 63
                 / 126; plus the P1 null, which rotates the state circularly against
                 the dates and rebuilds, re-costs and re-funds the arm on each draw.
                 MDE = (1.960 + 0.842) x sd x 1.346
    threshold    T = the largest of 0.331, the bar §11 locks, and the four readings.
                 0.331 was derived for an arm correlated 0.88 to 0.93 with the base; an
                 arm that swaps trend for reversal is not, and a bar the pair cannot
                 resolve is not a bar
    KY           a matched one-line control, because the known killer of this programme
                 is volatility: the same switch, driven by the cross-sectional median of
                 63-session volatility against its expanding median (756 minimum), the
                 same dwell and lag. Trend when volatility is at or below its median,
                 reversal above it. An arm that clears T and does not beat this control
                 is refused
    P2 and folds owed by an arm that clears T, and only by it. An arm that does not
                 clear T is not explained by a placebo

THREE THINGS THE LOCKED TEXT SETTLES WITHOUT READING A RETURN. Each is measured by the
instrument, from exposures and second moments only, and printed before any mean:

    P-E, §8      relative gap in mean, median and p95 gross between arm and base below
                 0.02. Blocking: a violation is a construction defect and stops the run
    KZ, §12      the leverage cap binding on more than 5% of sessions is a design failure
    cost, §6     "the hypothesis is dead on cost when the incremental drag reaches the
                 tree-corrected MDE of 0.331 Sharpe, i.e. 3.31%/year". The incremental
                 drag is the arm's cost minus the base's at the headline schedule,
                 turnover times basis points, with no return in it
    KX, §12      "|beta - 1| > 0.05 against the base book => the arm is void, whatever it
                 reads". Beta is a second moment of the two return series; the alpha of
                 that regression is not computed here

THE CRITERION, WRITTEN BEFORE ANY NUMBER OF THE INSTRUMENT EXISTS:

    C1 is read, once, only if a reading could change what is written. If the arm is dead
    on cost by §6's rule at the headline schedule, or void by KX, the locked text has
    already given its verdict "whatever it reads": C1 is written as such, it is NOT
    read, and no trial is spent. That is what level B did with an instrument that could
    not decide. Power alone does not stop the reading: §9 declares C1 underpowered in
    advance and still lists it as reported, so an arm that is neither dead on cost nor
    void is read whatever T is, and labelled by the table below.

    Declared expectation, from arithmetic and not from data. The sign of a 5-session
    return flips on about a fifth of sessions, against 6.9 flips a YEAR for the base's
    signal (§1 Q3), and a flip trades twice the position: on consolidating sessions the
    arm should turn over some 400 times a year. Consolidating on about half the sample,
    the increment over the base's 58.9 is near +200 a year, 4.5% to 6.5% a year at the
    2.3 to 2.9 bp blended rate of §6, against a death line of 3.31%. Beta should sit
    near the trending share of the sample, about 0.5, not near 1. And with a
    correlation near 0.6 between the arms, T should come out near 0.7 to 0.9, more than
    twice the 0.331 that §9 already calls unresolvable. **The expected outcome: DEAD ON
    COST and VOID BY KX, both before any reading, and underpowered besides. C1 is not
    expected to be read.**

    Seen AFTER the criterion and the expectation were written: this paragraph is
    filled in by the commit that follows the first run of the instrument, and by
    nothing else.

THE DECISION, if C1 is read:

    gap not finite                  no verdict
    gap >= T                        C1 clears KC1, and must then survive, in this order:
                                    the conservative column keeping the sign (§6, else
                                    UNDECIDED); the 95th percentile of the P1 null (else
                                    not distinguished from a content-free switch); KY
                                    (else REFUSED)
    -T < gap < T                    UNDERPOWERED, never a pass (KC1)
    gap <= -T                       the switch loses by more than the sample resolves

    In every case but a survivor, level C falls and the tree closes at level D (§14).

**The discipline is mechanical, as at levels A and B.** Plain, this script prints the
gate, which was read on 2026-09-22 and is logged to the register once, on the first run,
and measures the instrument; it prints no statistic of C1. `--read` prints C1, which is a
trial logged to `data/trials.parquet`. It refuses when the criterion above says C1 is not
read, when a reading is not finite, and when C1 is already in the register.

Usage:
    .venv/bin/python scripts/run_ahl_level_c.py            # gate and instrument
    .venv/bin/python scripts/run_ahl_level_c.py --read     # C1, a trial, if admitted
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from regime_lab.analysis import trials
from regime_lab.analysis.bootstrap import stationary_indices
from regime_lab.config import CACHE
from regime_lab.extensions.trend import MAX_LEVERAGE, VOL_TARGET, tsmom_signal
from regime_lab.extensions.vehicle import (
    FUNDED_ON_CASH,
    cost_bps,
    portfolio_scalar,
    vol_targeted_book,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ahl_level_a import MIN_DWELL, build_state  # noqa: E402
from run_m3_evaluation import active_window, cash_rate_daily, net_excess  # noqa: E402

RULE = "=" * 78

SAMPLE_START = pd.Timestamp("2003-07-17")   # settled 2026-09-23, strict reading
GATE_START = pd.Timestamp("2016-01-01")     # KC0: "gross over 2016-2026"
PANEL = "trend_universe_m1"
SENSITIVITY_PANEL = "trend_universe_m1_verified"   # §11, reported and not chosen between
REVERSAL_LOOKBACK = 5
VOL_WINDOW = 63
MEDIAN_MIN = 756
DRAWS = 2_000
ROTATIONS = 400
BLOCKS = (21, 63, 126)
PERIODS = 252
Z_MDE = 1.959964 + 0.841621
TREE_CORRECTION = 1.346        # Holm-Bonferroni over the six primary tests, PRESPEC §11
LOCKED_BAR = 0.331             # PRESPEC §11, portfolio MDE, block 126, tree-corrected
PE_TOLERANCE = 0.02            # PRESPEC §8, P-E
BETA_TOLERANCE = 0.05          # PRESPEC §12, KX
CAP_LIMIT = 0.05               # PRESPEC §12, KZ
COST_DEATH = 0.0331            # PRESPEC §6: 3.31% a year is 0.331 Sharpe at a 10% target
COST_COLUMNS = ("headline", "conservative", "stress")
PLACEBO_PERCENTILE = 0.95


# ---------------------------------------------------------------------------
# the legs
# ---------------------------------------------------------------------------
def risk_scale(prices: pd.DataFrame) -> pd.DataFrame:
    """0.10 / sigma_63 capped at 3.0, exactly as `vehicle.unscaled_weights` computes it."""
    sigma = prices.pct_change().rolling(VOL_WINDOW).std() * np.sqrt(PERIODS)
    return (VOL_TARGET / sigma).clip(upper=MAX_LEVERAGE)


def reversal_signal(prices: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Leg R of §4: -sign(P[t] / P[t-5] - 1), demeaned across the instruments of
    `universe` on each session. Uses prices through t and nothing later."""
    sign = -np.sign(prices / prices.shift(REVERSAL_LOOKBACK) - 1.0)
    sign = sign.where(universe)
    return sign.sub(sign.mean(axis=1), axis=0)


def base_exposure(prices: pd.DataFrame) -> pd.DataFrame:
    """The base's per-instrument exposure before its portfolio multiplier, lagged one
    session. Identical to `vehicle.unscaled_weights`, which the tests assert."""
    return (tsmom_signal(prices) * risk_scale(prices)).shift(1).fillna(0.0)


def reversal_exposure(prices: pd.DataFrame) -> pd.DataFrame:
    """Leg R as the device holds it: across the instruments the base holds, at the same
    risk scale, rescaled to the base's gross on each session, lagged one session."""
    scale = risk_scale(prices)
    base = tsmom_signal(prices) * scale
    held = base.notna() & base.ne(0.0)
    raw = reversal_signal(prices, held) * scale
    ratio = base.where(held).abs().sum(axis=1) / raw.abs().sum(axis=1).replace(0.0, np.nan)
    return raw.mul(ratio, axis=0).shift(1).fillna(0.0)


def gate_books(prices: pd.DataFrame) -> dict[str, pd.Series]:
    """Leg R standing alone, gross of costs: the gate of record and its two neighbours."""
    returns = prices.pct_change()
    scale = risk_scale(prices)
    raw = (reversal_signal(prices, scale.notna()) * scale).shift(1).fillna(0.0)
    unscaled = (raw * returns).sum(axis=1)
    multiplier, _ = portfolio_scalar(unscaled)
    pinned = raw.div(raw.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    return {
        "own 10% target (the gate)": (raw.mul(multiplier, axis=0) * returns).sum(axis=1),
        "gross pinned to one": (pinned * returns).sum(axis=1),
        "no portfolio scaling": unscaled,
    }


def volatility_state(prices: pd.DataFrame) -> pd.Series:
    """KY's one-line control: 1 (carry S) when the cross-sectional median of 63-session
    volatility is at or below its expanding median, 0 (carry R) above it. Same dwell and
    same one-session lag as state A."""
    vol = (prices.pct_change().rolling(VOL_WINDOW).std() * np.sqrt(PERIODS)).median(axis=1)
    median = vol.expanding(MEDIAN_MIN).median()
    raw = (vol <= median).astype(float).where(median.notna())
    held = raw.copy()
    last_change, current = -MIN_DWELL, np.nan
    for i, value in enumerate(raw.to_numpy()):
        if np.isnan(value):
            continue
        if np.isnan(current) or value != current and i - last_change >= MIN_DWELL:
            current, last_change = value, i
        held.iloc[i] = current
    return held.shift(1)


# ---------------------------------------------------------------------------
# the arithmetic, on arrays, so a rotation costs milliseconds
# ---------------------------------------------------------------------------
def switched_weights(state: np.ndarray, trend: np.ndarray, reversal: np.ndarray) -> np.ndarray:
    """Leg R where the state is 0 (consolidating), the base's own weights elsewhere."""
    return np.where((state == 0.0)[:, None], reversal, trend)


def net_returns(weights: np.ndarray, previous: np.ndarray, returns: np.ndarray,
                bps: np.ndarray, cash: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Gross to net of per-instrument costs, in excess of cash. The algebra of
    `run_m3_evaluation.net_excess`: cost on the absolute change in each exposure,
    funding on the signed exposure of the total-return series. `previous` is the row
    held on the session before the first one, so the first session pays for its trade."""
    gross = np.nansum(weights * returns, axis=1)
    traded = np.abs(np.diff(weights, axis=0, prepend=previous[None, :]))
    funding = weights[:, cash].sum(axis=1) * rate
    return gross - traded @ bps - funding


def sharpe(x: np.ndarray) -> float:
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(PERIODS)) if sd > 0 else float("nan")


def hac_t(x: np.ndarray, lags: int = 6) -> float:
    fit = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(fit.tvalues[0])


def exposure_gaps(arm: np.ndarray, base: np.ndarray) -> dict[str, float]:
    """P-E: relative gap in mean, median and p95 gross exposure between arm and base."""
    a, b = np.abs(arm).sum(axis=1), np.abs(base).sum(axis=1)
    return {
        "mean": abs(a.mean() - b.mean()) / b.mean(),
        "median": abs(np.median(a) - np.median(b)) / np.median(b),
        "p95": abs(np.percentile(a, 95) - np.percentile(b, 95)) / np.percentile(b, 95),
    }


def annual_drag(weights: np.ndarray, previous: np.ndarray, bps: np.ndarray) -> float:
    """Cost a year, as a fraction: turnover times basis points, no return in it."""
    traded = np.abs(np.diff(weights, axis=0, prepend=previous[None, :]))
    return float((traded @ bps).mean() * PERIODS)


def annual_turnover(weights: np.ndarray, previous: np.ndarray) -> float:
    traded = np.abs(np.diff(weights, axis=0, prepend=previous[None, :]))
    return float(traded.sum(axis=1).mean() * PERIODS)


def pre_reading_kills(pe: dict[str, float], cap_rate: float, drag_increment: float,
                      beta: float) -> list[str]:
    """What the locked text settles before any return is read. Order: the blocking one
    first. An empty list means C1 is read."""
    kills = []
    if max(pe.values()) >= PE_TOLERANCE:
        kills.append("P-E VIOLATED — a construction defect, not a result (§8)")
    if cap_rate > CAP_LIMIT:
        kills.append("KZ — the leverage cap binds on more than 5% of sessions (§12)")
    if drag_increment >= COST_DEATH:
        kills.append("DEAD ON COST — the incremental drag reaches 3.31% a year (§6)")
    if abs(beta - 1.0) > BETA_TOLERANCE:
        kills.append("VOID BY KX — |beta - 1| > 0.05 against the base book (§12)")
    return kills


def decide(gap: float, threshold: float, gap_conservative: float, percentile: float,
           control_gap: float) -> str:
    """The table of the docstring. Never called on an arm a pre-reading kill has settled."""
    values = (gap, threshold, gap_conservative, percentile, control_gap)
    if not all(np.isfinite(v) for v in values):
        return "NOT FINITE — no verdict"
    if gap <= -threshold:
        return "THE SWITCH LOSES by more than the sample resolves => C1 refuted, level C falls"
    if gap < threshold:
        return "BELOW THE THRESHOLD => UNDERPOWERED, never a pass (KC1); level C falls"
    if np.sign(gap_conservative) != np.sign(gap):
        return "UNDECIDED — the sign moves between the headline and conservative columns (§6)"
    if percentile < PLACEBO_PERCENTILE:
        return "NOT DISTINGUISHED from a content-free switch at the same clock (P1); C falls"
    if gap <= control_gap:
        return "REFUSED BY KY — the one-line volatility switch does at least as well; C falls"
    return "C1 SURVIVES KC1, §6, P1 AND KY — P2 and the five folds are now owed"


# ---------------------------------------------------------------------------
def gate_table(panel: str) -> dict[str, dict[str, tuple[float, float, int]]]:
    prices = pd.read_parquet(CACHE / f"{panel}.parquet").loc[SAMPLE_START:]
    books = gate_books(prices)
    held = (reversal_exposure(prices) * prices.pct_change()).sum(axis=1)
    books["as the device holds it"] = held
    out: dict[str, dict[str, tuple[float, float, int]]] = {}
    for name, book in books.items():
        live = active_window(book)
        periods = {
            "2016-2026": live.loc[GATE_START:],
            "before 2016": live.loc[: GATE_START - pd.Timedelta(days=1)],
            "whole sample": live,
        }
        out[name] = {
            label: (sharpe(part.to_numpy()), hac_t(part.to_numpy()), len(part))
            for label, part in periods.items()
        }
    return out


def log_gate_once(config: dict, metrics: dict) -> bool:
    """C0 is a primary of the tree and was never logged. Log it on the first run only."""
    register = trials.read()
    if not register.empty and trials.config_hash(config) in set(register["config_hash"]):
        return False
    trials.log("ahl_level_c", config, metrics)
    return True


def build() -> dict:
    prices = pd.read_parquet(CACHE / f"{PANEL}.parquet").loc[SAMPLE_START:]
    returns = prices.pct_change()
    state, _, breaks = build_state(prices)

    built = vol_targeted_book(prices)
    multiplier = built["multiplier"]
    trend = base_exposure(prices).mul(multiplier, axis=0)
    if not np.allclose(trend.to_numpy(), built["weights"].to_numpy(), atol=1e-12, rtol=0.0):
        raise SystemExit("the base rebuilt here is not the committed M3 book")
    reversal = reversal_exposure(prices).mul(multiplier, axis=0)

    live = active_window(built["returns"]).index
    usable = state.notna() & pd.Series(prices.index.isin(live), index=prices.index)
    dates = prices.index[usable]
    first, last = prices.index.get_loc(dates[0]), prices.index.get_loc(dates[-1])
    if last - first + 1 != len(dates) or first == 0:
        raise SystemExit("the usable sessions are not one contiguous block after burn-in")

    rate = cash_rate_daily(prices.index)
    window = slice(first, last + 1)
    pieces = {
        "dates": dates,
        "state": state.to_numpy(float)[window],
        "control_state": volatility_state(prices).to_numpy(float)[window],
        "trend": trend.to_numpy(float)[window],
        "reversal": reversal.to_numpy(float)[window],
        "previous": trend.to_numpy(float)[first - 1],
        "returns": returns.to_numpy(float)[window],
        "rate": rate.to_numpy(float)[window],
        "cash": np.array([c in FUNDED_ON_CASH for c in prices.columns]),
        "bps": {c: (cost_bps(prices.columns, column=c) / 10_000.0).to_numpy(float)
                for c in COST_COLUMNS},
        "cap_rate": float(built["cap_binds"].reindex(dates).mean()),
        "breaks": breaks,
        "columns": prices.columns,
    }
    # The fast path must be the committed path: the base, net of headline costs, against
    # run_m3_evaluation.net_excess on the same sessions.
    committed = net_excess(
        built["returns"].reindex(live), built["weights"].reindex(live),
        cash_rate_daily(live), column="headline",
    ).reindex(dates).to_numpy(float)
    fast = net_returns(pieces["trend"], pieces["previous"], pieces["returns"],
                       pieces["bps"]["headline"], pieces["cash"], pieces["rate"])
    if not np.allclose(fast, committed, atol=1e-12, rtol=0.0):
        raise SystemExit("the array path does not reproduce run_m3_evaluation.net_excess")
    return pieces


def arm_net(pieces: dict, state: np.ndarray, column: str) -> np.ndarray:
    weights = switched_weights(state, pieces["trend"], pieces["reversal"])
    return net_returns(weights, pieces["previous"], pieces["returns"],
                       pieces["bps"][column], pieces["cash"], pieces["rate"])


def base_net(pieces: dict, column: str) -> np.ndarray:
    return net_returns(pieces["trend"], pieces["previous"], pieces["returns"],
                       pieces["bps"][column], pieces["cash"], pieces["rate"])


def main() -> None:
    read_the_answer = "--read" in sys.argv

    print(RULE)
    print("AHL LEVEL C — FADE THE 5-DAY MOVE IN A DETECTED CONSOLIDATION")
    print(RULE)

    # ------------------------------------------------------------------ C0
    print(f"\n{RULE}\n0.  THE GATE C0 — unconditional, gross of costs, read on 2026-09-22\n")
    print("   The figure published that day (+0.067, t 0.22) has no committed code and is")
    print("   not reproduced by any admissible construction: scripts/audit_ahl_c0_gate.py.")
    print("   The gate of record is the first row below.\n")
    gate = gate_table(PANEL)
    print(f"   {'leg R, gross of costs':<30}{'2016-2026':>16}{'before 2016':>16}"
          f"{'whole sample':>16}")
    for name, row in gate.items():
        cells = "".join(f"{s:>+9.3f} t{t:>+5.2f}" for s, t, _ in row.values())
        print(f"   {name:<30}{cells}")
    sensitivity = gate_table(SENSITIVITY_PANEL)
    record = "own 10% target (the gate)"
    s_gate, t_gate, n_gate = gate[record]["2016-2026"]
    s_sens, t_sens, _ = sensitivity[record]["2016-2026"]
    print(f"\n   declared sensitivity panel ({SENSITIVITY_PANEL}), the gate's own row:")
    print(f"   {'2016-2026':<30}{s_sens:>+9.3f} t{t_sens:>+5.2f}")
    print(f"\n   sessions in the gate window: {n_gate:,}")

    if not np.isfinite(s_gate):
        print(f"\n   THE GATE IS NOT FINITE. No verdict.\n{RULE}")
        return
    logged = log_gate_once(
        {
            "test": "C0",
            "prespec": "docs/PRESPEC_AHL.md, LOCKED 92e4e9e",
            "panel": PANEL,
            "sample_start": str(SAMPLE_START.date()),
            "gate_window": f"{GATE_START.date()} to the end of the panel",
            "leg": "-sign(P[t]/P[t-5]-1), cross-sectionally demeaned, x 0.10/sigma63 cap 3, "
                   "lag 1, own 10% target (vehicle.portfolio_scalar), gross of costs",
        },
        {
            "sharpe": s_gate,
            "t_lag6": t_gate,
            "sessions": n_gate,
            "sharpe_sensitivity_panel": s_sens,
            "sharpe_published_2026_09_22": 0.067,
            "verdict": "PASSES TO THE LETTER" if s_gate > 0 else "KC0",
            "note": "first reading 2026-09-22 by uncommitted code, never logged; this row "
                    "is the committed recomputation",
        },
    )
    print(f"   register: {'C0 logged' if logged else 'C0 already logged, nothing written'}")
    if s_gate <= 0:
        print("\n   => KC0. The unconditional premium is not positive: level C is dead and")
        print(f"      the tree closes. C1 is not built.\n{RULE}")
        return
    print("\n   => C0 passes, to the letter: positive, and its t says how little that is.")
    if s_sens <= 0:
        print("      On the declared sensitivity panel the same row is not positive.")

    # ------------------------------------------------------------------ C1
    pieces = build()
    dates, state = pieces["dates"], pieces["state"]
    years = (dates.max() - dates.min()).days / 365.25
    switches = int((np.diff(state) != 0).sum())
    print(f"\n{RULE}\n1.  THE INSTRUMENT OF C1 — exposures and second moments, no mean read\n")
    print(f"   sample      {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}, "
          f"{len(dates):,} usable sessions, {len(pieces['columns'])} instruments")
    print(f"   state A     BOCPD hazard 1/250, {pieces['breaks']} changepoints, "
          f"{pieces['breaks'] / years:.2f} a year (level A read 244 and 12.81)")
    print(f"               trending on {float((state == 1.0).mean()):.1%} of sessions; "
          f"{switches} state changes after the dwell, {switches / years:.2f} a year")

    arm_weights = switched_weights(state, pieces["trend"], pieces["reversal"])
    empty = int((np.abs(pieces["reversal"]).sum(axis=1) == 0).sum())
    pe = exposure_gaps(arm_weights, pieces["trend"])
    print(f"   P-E         relative gap in gross, arm against base: mean {pe['mean']:.2e}, "
          f"median {pe['median']:.2e}, p95 {pe['p95']:.2e}  (limit {PE_TOLERANCE})")
    print(f"               sessions on which leg R is empty (every 5-session move of one "
          f"sign): {empty}")
    print(f"   KZ          the cap binds on {pieces['cap_rate']:.2%} of sessions "
          f"(limit {CAP_LIMIT:.0%})")

    turn_base = annual_turnover(pieces["trend"], pieces["previous"])
    turn_arm = annual_turnover(arm_weights, pieces["previous"])
    print(f"\n   turnover    base {turn_base:.1f}x a year, arm {turn_arm:.1f}x, "
          f"increment {turn_arm - turn_base:+.1f}x ({turn_arm / turn_base - 1:+.0%})")
    drags = {}
    for column in COST_COLUMNS:
        d_base = annual_drag(pieces["trend"], pieces["previous"], pieces["bps"][column])
        d_arm = annual_drag(arm_weights, pieces["previous"], pieces["bps"][column])
        drags[column] = d_arm - d_base
        print(f"   cost, {column:<13} base {d_base:.2%} a year, arm {d_arm:.2%}, increment "
              f"{d_arm - d_base:+.2%} = {(d_arm - d_base) / VOL_TARGET:.3f} of Sharpe at the "
              f"10% target")
    increment = turn_arm - turn_base
    if increment > 0:
        print(f"   §6          death line {COST_DEATH:.2%} a year; the arm dies at "
              f"{COST_DEATH / increment * 1e4:.2f} bp blended round trip; it pays "
              f"{drags['headline'] / increment * 1e4:.2f} bp at the headline schedule")

    net_base, net_arm = base_net(pieces, "headline"), arm_net(pieces, state, "headline")
    vol_base = float(net_base.std(ddof=1) * np.sqrt(PERIODS))
    vol_arm = float(net_arm.std(ddof=1) * np.sqrt(PERIODS))
    covariance = np.cov(net_arm, net_base, ddof=1)
    beta = float(covariance[0, 1] / covariance[1, 1])
    correlation = float(np.corrcoef(net_arm, net_base)[0, 1])
    print(f"\n   volatility  base {vol_base:.2%}, arm {vol_arm:.2%} under the base's own "
          f"multiplier")
    print(f"   KX          beta of the arm on the base {beta:+.3f}, correlation "
          f"{correlation:+.3f}  (limit |beta - 1| <= {BETA_TOLERANCE})")

    rng = np.random.default_rng(20261128)
    print(f"\n   {'mean block':>11} {'se':>10} {'MDE raw':>10} {'MDE corrected':>15}")
    readings = []
    n = len(dates)
    for block in BLOCKS:
        draws = np.empty(DRAWS)
        for d in range(DRAWS):
            idx = stationary_indices(n, block, rng)
            draws[d] = sharpe(net_arm[idx]) - sharpe(net_base[idx])
        se = float(np.nanstd(draws, ddof=1))
        readings.append(Z_MDE * se * TREE_CORRECTION)
        print(f"   {block:>11} {se:>10.5f} {Z_MDE * se:>10.4f} {readings[-1]:>15.4f}")
    sharpe_base = sharpe(net_base)
    offsets = rng.integers(PERIODS, n - PERIODS, size=ROTATIONS)
    null = np.array([
        sharpe(arm_net(pieces, np.roll(state, int(o)), "headline")) - sharpe_base
        for o in offsets
    ])
    sd_null = float(np.nanstd(null, ddof=1))
    readings.append(Z_MDE * sd_null * TREE_CORRECTION)
    print(f"\n   rotation null (P1), {ROTATIONS} draws: sd {sd_null:.5f}, MDE corrected "
          f"{readings[-1]:.4f}")
    print("   its centre is what a content-free switch earns; it belongs to the reading")

    checks = [*readings, *pe.values(), *drags.values(), beta, pieces["cap_rate"], vol_arm]
    if any(not np.isfinite(v) for v in checks):
        print("\n   A READING IS NOT FINITE. No verdict: a broken instrument is not an")
        print("   undecidable question, and letting it read as one is the failure this")
        print(f"   programme keeps finding in its own work.\n{RULE}")
        return

    threshold = max(LOCKED_BAR, *readings)
    print(f"\n   locked bar, §11                      {LOCKED_BAR:.3f}")
    print(f"   widest reading of this pair          {max(readings):.4f}")
    print(f"   decision threshold T                 {threshold:.4f}")
    if threshold > LOCKED_BAR:
        print("   UNDERPOWERED IN ADVANCE, as §9 declared, and by more than it declared:")
        print(f"   the pair resolves {threshold:.2f} of Sharpe, not {LOCKED_BAR}.")

    kills = pre_reading_kills(pe, pieces["cap_rate"], drags["headline"], beta)
    print(f"\n{RULE}\n2.  THE CRITERION\n")
    if kills:
        for kill in kills:
            print(f"   {kill}")
        print("\n   => C1 IS NOT READ. The locked text gives the arm its verdict whatever it")
        print("      reads, so a reading could change nothing that is written. Zero trials.")
        print(f"      Level C falls and the tree closes at level D.\n{RULE}")
        return
    print("   No rule of the locked text settles the arm before a reading. C1 is read,")
    print("   once, and labelled by the table of the docstring.")

    if not read_the_answer:
        print(f"\n{RULE}\n3.  C1 NOT READ\n")
        print("   Printing the statistic is C1, and C1 is a trial against")
        print("   data/trials.parquet. Re-run with --read, once, to spend it.")
        print(f"\n{RULE}")
        return

    read(pieces, net_base, net_arm, threshold, null, beta, drags)


def read(pieces: dict, net_base: np.ndarray, net_arm: np.ndarray, threshold: float,
         null: np.ndarray, beta: float, drags: dict[str, float]) -> None:
    state = pieces["state"]
    config = {
        "test": "C1",
        "prespec": "docs/PRESPEC_AHL.md, LOCKED 92e4e9e",
        "panel": PANEL,
        "sample_start": str(SAMPLE_START.date()),
        "state": "level A's: BOCPD on ER63, segment mean vs expanding median (756), dwell 21",
        "device": "S when trending, R when consolidating; R demeaned across the instruments "
                  "the base holds, at the base's gross; the base's multiplier on both",
        "statistic": "Sharpe(arm) - Sharpe(base), net headline, excess of cash",
    }
    register = trials.read()
    if not register.empty and trials.config_hash(config) in set(register["config_hash"]):
        print(f"\n   C1 IS ALREADY IN THE REGISTER. A second reading is refused.\n{RULE}")
        return

    gaps = {
        column: sharpe(arm_net(pieces, state, column)) - sharpe(base_net(pieces, column))
        for column in COST_COLUMNS
    }
    gap = gaps["headline"]
    percentile = float((null < gap).mean())
    control = (sharpe(arm_net(pieces, pieces["control_state"], "headline"))
               - sharpe(net_base))
    t_difference = hac_t(net_arm - net_base)

    print(f"\n{RULE}\n3.  C1 — THE TRIAL\n")
    print(f"   gap, net headline        {gap:+.4f} of Sharpe   (HAC lag 6 t of the daily "
          f"difference {t_difference:+.2f})")
    print(f"   conservative / stress    {gaps['conservative']:+.4f} / {gaps['stress']:+.4f}")
    print(f"   decision threshold T     {threshold:.4f}")
    print(f"   rotation null (P1)       centred at {np.nanmean(null):+.4f}; the gap sits at "
          f"its {percentile:.1%} percentile")
    print(f"   KY, the volatility switch {control:+.4f}")
    print("   stated direction         positive")

    verdict = decide(gap, threshold, gaps["conservative"], percentile, control)
    print(f"\n   => {verdict}")

    print(f"\n{RULE}\n4.  DECOMPOSITION — the mechanism, measured rather than inferred\n")
    mean_base, mean_arm = net_base.mean() * PERIODS, net_arm.mean() * PERIODS
    sd_base = net_base.std(ddof=1) * np.sqrt(PERIODS)
    sd_arm = net_arm.std(ddof=1) * np.sqrt(PERIODS)
    print(f"   {'':26}{'base':>12}{'arm':>12}")
    print(f"   {'net excess return a year':26}{mean_base:>12.2%}{mean_arm:>12.2%}")
    print(f"   {'volatility':26}{sd_base:>12.2%}{sd_arm:>12.2%}")
    print(f"   gap at the base's volatility (the numerator alone)  "
          f"{(mean_arm - mean_base) / sd_base:+.4f}")
    print(f"   incremental cost at the headline schedule           "
          f"{drags['headline']:+.2%} a year")
    zero = np.zeros_like(pieces["bps"]["headline"])
    for label, mask in (("consolidating", state == 0.0), ("trending", state == 1.0)):
        leg = net_returns(pieces["reversal"], pieces["previous"], pieces["returns"], zero,
                          pieces["cash"], np.zeros_like(pieces["rate"]))[mask]
        own = net_returns(pieces["trend"], pieces["previous"], pieces["returns"], zero,
                          pieces["cash"], np.zeros_like(pieces["rate"]))[mask]
        print(f"   {label:<14} sessions {int(mask.sum()):>5,}: leg R gross Sharpe "
              f"{sharpe(leg):+.3f}, leg S gross Sharpe {sharpe(own):+.3f}")

    trials.log(
        "ahl_level_c",
        config,
        {
            "sharpe": sharpe(net_arm),
            "sharpe_base": sharpe(net_base),
            "gap": gap,
            "gap_conservative": gaps["conservative"],
            "gap_stress": gaps["stress"],
            "threshold": threshold,
            "t_difference_lag6": t_difference,
            "rotation_percentile": percentile,
            "rotation_centre": float(np.nanmean(null)),
            "control_gap": control,
            "beta": beta,
            "drag_increment_headline": drags["headline"],
            "sessions": int(len(net_base)),
            "verdict": verdict,
        },
    )
    print(f"\n   logged to data/trials.parquet ({trials.summary()['n_distinct']} distinct)")
    print(f"\n{RULE}")


if __name__ == "__main__":
    main()
