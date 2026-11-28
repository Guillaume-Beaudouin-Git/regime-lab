"""AHL level C — in a detected consolidation, fade the 5-day move. C0 gates, C1 closes.

The construction is frozen in `docs/PRESPEC_AHL.md` §4, §5 and §10, locked at `6a3e41b`
(`92e4e9e` before the history rewrite of 2026-10-29, `docs/COMMIT_MAP.md`):

    leg R        -sign(P[t] / P[t-5] - 1), cross-sectionally demeaned
    leg S        sign(P[t-21] / P[t-252] - 1), the base book of `extensions/trend.py`
    state A      level A's, unchanged: BOCPD on ER63, the segment's posterior mean against
                 its expanding median, 21-session dwell, lagged one session
    the device   in the trending state every instrument carries S; in the consolidating
                 state it carries R. Signal at T-1

C0 asks whether the unconditional reversal premium, gross of costs, is positive over
2016-2026. KC0: at or below zero, level C is dead and the tree closes. C1, only if C0
passes, asks whether the consolidating state improves the reversal leg by at least the
MDE, "same placebos, same correction". KC1 is "as KA2": a portfolio gap in net excess
Sharpe below 0.331 is UNDERPOWERED, reported as such, never a pass. §9 declares C1
underpowered in advance and lists it as reported, never as the gate.

THE GATE, AND WHAT HAPPENED TO IT. C0 was read on 2026-09-22 (+0.067 of gross Sharpe,
t 0.22) by a script that was never committed and is not in the rescued scratchpad: only
its printed output survives, and that file is dated 12:50, twelve minutes BEFORE the lock
was committed at 13:02. The lock's sentence "no statistic of the tree has been read" is
therefore not true of C0; its criterion, "gross and positive over 2016-2026", had been
in the plan since the night before. `scripts/audit_ahl_c0_gate.py` runs the constructions
the frozen text admits, and their neighbours. None returns the three published figures
together; the 2016-2026 one alone is returned on the sensitivity panel (wording corrected
after the reading, 2026-11-28: the first version said no construction returned it).

The gate is therefore recomputed here from the frozen text. That is a deviation from the
reading of record, declared in `docs/PROTOCOL_FREEZE.md`, and it is not blind: the audit
was run before this file was written, so the value of the row below was already known
(positive, with a t under one). The row is nevertheless the one the text forces and not
one chosen among those seen: §4 defines the leg and §5 the construction around it.

    the gate     leg R standing alone in the §5 construction: the demeaned sign times
                 0.10 / sigma_63 capped at 3.0, lagged one session, the whole book at
                 its own 10% volatility target by `vehicle.portfolio_scalar`. Gross of
                 costs. 2016-01-01 to the end of the panel
    its t        HAC lag 6 on the daily return, the hard rule

The same book with gross pinned to one, with no portfolio scaling, and at the base's
gross are printed beside it, with the periods outside the gate. They are unconditional,
they are not among §11's declared sensitivities, and they are printed for the record
and not chosen between. §11's sensitivity panel is printed for the gate's own row.

THE OPERATIONALISATION OF C1. §10 names the question and not the statistic, so everything
below was fixed in this file, and committed, before any number of C1 existed. Where a
choice was open, the one inherited from committed code was taken.

    the base     the M3 headline book of `extensions/vehicle.py` on the 46 instruments,
                 the committed construction, exactly as levels A and B read it
    leg R held   on a session, the demeaned sign is taken across the instruments the
                 base holds on that session, scaled by the same 0.10 / sigma_63, then
                 rescaled so that its gross equals the gross the base carries on that
                 session. §10 writes the same step for level B: "renormalised to the
                 same gross so P-E holds". A demeaned sign has less gross than a sign,
                 by about 1 - m^2 where m is the share-weighted balance of up and down
                 moves, so without this step P-E fails by construction. Its cost is
                 concentration: on a session where nearly every instrument moved the
                 same way, the few that did not carry the whole gross, each well above
                 its own 0.10 / sigma_63. The instrument prints how far that goes. The
                 per-instrument risk scale is therefore NOT untouched at this level
    the arm      the base's own exposure on trending sessions, leg R on consolidating
                 ones, both multiplied by THE BASE'S portfolio multiplier. The device
                 changes the sign pattern and nothing else: gross exposure is identical
                 to the base's session by session, so P-E holds by construction and not
                 by tolerance. The price is that the arm is not itself held at a 10%
                 volatility: §13's daily targeting holds for the base and is inherited,
                 not re-applied. The arm's volatility is an outcome; it is printed, and
                 a Sharpe gap is split into its mean and its volatility parts, because
                 a gain through the denominator is not a gain. Declared as a conflict
                 between two locked rules in `docs/PROTOCOL_FREEZE.md`
    C1           Sharpe(arm) - Sharpe(base), net of headline costs and in excess of
                 cash, over the sessions where state A exists. Stated direction:
                 positive. The conservative and stress columns are printed beside it
    its MDE      by the procedure §9 fixes and levels A and B applied: stationary block
                 bootstrap over dates, both arms on the same index path, blocks 21 / 63
                 / 126; plus the P1 null, which rotates the state circularly against
                 the dates and rebuilds, re-costs and re-funds the arm on each draw.
                 MDE = (1.960 + 0.842) x sd x 1.346. "Same correction" is applied to
                 the MDE; the P1 percentile is read at 95%, uncorrected
    threshold    T = the largest of 0.331, the bar §11 locks, and the four readings.
                 0.331 was derived for an arm correlated 0.88 to 0.93 with the base; an
                 arm that swaps trend for reversal is not, and a bar the pair cannot
                 resolve is not a bar
    P-B          the regression of the arm on the base, HAC lag 6: alpha, beta and the
                 t of alpha, as §8 makes mandatory for every conditioned arm
    KY           §8's parameter-free control is the dynamic volatility target, and the
                 base of this study already is one: beating it is what a positive gap
                 means, so the lock's KY is implied by clearing T. ADDED here, because
                 the known killer of this programme is volatility: the same switch
                 driven by the cross-sectional median of 63-session volatility against
                 its expanding median (756 minimum), same dwell and lag, in BOTH
                 directions (reversal above the median, and reversal below it). An arm
                 that clears T and does not beat the better of the two is refused. Their
                 occupancy and state changes are printed by the instrument
    five folds   the usable sessions cut into five consecutive blocks of equal length,
                 fixed here; the gap is printed in each
    P2           owed by an arm that clears T, and only by it, as specified now: the 46
                 return series resampled jointly over dates by stationary bootstrap,
                 mean block 63, prices rebuilt, state A and both legs re-derived on
                 them, 400 draws; the observed gap must exceed their 95th percentile

WHAT THE LOCKED TEXT SETTLES WITHOUT READING A RETURN. Each is measured by the instrument,
from exposures and second moments only, and printed before any mean:

    P-E, §8      relative gap in mean, median and p95 gross between arm and base below
                 0.02. Blocking: a violation is a construction defect, the run stops
                 there and nothing is concluded
    KZ, §12      the leverage cap binding on more than 5% of sessions is a design
                 failure: "the construction is rebuilt and the pre-cap result published
                 alongside". This script stops there and concludes nothing
    cost, §6     "the hypothesis is dead on cost when the incremental drag reaches the
                 tree-corrected MDE of 0.331 Sharpe, i.e. 3.31%/year". The two figures
                 are the same thing only at a 10% volatility, which the arm does not
                 have. The incremental drag is therefore computed in both units, the
                 arm's cost minus the base's in per cent a year and each cost over its
                 own book's volatility in Sharpe, with no return in either, and the arm
                 is dead on cost only if BOTH reach the line
    KX, §12      "|beta - 1| > 0.05 against the base book => the arm is void, whatever it
                 reads". Beta is a second moment of the two return series; the alpha of
                 that regression is not computed before the reading

THE CRITERION. Written before any number of the instrument existed, and amended once,
still before any number existed, after an independent review of the first version
(`219859a`), which said that an arm settled in advance would not be read. The review's
objection is kept: §9 lists C1 as reported, §8 makes alpha and beta mandatory for every
conditioned arm, and C1 is one of the six primaries whether it is read or not, so not
reading it is itself a deviation and saves nothing.

    If the arm is dead on cost by §6 or void by KX, its verdict is FIXED AT THAT POINT,
    before any mean is read, in the words of the locked text: "whatever it reads". C1
    is then read all the same, once, and the reading is printed under that verdict as a
    description. It cannot lift it: no reading of a dead or void arm is a pass.

    If neither fires, C1 is read once and labelled by the table below.

    Declared expectation, from arithmetic and not from data. The sign of a 5-session
    return flips on about a fifth of sessions, against 6.9 flips a YEAR for the base's
    signal (§1 Q3), and a flip trades twice the position: on consolidating sessions the
    arm should turn over some 400 times a year. Consolidating on about half the sample,
    the increment over the base's 58.9 is near +200 a year, 4.5% to 6.5% a year at the
    2.3 to 2.9 bp blended rate of §6 (the upper figure is a slip: 200 x 2.9 bp is 5.8%),
    against a death line of 3.31%. Beta should sit near the trending share of the
    sample, about 0.5, not near 1: an arm that holds a market-neutral leg half the time
    cannot have a beta of one on the book it replaces, so KX voided C1 on the day the
    lock was written, and the measurement only says by how much. And with a correlation
    near 0.6 between the arms, T should come out near 0.7 to 0.9, more than twice the
    0.331 that §9 already calls unresolvable. **The expected outcome: DEAD ON COST and
    VOID BY KX, both before the reading, and underpowered besides.**

    Seen AFTER the criterion and the expectation were written (first run of the
    instrument, 2026-11-28, code at `faec86d`, output in
    `docs/artifacts/ahl/c1_instrument.txt`). The gate of record reads +0.253 of gross
    Sharpe over 2016-2026, t 0.84, on 2,788 sessions; on §11's sensitivity panel the
    same row reads +0.069, t 0.22. C0 passes to the letter. The instrument: 4,969
    usable sessions, the same state as level A (244 changepoints, trending 47.5%), 128
    state changes after the dwell. P-E holds to 2e-16 and the cap never binds. The
    rescaling of leg R is mild in the median (1.05) and reaches 2.59; one instrument
    exceeds three times its own risk scale on 18 of 2,607 consolidating sessions, 4.50
    at most. Turnover 267.4 a year against 57.7 for the base, +209.7. Incremental cost
    at the headline schedule +6.07% a year and +0.590 of Sharpe, against a death line
    of 3.31% and 0.331: the arm dies at 1.58 bp blended and pays 2.90. Beta +0.572,
    correlation +0.583, volatility 10.34% against 10.54%. Readings 0.851 / 0.856 /
    0.865 at blocks 21 / 63 / 126 and 0.611 for the rotation null, so T = 0.865, 2.6
    times the locked 0.331. **The arm is DEAD ON COST and VOID BY KX, fixed before any
    mean was read, and underpowered besides: every part of the expectation held.**
    Nothing above is changed in the light of these figures.

THE TABLE, for the reading:

    a value not finite              no verdict; nothing is logged, the trial is not spent
    gap >= T                        C1 clears KC1, and must then survive, in this order:
                                    the conservative column keeping the sign (§6, else
                                    UNDECIDED); the 95th percentile of the P1 null (else
                                    not distinguished from a content-free switch); KY
                                    (else REFUSED)
    -T < gap < T                    UNDERPOWERED, never a pass (KC1)
    gap <= -T                       the switch loses by more than the sample resolves

    In every case but a survivor that was not settled in advance, level C falls and the
    tree closes at level D (§14).

**The discipline is mechanical, as at levels A and B.** Plain, this script prints the
gate, which is logged to the register once, and measures the instrument; it prints no
statistic of C1. `--read` reads C1, a trial: the row is written to `data/trials.parquet`
BEFORE anything is printed, so a reading that was seen is a reading that was logged. It
refuses when a value is not finite, and when a C1 row is already in the register.

Usage:
    .venv/bin/python scripts/run_ahl_level_c.py            # gate and instrument
    .venv/bin/python scripts/run_ahl_level_c.py --read     # C1, a trial, once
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

FAMILY = "ahl_level_c"
PRESPEC = "docs/PRESPEC_AHL.md, LOCKED 6a3e41b (92e4e9e before the 2026-10-29 rewrite)"
SAMPLE_START = pd.Timestamp("2003-07-17")   # settled 2026-09-23, strict reading
GATE_START = pd.Timestamp("2016-01-01")     # KC0: "gross over 2016-2026"
PANEL = "trend_universe_m1"
SENSITIVITY_PANEL = "trend_universe_m1_verified"   # §11, reported and not chosen between
INSTRUMENTS = 46                            # §3
REVERSAL_LOOKBACK = 5
VOL_WINDOW = 63
MEDIAN_MIN = 756
DRAWS = 2_000
ROTATIONS = 400
BLOCKS = (21, 63, 126)
FOLDS = 5
PERIODS = 252
Z_MDE = 1.959964 + 0.841621
TREE_CORRECTION = 1.346        # Holm-Bonferroni over the six primary tests, PRESPEC §11
LOCKED_BAR = 0.331             # PRESPEC §11, portfolio MDE, block 126, tree-corrected
PE_TOLERANCE = 0.02            # PRESPEC §8, P-E
BETA_TOLERANCE = 0.05          # PRESPEC §12, KX
CAP_LIMIT = 0.05               # PRESPEC §12, KZ
COST_DEATH = 0.0331            # PRESPEC §6: "3.31%/year"
COST_DEATH_SHARPE = 0.331      # PRESPEC §6: "0.331 Sharpe"
COST_COLUMNS = ("headline", "conservative", "stress")
PLACEBO_PERCENTILE = 0.95
GATE_OF_RECORD = "own 10% target (the gate)"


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


def reversal_pieces(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Leg R as the device holds it: across the instruments the base holds, at the same
    risk scale, rescaled to the base's gross on each session, lagged one session.

    Also returns what the rescaling does, lagged the same way: the ratio applied on each
    session, and the largest exposure any one instrument carries as a multiple of its
    own 0.10 / sigma_63."""
    scale = risk_scale(prices)
    base = tsmom_signal(prices) * scale
    held = base.notna() & base.ne(0.0)
    raw = reversal_signal(prices, held) * scale
    ratio = base.where(held).abs().sum(axis=1) / raw.abs().sum(axis=1).replace(0.0, np.nan)
    matched = raw.mul(ratio, axis=0)
    multiple = (matched.abs() / scale).max(axis=1)
    return matched.shift(1).fillna(0.0), ratio.shift(1), multiple.shift(1)


def reversal_exposure(prices: pd.DataFrame) -> pd.DataFrame:
    return reversal_pieces(prices)[0]


def gate_books(prices: pd.DataFrame) -> dict[str, pd.Series]:
    """Leg R standing alone, gross of costs: the gate of record and its two neighbours."""
    returns = prices.pct_change()
    scale = risk_scale(prices)
    raw = (reversal_signal(prices, scale.notna()) * scale).shift(1).fillna(0.0)
    unscaled = (raw * returns).sum(axis=1)
    multiplier, _ = portfolio_scalar(unscaled)
    pinned = raw.div(raw.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    return {
        GATE_OF_RECORD: (raw.mul(multiplier, axis=0) * returns).sum(axis=1),
        "gross pinned to one": (pinned * returns).sum(axis=1),
        "no portfolio scaling": unscaled,
    }


def volatility_state(prices: pd.DataFrame, *, reversal_when_high: bool) -> pd.Series:
    """The added control: 1 (carry S) or 0 (carry R) from the cross-sectional median of
    63-session volatility against its expanding median. Same dwell and same one-session
    lag as state A. `reversal_when_high` picks the direction; both are run."""
    vol = (prices.pct_change().rolling(VOL_WINDOW).std() * np.sqrt(PERIODS)).median(axis=1)
    median = vol.expanding(MEDIAN_MIN).median()
    calm = vol <= median
    raw = (calm if reversal_when_high else ~calm).astype(float).where(median.notna())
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
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(PERIODS)) if sd > 0 else float("nan")


def hac_t(x: np.ndarray, lags: int = 6) -> float:
    if len(x) < 30:
        return float("nan")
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


def construction_defects(pe: dict[str, float], cap_rate: float) -> list[str]:
    """P-E and KZ. Neither is a verdict on the hypothesis: the run stops."""
    defects = []
    if not all(np.isfinite(v) for v in pe.values()) or max(pe.values()) >= PE_TOLERANCE:
        defects.append("P-E VIOLATED — a construction defect, not a result (§8)")
    if not np.isfinite(cap_rate) or cap_rate > CAP_LIMIT:
        defects.append("KZ — the cap binds on more than 5% of sessions: rebuild (§12)")
    return defects


def settled_in_advance(drag_increment: float, drag_increment_sharpe: float,
                       beta: float) -> list[str]:
    """What the locked text settles "whatever it reads". Cost needs both units."""
    settled = []
    if drag_increment >= COST_DEATH and drag_increment_sharpe >= COST_DEATH_SHARPE:
        settled.append("DEAD ON COST (§6)")
    if abs(beta - 1.0) > BETA_TOLERANCE:
        settled.append("VOID BY KX (§12)")
    return settled


def decide(gap: float, threshold: float, gap_conservative: float, percentile: float,
           control_gap: float) -> str:
    """The table of the docstring."""
    values = (gap, threshold, gap_conservative, percentile, control_gap)
    if not all(np.isfinite(v) for v in values):
        return "NOT FINITE — no verdict"
    if gap <= -threshold:
        return "THE SWITCH LOSES by more than the sample resolves"
    if gap < threshold:
        return "BELOW THE THRESHOLD => UNDERPOWERED, never a pass (KC1)"
    if np.sign(gap_conservative) != np.sign(gap):
        return "UNDECIDED — the sign moves between the headline and conservative columns (§6)"
    if percentile < PLACEBO_PERCENTILE:
        return "NOT DISTINGUISHED from a content-free switch at the same clock (P1)"
    if gap <= control_gap:
        return "REFUSED BY KY — a one-line volatility switch does at least as well"
    return "C1 SURVIVES KC1, §6, P1 AND KY — P2 is now owed"


def final_verdict(settled: list[str], label: str) -> str:
    """A reading cannot lift a verdict fixed before it."""
    if label.startswith("NOT FINITE"):
        return label
    if settled:
        return (" and ".join(settled) + ", fixed before the reading; the reading itself: "
                + label + ". Never a pass. Level C falls")
    if label.startswith("C1 SURVIVES"):
        return label
    return label + ". Level C falls"


def in_register(test: str) -> bool:
    """Is this primary of level C already logged? Matched on the family and the test
    name, not on the exact wording of a configuration."""
    register = trials.read()
    if register.empty or "family" not in register or "config" not in register:
        return False
    rows = register[register["family"] == FAMILY]
    return bool(rows["config"].astype(str).str.contains(f'"test": "{test}"', regex=False).any())


# ---------------------------------------------------------------------------
def gate_table(panel: str) -> dict[str, dict[str, tuple[float, float, int]]]:
    prices = pd.read_parquet(CACHE / f"{panel}.parquet").loc[SAMPLE_START:]
    books = gate_books(prices)
    books["at the base's gross, unlevered"] = (
        reversal_exposure(prices) * prices.pct_change()
    ).sum(axis=1)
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


def build() -> dict:
    prices = pd.read_parquet(CACHE / f"{PANEL}.parquet").loc[SAMPLE_START:]
    if prices.shape[1] != INSTRUMENTS:
        raise SystemExit(f"the panel holds {prices.shape[1]} instruments, §3 says {INSTRUMENTS}")
    returns = prices.pct_change()
    state, _, breaks = build_state(prices)
    # build_state returns the state on its own, shorter index. Everything below is
    # addressed by position in the price index, so the state is put on that index first.
    state = state.reindex(prices.index)

    built = vol_targeted_book(prices)
    multiplier = built["multiplier"]
    trend = base_exposure(prices).mul(multiplier, axis=0)
    if not np.allclose(trend.to_numpy(), built["weights"].to_numpy(), atol=1e-12, rtol=0.0):
        raise SystemExit("the base rebuilt here is not the committed M3 book")
    held, ratio, multiple = reversal_pieces(prices)
    reversal = held.mul(multiplier, axis=0)

    live = active_window(built["returns"]).index
    usable = state.notna() & pd.Series(prices.index.isin(live), index=prices.index)
    dates = prices.index[usable.to_numpy()]
    first, last = prices.index.get_loc(dates[0]), prices.index.get_loc(dates[-1])
    if last - first + 1 != len(dates) or first == 0:
        raise SystemExit("the usable sessions are not one contiguous block after burn-in")

    rate = cash_rate_daily(prices.index)
    window = slice(first, last + 1)
    controls = {
        "reversal when volatility is high": volatility_state(prices, reversal_when_high=True),
        "reversal when volatility is low": volatility_state(prices, reversal_when_high=False),
    }
    pieces = {
        "dates": dates,
        "state": state.to_numpy(float)[window],
        "controls": {k: v.reindex(prices.index).to_numpy(float)[window]
                     for k, v in controls.items()},
        "trend": trend.to_numpy(float)[window],
        "reversal": reversal.to_numpy(float)[window],
        "previous": trend.to_numpy(float)[first - 1],
        "returns": returns.to_numpy(float)[window],
        "rate": rate.to_numpy(float)[window],
        "ratio": ratio.to_numpy(float)[window],
        "multiple": multiple.to_numpy(float)[window],
        "cash": np.array([c in FUNDED_ON_CASH for c in prices.columns]),
        "bps": {c: (cost_bps(prices.columns, column=c) / 10_000.0).to_numpy(float)
                for c in COST_COLUMNS},
        "cap_rate": float(built["cap_binds"].reindex(dates).mean()),
        "breaks": breaks,
        "columns": prices.columns,
    }
    if len(pieces["state"]) != len(dates) or np.isnan(pieces["state"]).any():
        raise SystemExit("the state is not aligned on the usable sessions")
    # The fast path must be the committed path: the base, net of headline costs, against
    # run_m3_evaluation.net_excess on the same sessions.
    committed = net_excess(
        built["returns"].reindex(live), built["weights"].reindex(live),
        cash_rate_daily(live), column="headline",
    ).reindex(dates).to_numpy(float)
    fast = base_net(pieces, "headline")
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
    print("   The figures published that day (+0.067, t 0.22 for the gate) have no committed")
    print("   code and are not reproduced together: scripts/audit_ahl_c0_gate.py.")
    print("   The gate of record is the first row below. Gross Sharpe, then HAC lag 6 t.\n")
    gate = gate_table(PANEL)
    print(f"   {'leg R, gross of costs':<32}{'2016-2026':>16}{'before 2016':>16}"
          f"{'whole sample':>16}")
    for name, row in gate.items():
        cells = "".join(f"{s:>+9.3f} t{t:>+5.2f}" for s, t, _ in row.values())
        print(f"   {name:<32}{cells}")
    sensitivity = gate_table(SENSITIVITY_PANEL)
    s_gate, t_gate, n_gate = gate[GATE_OF_RECORD]["2016-2026"]
    s_sens, t_sens, _ = sensitivity[GATE_OF_RECORD]["2016-2026"]
    print(f"\n   declared sensitivity panel ({SENSITIVITY_PANEL}), the gate's own row:")
    print(f"   {'2016-2026':<32}{s_sens:>+9.3f} t{t_sens:>+5.2f}")
    print(f"\n   sessions in the gate window: {n_gate:,}")

    if not all(np.isfinite(v) for v in (s_gate, t_gate, s_sens, t_sens)):
        print(f"\n   THE GATE IS NOT FINITE. No verdict, nothing logged.\n{RULE}")
        return
    if in_register("C0"):
        print("   register: C0 already logged, nothing written")
    else:
        trials.log(
            FAMILY,
            {
                "test": "C0",
                "prespec": PRESPEC,
                "panel": PANEL,
                "sample_start": str(SAMPLE_START.date()),
                "gate_window": f"{GATE_START.date()} to the end of the panel",
                "leg": "-sign(P[t]/P[t-5]-1), cross-sectionally demeaned, x 0.10/sigma63 "
                       "cap 3, lag 1, own 10% target (vehicle.portfolio_scalar), gross",
            },
            {
                "gate_gross_sharpe": s_gate,
                "gate_t_lag6": t_gate,
                "sessions": n_gate,
                "gate_gross_sharpe_sensitivity_panel": s_sens,
                "gate_published_2026_09_22": 0.067,
                "verdict": "PASSES TO THE LETTER" if s_gate > 0 else "KC0",
                "note": "first read 2026-09-22 12:50 by uncommitted code, before the lock "
                        "of 13:02, never logged; this row is the committed recomputation, "
                        "not blind: its value was seen in the audit before it was fixed",
            },
        )
        print("   register: C0 logged")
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
    for name, control in pieces["controls"].items():
        live = control[~np.isnan(control)]
        changes = int((np.diff(live) != 0).sum())
        print(f"   control     {name}: carries S on {float((live == 1.0).mean()):.1%} of "
              f"sessions, {changes} state changes")

    arm_weights = switched_weights(state, pieces["trend"], pieces["reversal"])
    pe = exposure_gaps(arm_weights, pieces["trend"])
    print(f"   P-E         relative gap in gross, arm against base: mean {pe['mean']:.2e}, "
          f"median {pe['median']:.2e}, p95 {pe['p95']:.2e}  (limit {PE_TOLERANCE})")
    print(f"   KZ          the cap binds on {pieces['cap_rate']:.2%} of sessions "
          f"(limit {CAP_LIMIT:.0%})")
    defects = construction_defects(pe, pieces["cap_rate"])
    if defects:
        for defect in defects:
            print(f"\n   {defect}")
        print("\n   The run stops here. Nothing is concluded about the hypothesis, and no")
        print(f"   statistic is computed on a construction that is not the declared one.\n{RULE}")
        return

    consolidating = state == 0.0
    ratio = pieces["ratio"][consolidating]
    multiple = pieces["multiple"][consolidating]
    empty = int((np.abs(pieces["reversal"][consolidating]).sum(axis=1) == 0).sum())
    print("\n   leg R at the base's gross, on consolidating sessions:")
    print(f"               the rescaling ratio: median {np.nanmedian(ratio):.2f}, p95 "
          f"{np.nanpercentile(ratio, 95):.2f}, p99 {np.nanpercentile(ratio, 99):.2f}, max "
          f"{np.nanmax(ratio):.2f}")
    print(f"               the largest position, in multiples of its own 0.10/sigma: median "
          f"{np.nanmedian(multiple):.2f}, p95 {np.nanpercentile(multiple, 95):.2f}, max "
          f"{np.nanmax(multiple):.2f}")
    print(f"               sessions where one instrument exceeds 3x its scale: "
          f"{int((multiple > 3.0).sum())} of {int(consolidating.sum())}; where leg R is "
          f"empty: {empty}")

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

    turn_base = annual_turnover(pieces["trend"], pieces["previous"])
    turn_arm = annual_turnover(arm_weights, pieces["previous"])
    print(f"\n   turnover    base {turn_base:.1f}x a year, arm {turn_arm:.1f}x, "
          f"increment {turn_arm - turn_base:+.1f}x ({turn_arm / turn_base - 1:+.0%})")
    drags, drags_sharpe = {}, {}
    for column in COST_COLUMNS:
        d_base = annual_drag(pieces["trend"], pieces["previous"], pieces["bps"][column])
        d_arm = annual_drag(arm_weights, pieces["previous"], pieces["bps"][column])
        drags[column] = d_arm - d_base
        drags_sharpe[column] = d_arm / vol_arm - d_base / vol_base
        print(f"   cost, {column:<13} base {d_base:.2%} a year, arm {d_arm:.2%}: increment "
              f"{drags[column]:+.2%} a year, {drags_sharpe[column]:+.3f} of Sharpe at each "
              f"book's own volatility")
    increment = turn_arm - turn_base
    print(f"   §6          death line {COST_DEATH:.2%} a year and {COST_DEATH_SHARPE} of "
          f"Sharpe, both required")
    if increment > 0:
        print(f"               in per cent the arm dies at {COST_DEATH / increment * 1e4:.2f} "
              f"bp blended round trip; it pays {drags['headline'] / increment * 1e4:.2f} bp "
              f"at the headline schedule")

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

    checks = [*readings, *drags.values(), *drags_sharpe.values(), beta, correlation,
              vol_arm, vol_base, turn_arm, turn_base]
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

    settled = settled_in_advance(drags["headline"], drags_sharpe["headline"], beta)
    print(f"\n{RULE}\n2.  THE CRITERION\n")
    if settled:
        for item in settled:
            print(f"   {item}")
        print("\n   => THE ARM'S VERDICT IS FIXED HERE, before any mean is read, in the words")
        print('      of the locked text: "whatever it reads". C1 is still read, once, as §9')
        print("      and P-B require, and the reading cannot lift this verdict.")
    else:
        print("   No rule of the locked text settles the arm before a reading. C1 is read,")
        print("   once, and labelled by the table of the docstring.")

    if not read_the_answer:
        print(f"\n{RULE}\n3.  C1 NOT READ\n")
        print("   Printing the statistic is C1, and C1 is a trial against")
        print("   data/trials.parquet. Re-run with --read, once, to spend it.")
        print(f"\n{RULE}")
        return

    read(pieces, net_base, net_arm, threshold, null, drags, settled)


def read(pieces: dict, net_base: np.ndarray, net_arm: np.ndarray, threshold: float,
         null: np.ndarray, drags: dict[str, float], settled: list[str]) -> None:
    if in_register("C1"):
        print(f"\n   C1 IS ALREADY IN THE REGISTER. A second reading is refused.\n{RULE}")
        return
    state = pieces["state"]

    # Everything is computed before anything is printed or logged.
    gaps = {
        column: sharpe(arm_net(pieces, state, column)) - sharpe(base_net(pieces, column))
        for column in COST_COLUMNS
    }
    gap = gaps["headline"]
    percentile = float((null < gap).mean())
    centre = float(np.nanmean(null))
    controls = {
        name: sharpe(arm_net(pieces, np.nan_to_num(control, nan=1.0), "headline"))
        - sharpe(net_base)
        for name, control in pieces["controls"].items()
    }
    control = max(controls.values())
    t_difference = hac_t(net_arm - net_base)
    regression = sm.OLS(net_arm, sm.add_constant(net_base)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 6})
    alpha = float(regression.params[0] * PERIODS)
    alpha_t = float(regression.tvalues[0])
    beta = float(regression.params[1])
    beta_se = float(regression.bse[1])
    folds = [
        sharpe(net_arm[part]) - sharpe(net_base[part])
        for part in np.array_split(np.arange(len(net_base)), FOLDS)
    ]
    mean_base, mean_arm = net_base.mean() * PERIODS, net_arm.mean() * PERIODS
    sd_base = net_base.std(ddof=1) * np.sqrt(PERIODS)
    sd_arm = net_arm.std(ddof=1) * np.sqrt(PERIODS)
    zero_cost = np.zeros_like(pieces["bps"]["headline"])
    zero_rate = np.zeros_like(pieces["rate"])
    by_state = {}
    for label, mask in (("consolidating", state == 0.0), ("trending", state == 1.0)):
        leg_r = net_returns(pieces["reversal"], pieces["previous"], pieces["returns"],
                            zero_cost, pieces["cash"], zero_rate)[mask]
        leg_s = net_returns(pieces["trend"], pieces["previous"], pieces["returns"],
                            zero_cost, pieces["cash"], zero_rate)[mask]
        by_state[label] = (int(mask.sum()), sharpe(leg_r), sharpe(leg_s))

    label = decide(gap, threshold, gaps["conservative"], percentile, control)
    verdict = final_verdict(settled, label)
    needed = [gap, gaps["conservative"], gaps["stress"], threshold, percentile, centre,
              control, t_difference, alpha, alpha_t, beta, beta_se, *folds, mean_arm,
              mean_base, sd_arm, sd_base]
    if label.startswith("NOT FINITE") or not all(np.isfinite(v) for v in needed):
        print(f"\n{RULE}\n3.  C1 — A VALUE OF THE READING IS NOT FINITE\n")
        print("   No verdict. Nothing is printed of the reading and nothing is logged: the")
        print(f"   trial is not spent on a broken computation.\n{RULE}")
        return

    # Logged before it is shown: a reading that was seen is a reading that was logged.
    trials.log(
        FAMILY,
        {
            "test": "C1",
            "prespec": PRESPEC,
            "panel": PANEL,
            "sample_start": str(SAMPLE_START.date()),
            "state": "level A's: BOCPD on ER63, segment mean vs expanding median (756), "
                     "dwell 21",
            "device": "S when trending, R when consolidating; R demeaned across the "
                      "instruments the base holds, at the base's gross; the base's "
                      "multiplier on both",
            "statistic": "Sharpe(arm) - Sharpe(base), net headline, excess of cash",
        },
        {
            "sharpe": sharpe(net_arm),
            "sharpe_base": sharpe(net_base),
            "gap": gap,
            "gap_conservative": gaps["conservative"],
            "gap_stress": gaps["stress"],
            "threshold": threshold,
            "t_difference_lag6": t_difference,
            "rotation_percentile": percentile,
            "rotation_centre": centre,
            "control_gap": control,
            "alpha_annual": alpha,
            "alpha_t_lag6": alpha_t,
            "beta": beta,
            "drag_increment_headline": drags["headline"],
            "folds_positive": int(sum(f > 0 for f in folds)),
            "sessions": int(len(net_base)),
            "settled_before_reading": "; ".join(settled) if settled else "nothing",
            "verdict": verdict,
        },
    )

    print(f"\n{RULE}\n3.  C1 — THE TRIAL (logged to data/trials.parquet before this line)\n")
    if settled:
        print(f"   fixed before the reading  {' and '.join(settled)}")
    print(f"   gap, net headline         {gap:+.4f} of Sharpe   (HAC lag 6 t of the daily "
          f"difference {t_difference:+.2f})")
    print(f"   conservative / stress     {gaps['conservative']:+.4f} / {gaps['stress']:+.4f}")
    print(f"   decision threshold T      {threshold:.4f}")
    print(f"   rotation null (P1)        centred at {centre:+.4f}; the gap sits at its "
          f"{percentile:.1%} percentile")
    for name, value in controls.items():
        print(f"   control, {name:<34} {value:+.4f}")
    print(f"   P-B                       alpha {alpha:+.2%} a year (t {alpha_t:+.2f}), "
          f"beta {beta:+.3f} (se {beta_se:.3f})")
    print(f"   five folds                {'  '.join(f'{f:+.3f}' for f in folds)}   "
          f"({int(sum(f > 0 for f in folds))} positive)")
    print("   stated direction          positive")
    print(f"\n   => {verdict}")

    print(f"\n{RULE}\n4.  DECOMPOSITION — the mechanism, measured rather than inferred\n")
    print(f"   {'':26}{'base':>12}{'arm':>12}")
    print(f"   {'net excess return a year':26}{mean_base:>12.2%}{mean_arm:>12.2%}")
    print(f"   {'volatility':26}{sd_base:>12.2%}{sd_arm:>12.2%}")
    print(f"   gap at the base's volatility (the numerator alone)  "
          f"{(mean_arm - mean_base) / sd_base:+.4f}")
    print(f"   incremental cost at the headline schedule           "
          f"{drags['headline']:+.2%} a year")
    for name, (sessions, leg_r, leg_s) in by_state.items():
        print(f"   {name:<14} sessions {sessions:>5,}: leg R gross Sharpe {leg_r:+.3f}, "
              f"leg S gross Sharpe {leg_s:+.3f}")
    print(f"\n   register: {trials.summary()['n_distinct']} distinct configurations")
    print(f"\n{RULE}")


if __name__ == "__main__":
    main()
