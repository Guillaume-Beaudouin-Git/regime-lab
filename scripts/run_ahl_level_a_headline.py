"""AHL level A1 on the HEADLINE fast leg, F = (126, 10).

READ ON 2026-11-28, on the author's written order: delta = -0.191 points against a
threshold of 1.59, killed by KA1 (`docs/artifacts/ahl/a1_headline_reading.txt`,
`docs/RESULTS_AHL_LEVEL_A.md`). The script refuses a second reading. Everything below
was written BEFORE that reading and is kept as it stood: where it says the reading is
owed or has not been made, it speaks of the day it was committed. The section of
`CLAUDE.md` it cites, "Deux points à ne pas trancher seul", was removed once the order
was given.

`docs/PRESPEC_AHL.md` §4, locked at `92e4e9e`, names F = (126, 10) as the headline fast
leg and F' = (63, 5) as "a declared sensitivity, not a separate trial". On 2026-09-22
A1 was read on F', because `run_ahl_level_a.py` and `run_ahl_panel_power.py` both fix
`FAST = (63, 5)`; the 2.12-point threshold was measured on F' as well
(`docs/RESULTS_AHL_LEVEL_A.md`, `docs/PROTOCOL_FREEZE.md`). The locked A1 has therefore
not been read. This file is its instrument and its criterion. **It does not read it.**

Everything is level A's, bit for bit, except the leg: `build_state` and `delta` are
imported from `run_ahl_level_a.py`, and the hit-rate panel is rebuilt here by the same
lines with (126, 10) in place of (63, 5). A test asserts that this file, given (63, 5),
returns level A's own panel.

    state A      BOCPD on ER63, the segment's posterior mean against its expanding median
                 (756 minimum), 21-session dwell, lagged one session
    A1           delta = [hit(F | consolidating) - hit(S | consolidating)]
                       - [hit(F | trending)      - hit(S | trending)]
                 weighted by risk-scaled exposure, over the 46-instrument panel.
                 Stated direction: positive

THE MDE, by the procedure §9 fixes: stationary block bootstrap over the date dimension,
whole cross-section preserved per draw, blocks 21 / 63 / 126, plus the rotation null.
MDE = (1.960 + 0.842) x sd x 1.346. The decision threshold is the widest of the four,
measured on THIS leg.

THE CRITERION, WRITTEN BEFORE THE MDE OF THIS LEG IS PRODUCED:

    Decidability, inherited from the day-one arbitration and not chosen here: if the
    tree-corrected threshold exceeds 4.5 points of hit rate, the panel question is
    undecidable on this sample, A1 on the headline leg is not posable, and that is what
    gets written. Zero trials.

    Declared expectation, from arithmetic and not from data. A difference of hit rates
    between two signals moves only on the instrument-sessions where they disagree. §1 Q3
    disclosed that F disagrees with S on 25.6% of them and F' on 35.9%. The sampling
    error of the statistic should therefore shrink by about sqrt(25.6 / 35.9) = 0.84
    against F', and the threshold should come out near 2.12 x 0.84 = 1.8 points, between
    1.6 and 2.0. **The expected outcome: DECIDABLE, with a threshold a little under
    F''s.** The same arithmetic says what the leg can show: on F' the fast signal trailed
    the slow one by 0.47 and 0.41 points in the two states, and the state moved that gap
    by 0.068. A thinner contrast has less room, not more. That is an expectation about
    the instrument; it is not a reading of A1, and "thinner, therefore also null" is the
    inference `RESULTS_AHL_LEVEL_A.md` refuses to publish.

    Seen AFTER the criterion and the expectation were written (first run of the
    instrument, 2026-11-28, output in `docs/artifacts/ahl/a1_headline_instrument.txt`;
    criterion committed at `897f040`): 4,969 usable sessions, the same state as level
    A, 244 changepoints. F disagrees with S on 26.1% of instrument-sessions of this
    sample and F' on 36.3%. Tree-corrected readings 1.59 / 1.47 / 1.39 points at blocks
    21 / 63 / 126, and 1.57 for the rotation null, centred at +0.005 points. **The
    threshold is 1.59 points, so the headline A1 is DECIDABLE**, a hair under the 1.6
    to 2.0 expected. Unlike F', the widest reading is the shortest block. No statistic
    of A1 on this leg has been read.

THE DECISION, KA1 as locked, if A1 is read:

    delta not finite                no verdict
    delta <= 0                      WRONG SIGN, A1 refuted on the headline leg
    delta < threshold               UNDERPOWERED, never a pass; A1 refuted
    otherwise                       A1 survives its own falsification, and the tree's
                                    conclusion changes: level D can no longer say that
                                    the panel test sees nothing

WHO READS IT. Reading delta is a trial and a decision about the tree, and Guillaume
reserved it (`CLAUDE.md`, "Deux points à ne pas trancher seul"). `--read` therefore
requires `--order "<the written order, quoted>"`, which is stored with the trial. It
refuses when the instrument is not finite or not decidable, and when the headline A1 is
already in the register. The trial logged on 2026-09-22 carries `fast=[63, 5]` and stays
where it is.

Usage:
    .venv/bin/python scripts/run_ahl_level_a_headline.py            # instrument only
    .venv/bin/python scripts/run_ahl_level_a_headline.py --read --order "<text>"
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from regime_lab.analysis import trials
from regime_lab.analysis.bootstrap import stationary_indices
from regime_lab.config import CACHE

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ahl_level_a import (  # noqa: E402
    BLOCKS,
    DRAWS,
    MIN_DWELL,
    SAMPLE_START,
    SLOW,
    TREE_CORRECTION,
    VOL_WINDOW,
    Z_MDE,
    build_state,
    delta,
)

RULE = "=" * 78

HEADLINE = (126, 10)          # PRESPEC §4, leg F
SENSITIVITY = (63, 5)         # PRESPEC §4, leg F', read on 2026-09-22
ROTATIONS = 400
CRITERION_POINTS = 4.5        # the day-one arbitration, quoted so it cannot drift
THRESHOLD_ON_SENSITIVITY = 2.119


def panel_pieces(prices: pd.DataFrame, fast: tuple[int, int]):
    """Level A's panel, with the fast leg as an argument instead of a module constant."""
    returns = prices.pct_change()
    sigma = returns.rolling(VOL_WINDOW).std() * np.sqrt(252)
    weight = (0.10 / sigma).clip(upper=3.0).shift(1)

    def hits(lookback: int, skip: int) -> pd.DataFrame:
        signal = np.sign(prices.shift(skip) / prices.shift(lookback) - 1.0).shift(1)
        realised = np.sign(returns)
        keep = signal.notna() & realised.notna() & signal.ne(0.0)
        return (signal == realised).where(keep).astype(float)

    return hits(*fast), hits(*SLOW), weight


def disagreement(prices: pd.DataFrame, fast: tuple[int, int], dates: pd.DatetimeIndex) -> float:
    """Share of instrument-sessions on which the fast and slow signals differ. A property
    of the signals; no return enters it."""
    f = np.sign(prices.shift(fast[1]) / prices.shift(fast[0]) - 1.0).shift(1).loc[dates]
    s = np.sign(prices.shift(SLOW[1]) / prices.shift(SLOW[0]) - 1.0).shift(1).loc[dates]
    both = f.notna() & s.notna() & f.ne(0.0) & s.ne(0.0)
    return float((f.ne(s) & both).to_numpy().sum() / both.to_numpy().sum())


def decide(observed: float, threshold: float) -> str:
    if not np.isfinite(observed) or not np.isfinite(threshold):
        return "NOT FINITE — no verdict"
    if observed <= 0:
        return "WRONG SIGN => A1 refuted on the headline leg"
    if observed < threshold:
        return "BELOW THE THRESHOLD => UNDERPOWERED, never a pass; A1 refuted"
    return "ABOVE THE THRESHOLD => A1 survives its own falsification on the headline leg"


def order_text(argv: list[str]) -> str | None:
    if "--order" not in argv:
        return None
    position = argv.index("--order")
    text = argv[position + 1].strip() if position + 1 < len(argv) else ""
    return text or None


def main() -> None:
    read_the_answer = "--read" in sys.argv
    order = order_text(sys.argv)

    prices = pd.read_parquet(CACHE / "trend_universe_m1.parquet").loc[SAMPLE_START:]
    state, _, breaks = build_state(prices)
    hit_fast, hit_slow, weight = panel_pieces(prices, HEADLINE)

    usable = state.notna() & weight.notna().any(axis=1) & hit_slow.notna().any(axis=1)
    dates = prices.index[usable.reindex(prices.index, fill_value=False)]
    years = (dates.max() - dates.min()).days / 365.25

    print(RULE)
    print("AHL LEVEL A1 — THE HEADLINE FAST LEG, F = (126, 10)")
    print(RULE)
    print(f"\n   sample      {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}, "
          f"{len(dates):,} usable sessions, {prices.shape[1]} instruments")
    print(f"   detector    BOCPD hazard 1/250, {breaks} changepoints, "
          f"{breaks / years:.2f} a year; dwell {MIN_DWELL} sessions")
    share = float(state.loc[dates].eq(1.0).mean())
    print(f"   state       trending on {share:.1%} of sessions, consolidating on "
          f"{1 - share:.1%}")
    print(f"   signals     F disagrees with S on {disagreement(prices, HEADLINE, dates):.1%} "
          f"of instrument-sessions; F' on {disagreement(prices, SENSITIVITY, dates):.1%}")
    print("               (§1 Q3 disclosed 25.6% and 35.9% on the whole active sample)")

    rng = np.random.default_rng(20261128)
    print(f"\n{RULE}\n1.  THE INSTRUMENT — MDE under the null, no statistic read\n")
    print(f"   {'mean block':>11} {'se':>10} {'MDE raw':>10} {'MDE corrected':>15}")
    readings = []
    for block in BLOCKS:
        draws = np.array([
            delta(
                hit_fast, hit_slow, weight, state,
                dates[stationary_indices(len(dates), block, rng)],
            )
            for _ in range(DRAWS)
        ])
        se = float(np.nanstd(draws, ddof=1))
        readings.append(Z_MDE * se * 100.0 * TREE_CORRECTION)
        print(f"   {block:>11} {se:>10.5f} {Z_MDE * se * 100.0:>10.2f} {readings[-1]:>15.2f}")

    offsets = rng.integers(252, len(dates) - 252, size=ROTATIONS)
    values = state.loc[dates].to_numpy()
    null = np.array([
        delta(hit_fast, hit_slow, weight, pd.Series(np.roll(values, o), index=dates), dates)
        for o in offsets
    ])
    sd_null = float(np.nanstd(null, ddof=1))
    readings.append(Z_MDE * sd_null * 100.0 * TREE_CORRECTION)
    print(f"\n   rotation null, {ROTATIONS} draws: sd {sd_null:.5f}, MDE corrected "
          f"{readings[-1]:.2f}, centred at {np.nanmean(null) * 100:+.3f} points")

    if any(not np.isfinite(v) for v in readings):
        print("\n   A READING IS NOT FINITE. No verdict: a broken instrument is not an")
        print("   undecidable question, and letting it read as one is the failure this")
        print(f"   programme keeps finding in its own work.\n{RULE}")
        return

    threshold = max(readings)
    print(f"\n   decision threshold, tree-corrected   {threshold:.2f} points")
    print(f"   the same on F', read on 2026-09-22   {THRESHOLD_ON_SENSITIVITY:.2f} points")
    print(f"   decidability criterion               {CRITERION_POINTS:.1f} points")
    if threshold > CRITERION_POINTS:
        print("\n   => UNDECIDABLE. The headline A1 is not posable on this sample. It is not")
        print(f"      read; it is written as undecidable. Zero trials.\n{RULE}")
        return
    print("\n   => DECIDABLE.")

    if not read_the_answer:
        print(f"\n{RULE}\n2.  A1 ON THE HEADLINE LEG — NOT READ\n")
        print("   Printing the statistic is A1, and A1 is a trial against")
        print("   data/trials.parquet. The reading is Guillaume's to order:")
        print('   re-run with --read --order "<his written order>", once.')
        print(f"\n{RULE}")
        return

    config = {
        "test": "A1",
        "prespec": "docs/PRESPEC_AHL.md, LOCKED 92e4e9e",
        "panel": "trend_universe_m1",
        "sample_start": str(SAMPLE_START.date()),
        "latent": "ER63 cross-sectional median",
        "detector": "BOCPD hazard 1/250, NIG(0,1,1,1), trunc 600",
        "state": "posterior-mean ER63 since last changepoint vs expanding median (756)",
        "dwell": MIN_DWELL,
        "slow": list(SLOW),
        "fast": list(HEADLINE),
        "leg": "F, the headline of §4",
    }
    if order is None:
        print(f"\n   --read WITHOUT --order. The reading is reserved; nothing is read.\n{RULE}")
        return
    register = trials.read()
    if not register.empty and trials.config_hash(config) in set(register["config_hash"]):
        print(f"\n   THE HEADLINE A1 IS ALREADY IN THE REGISTER. A second reading is refused."
              f"\n{RULE}")
        return

    def rate(hits: pd.DataFrame, mask: pd.Series) -> float:
        w = weight.loc[dates].where(hits.loc[dates].notna()).mul(mask.astype(float), axis=0)
        w = w.where(w > 0)
        return float(np.nansum((hits.loc[dates] * w).to_numpy()) / np.nansum(w.to_numpy()))

    chop, trend = state.loc[dates].eq(0.0), state.loc[dates].eq(1.0)
    cells = {
        "hit_fast_chop": rate(hit_fast, chop), "hit_slow_chop": rate(hit_slow, chop),
        "hit_fast_trend": rate(hit_fast, trend), "hit_slow_trend": rate(hit_slow, trend),
    }
    observed = delta(hit_fast, hit_slow, weight, state, dates) * 100.0
    percentile = float((null * 100.0 < observed).mean())
    verdict = decide(observed, threshold)

    print(f"\n{RULE}\n2.  A1 ON THE HEADLINE LEG — THE TRIAL\n")
    print(f"   ordered by               {order}")
    print(f"   delta observed           {observed:+.3f} points")
    print(f"   decision threshold       {threshold:.3f} points")
    print(f"   rotation null            percentile {percentile:.1%}")
    print("   stated direction         positive (F better in chop, S better in trend)")
    print(f"\n   {'':16}{'fast F':>10}{'slow S':>10}{'F - S':>10}")
    for label in ("chop", "trend"):
        f, s = cells[f"hit_fast_{label}"], cells[f"hit_slow_{label}"]
        print(f"   {label:<16}{f:>10.3%}{s:>10.3%}{f - s:>+10.3%}")
    print(f"\n   => {verdict}")

    trials.log(
        "ahl_level_a",
        config,
        {
            "delta_points": observed,
            "threshold_points": threshold,
            **cells,
            "rotation_percentile": percentile,
            "sessions": int(len(dates)),
            "changepoints_per_year": breaks / years,
            "verdict": verdict,
            "note": f"headline leg, ordered: {order}",
        },
    )
    print(f"\n   logged to data/trials.parquet ({trials.summary()['n_distinct']} distinct)")
    print(f"\n{RULE}")


if __name__ == "__main__":
    main()
