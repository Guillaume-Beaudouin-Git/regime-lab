"""AHL level C — how large the positions of leg R get, in notional. Exposures only.

§5 of `docs/PRESPEC_AHL.md` caps the per-instrument risk SCALE, `0.10 / sigma_63`, at
3.0. In the base book the position is a sign times that scale, so the cap on the scale
is also a cap on the position. In leg R it is not: a cross-sectionally demeaned sign
can be close to 2 in size, and the leg is then rescaled to the base's gross. An
instrument whose scale already sits at the cap (the short-duration bond ETFs, whose
volatility is very low) can therefore carry a notional well above 3.0, which the base
never holds. This is within the letter of the lock and outside its intent, and it
concentrates trading on instruments that pay the highest cost rate.

The independent recomputation of the C1 reading (2026-11-28) found this; the instrument
of `scripts/run_ahl_level_c.py` reports positions as multiples of each instrument's own
scale, which does not show it. This script counts it, from the same functions the
instrument uses. No return is read: every figure is an exposure before the portfolio
multiplier.

Usage:
    .venv/bin/python scripts/describe_ahl_level_c_positions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from regime_lab.config import CACHE
from regime_lab.extensions.trend import MAX_LEVERAGE
from regime_lab.extensions.vehicle import cost_class

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ahl_level_a import build_state  # noqa: E402
from run_ahl_level_c import (  # noqa: E402
    GATE_START,
    PANEL,
    SAMPLE_START,
    base_exposure,
    reversal_exposure,
    reversal_signal,
    risk_scale,
)

RULE = "=" * 78


def describe(label: str, exposure: pd.DataFrame) -> None:
    size = exposure.abs()
    largest = size.max(axis=1)
    above = size > MAX_LEVERAGE + 1e-12
    held = size > 0
    print(f"   {label}")
    print(f"      sessions {len(size):,}; largest position: median "
          f"{largest.median():.2f}, p95 {largest.quantile(0.95):.2f}, max {largest.max():.2f}")
    print(f"      sessions with a position above {MAX_LEVERAGE:.1f}: "
          f"{int(above.any(axis=1).sum()):,}; instrument-sessions above it: "
          f"{int(above.to_numpy().sum()):,} of {int(held.to_numpy().sum()):,} held "
          f"({above.to_numpy().sum() / held.to_numpy().sum():.1%})")
    counts = above.sum().sort_values(ascending=False)
    top = ", ".join(f"{name} {int(n):,} ({cost_class(name)})" for name, n in counts.head(6).items()
                    if n > 0)
    print(f"      most often: {top if top else 'none'}")


def main() -> None:
    prices = pd.read_parquet(CACHE / f"{PANEL}.parquet").loc[SAMPLE_START:]
    state, _, _ = build_state(prices)
    state = state.reindex(prices.index)
    consolidating = state.eq(0.0)
    trending = state.eq(1.0)

    print(RULE)
    print("AHL LEVEL C — POSITIONS OF LEG R IN NOTIONAL, BEFORE THE PORTFOLIO MULTIPLIER")
    print(RULE)
    print(f"\n   the cap of §5 is on the scale 0.10 / sigma_63: {MAX_LEVERAGE:.1f}\n")
    describe("the base, leg S, on trending sessions", base_exposure(prices).loc[trending])
    describe("the base, leg S, on consolidating sessions (what the arm gives up)",
             base_exposure(prices).loc[consolidating])
    describe("leg R as the arm holds it, on consolidating sessions",
             reversal_exposure(prices).loc[consolidating])

    scale = risk_scale(prices)
    gate = (reversal_signal(prices, scale.notna()) * scale).shift(1).fillna(0.0)
    describe("leg R of the gate C0, 2016-2026", gate.loc[GATE_START:])

    held = reversal_exposure(prices).loc[consolidating]
    own = (held.abs() / scale.shift(1).loc[consolidating]).where(held.abs() > 0)
    share = float((own > 1.0 + 1e-12).to_numpy().sum() / own.notna().to_numpy().sum())
    print(f"\n   leg R, consolidating sessions: {share:.1%} of held instrument-sessions carry")
    print("   more than one times their own scale (the base never does)")
    print(f"\n{RULE}")
    if not np.isfinite(share):
        raise SystemExit("a figure is not finite")


if __name__ == "__main__":
    main()
