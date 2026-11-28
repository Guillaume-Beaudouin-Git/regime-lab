"""The reversal premium by decade, on the calendar it was published on and on its own.

`run_premium.py` lays the Ken French series on every weekday from 1990 and carries the
last value forward, so each US holiday repeats the previous day's RETURN. An adversarial
review of 2026-11-28 pointed it out. This script counts the repeated rows and recomputes
the published decade Sharpes of the loser-minus-winner spread on the dates the source
actually holds. Read-only; it changes no published file.

Usage, from the repository root:
    .venv/bin/python chantiers/reversal-lab/scripts/check_calendar.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_premium  # noqa: E402

from reversal_lab import config  # noqa: E402

DECADES = ((1990, 1999), (2000, 2009), (2010, 2019), (2020, 2026))


def sharpe(x: pd.Series) -> float:
    return float(x.mean() / x.std(ddof=1) * np.sqrt(252))


def main() -> None:
    frame = config.load_many([("french", "prior_1_0")])
    source_dates = pd.DatetimeIndex(sorted(pd.to_datetime(frame["period"]).unique()))
    weekdays = pd.date_range("1990-01-01", frame["period"].max(), freq="B")
    panel = run_premium.build_panel(frame, weekdays).dropna(how="all") / 100.0
    deciles = panel.filter(like="prior_1_0")
    spread = (deciles["prior_1_0_lo_prior"] - deciles["prior_1_0_hi_prior"]).dropna()
    repeated = spread.index.difference(source_dates)
    own = spread.reindex(source_dates).dropna()

    print(f"rows as published {len(spread):,}; dates in the source {len(source_dates):,}; "
          f"rows that repeat the previous return {len(repeated):,}")
    print(f"\n   {'period':<12}{'as published':>14}{'on the source dates':>22}")
    for low, high in DECADES:
        print(f"   {f'{low}-{high}':<12}{sharpe(spread.loc[str(low):str(high)]):>+14.2f}"
              f"{sharpe(own.loc[str(low):str(high)]):>+22.2f}")


if __name__ == "__main__":
    main()
