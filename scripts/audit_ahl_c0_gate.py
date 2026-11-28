"""Audit of the AHL gate C0 — the figure published on 2026-09-22 has no code behind it.

`pilotage/plans_de_recherche/ahl/JOUR_1_RESULTAT.md` and `docs/RESULTS_AHL_LEVEL_B.md`
publish the unconditional 5-day cross-sectional reversal premium on the 46 instruments,
gross of costs:

    whole sample   6,039 sessions   +0.130   t 0.63
    2016-2026      2,788 sessions   +0.067   t 0.22     <- the gate
    2003-2015      3,251 sessions   +0.187   t 0.67

The script that printed it was never committed, and it is not among the 120 files
rescued from the temporary scratchpad: only its output survives. This is the sixth time
the programme has published a figure without its code.

This script does what could be done about it. It runs the constructions the locked text
admits — §4's leg R, `-sign(P[t] / P[t-5] - 1)` cross-sectionally demeaned, under §5's
risk scaling — and the neighbours a lost script might plausibly have used, on the three
stored panels, and prints the three periods for each. Every one is unconditional and
gross of costs; nothing here touches a regime state. It was written while looking for
the lost construction, so the list is the search, in full, and not a selection from it.

What it shows is in `docs/RESULTS_AHL_LEVEL_C.md`, and its output is stored in
`docs/artifacts/ahl/c0_gate_audit.txt`. The gate of record is the one
`scripts/run_ahl_level_c.py` computes; its row is imported from that file and printed
first, so the two cannot drift apart. Two of the cells tried are not admissible and are
labelled as such: one multiplies weights by log returns, which is not a P&L, and one
scales by a volatility that contains the session's own return, which is look-ahead. They
stay in the list because the list is the search, and they are left out of every count.

Two differences from the instrument, so that the same label is not read as the same
number: this script keeps the burn-in sessions of each book as zeros and prints the plain
t of the mean, where `run_ahl_level_c.py` trims the burn-in and prints a HAC lag 6 t.
The 2016-2026 cell is the same in both; the two other periods differ in the third
decimal.

Usage:
    .venv/bin/python scripts/audit_ahl_c0_gate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from regime_lab.config import CACHE
from regime_lab.extensions.vehicle import portfolio_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ahl_level_c import GATE_OF_RECORD, gate_books  # noqa: E402

RULE = "=" * 78
SAMPLE_START = pd.Timestamp("2003-07-17")
GATE_START = pd.Timestamp("2016-01-01")
PANELS = ("trend_universe_m1", "trend_universe_m1_verified", "trend_universe")
PUBLISHED = {"whole": 0.130, "2016-2026": 0.067, "2003-2015": 0.187}
PERIODS = 252


def sharpe(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std(ddof=1) * np.sqrt(PERIODS))


def plain_t(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x)))


def pinned(weights: pd.DataFrame) -> pd.DataFrame:
    return weights.div(weights.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)


def constructions(prices: pd.DataFrame) -> dict[str, pd.Series]:
    """Every construction tried. A leading '§4' marks those the locked text admits: the
    demeaned sign, risk-scaled, lagged one session. 'INADMISSIBLE' marks the two that
    are not a causal P&L."""
    r = prices.pct_change()
    log_r = np.log(prices.where(prices > 0)).diff()
    r5 = prices / prices.shift(5) - 1.0
    sigma = r.rolling(63).std() * np.sqrt(PERIODS)
    scale = (0.10 / sigma).clip(upper=3.0)
    sign = -np.sign(r5)
    demeaned = sign.sub(sign.mean(axis=1), axis=0)
    risk = demeaned * scale
    unscaled = (risk.shift(1).fillna(0.0) * r).sum(axis=1)
    own_target, _ = portfolio_scalar(unscaled)
    out = {
        "§4 THE GATE OF RECORD": gate_books(prices)[GATE_OF_RECORD],
        "§4 own 10% target": (risk.shift(1).fillna(0.0).mul(own_target, axis=0) * r).sum(axis=1),
        "§4 gross pinned to one": (pinned(risk).shift(1) * r).sum(axis=1),
        "§4 no portfolio scaling": unscaled,
        "INADMISSIBLE pinned, on log returns": (pinned(risk).shift(1) * log_r).sum(axis=1),
        "INADMISSIBLE pinned, sigma not lagged": (
            pinned(demeaned.shift(1) * scale) * r
        ).sum(axis=1),
    }
    after = sign * scale
    after = after.sub(after.mean(axis=1), axis=0)
    out["demeaned after scaling, pinned"] = (pinned(after).shift(1) * r).sum(axis=1)
    out["demeaned after scaling, unscaled"] = (after.shift(1).fillna(0.0) * r).sum(axis=1)
    out["demeaned sign, equal weight, pinned"] = (pinned(demeaned).shift(1) * r).sum(axis=1)
    out["demeaned sign, mean over instruments"] = (demeaned.shift(1) * r).mean(axis=1)
    out["lagged two sessions, pinned"] = (pinned(risk).shift(2) * r).sum(axis=1)
    skipped = -np.sign(prices.shift(1) / prices.shift(6) - 1.0)
    skipped = skipped.sub(skipped.mean(axis=1), axis=0)
    out["one session skipped in the signal"] = (pinned(skipped * scale).shift(1) * r).sum(axis=1)
    held = pinned(risk)
    out["held five sessions, overlapping"] = (held.rolling(5).mean().shift(1) * r).sum(axis=1)
    weekly = held.iloc[::5].reindex(held.index).ffill()
    out["rebalanced every fifth session"] = (weekly.shift(1) * r).sum(axis=1)
    plain = sign * scale
    out["sign NOT demeaned, pinned"] = (pinned(plain).shift(1) * r).sum(axis=1)
    out["sign NOT demeaned, unscaled"] = (plain.shift(1).fillna(0.0) * r).sum(axis=1)
    plain_unscaled = out["sign NOT demeaned, unscaled"]
    plain_target, _ = portfolio_scalar(plain_unscaled)
    out["sign NOT demeaned, own 10% target"] = (
        plain.shift(1).fillna(0.0).mul(plain_target, axis=0) * r
    ).sum(axis=1)
    r_demeaned = r.sub(r.mean(axis=1), axis=0)
    out["sign pinned, on demeaned returns"] = (pinned(plain).shift(1) * r_demeaned).sum(axis=1)
    out["sign equal weight, on demeaned returns"] = (
        pinned(sign).shift(1) * r_demeaned
    ).sum(axis=1)
    continuous = -(r5.sub(r5.mean(axis=1), axis=0))
    out["-(r5 - mean), pinned"] = (pinned(continuous).shift(1) * r).sum(axis=1)
    out["-(r5 - mean) x scale, pinned"] = (pinned(continuous * scale).shift(1) * r).sum(axis=1)
    z = r5 / (sigma * np.sqrt(5 / PERIODS))
    z = -(z.sub(z.mean(axis=1), axis=0))
    out["-(z5 - mean), pinned"] = (pinned(z).shift(1) * r).sum(axis=1)
    out["-(z5 - mean) x scale, pinned"] = (pinned(z * scale).shift(1) * r).sum(axis=1)
    rank = -(r5.rank(axis=1, pct=True) - 0.5)
    out["-rank(r5), pinned"] = (pinned(rank).shift(1) * r).sum(axis=1)
    out["-rank(r5) x scale, pinned"] = (pinned(rank * scale).shift(1) * r).sum(axis=1)
    return out


def main() -> None:
    print(RULE)
    print("AUDIT OF THE AHL GATE C0 — the unconditional 5-day reversal premium, gross")
    print(RULE)
    print("\n   published 2026-09-22, no code: whole +0.130 (t 0.63), 2016-2026 +0.067 "
          "(t 0.22),")
    print("   2003-2015 +0.187 (t 0.67). Sharpe, then the plain t of the mean.\n")

    gate_cells: list[tuple[str, str, float]] = []
    matches = 0
    gate_alone: list[str] = []
    for panel in PANELS:
        full = pd.read_parquet(CACHE / f"{panel}.parquet")
        for label, prices in (("signals on the whole history", full),
                              ("history cut at 2003-07-17 first", full.loc[SAMPLE_START:])):
            print(f"== {panel} — {label}")
            print(f"   {'construction':<40}{'whole':>15}{'2016-2026':>15}{'2003-2015':>15}")
            for name, book in constructions(prices).items():
                book = book.loc[SAMPLE_START:]
                parts = {
                    "whole": book,
                    "2016-2026": book.loc[GATE_START:],
                    "2003-2015": book.loc[: GATE_START - pd.Timedelta(days=1)],
                }
                values = {k: sharpe(v) for k, v in parts.items()}
                cells = "".join(
                    f"{values[k]:>+8.3f} {plain_t(parts[k]):>+6.2f}" for k in parts
                )
                print(f"   {name:<40}{cells}")
                if name.startswith("INADMISSIBLE"):
                    continue
                gate_cells.append((panel, name, values["2016-2026"]))
                if all(abs(values[k] - PUBLISHED[k]) < 0.0015 for k in PUBLISHED):
                    matches += 1
                elif abs(values["2016-2026"] - PUBLISHED["2016-2026"]) < 0.0005:
                    gate_alone.append(f"{name} on {panel}, {label}")
            print()

    gate = np.array([v for _, _, v in gate_cells])
    admitted = np.array([v for _, name, v in gate_cells if name.startswith("§4")])
    headline = np.array([v for panel, name, v in gate_cells
                         if name.startswith("§4") and panel == PANELS[0]])
    print(RULE)
    print(f"   admissible cells run: {len(gate)}; cells returning the published triple to "
          f"the third decimal: {matches}")
    print(f"   cells returning the published 2016-2026 figure alone: {len(gate_alone)}")
    for cell in gate_alone:
        print(f"      {cell}")
    print(f"   the 2016-2026 cell: {int((gate > 0).sum())} positive of {len(gate)}, from "
          f"{gate.min():+.3f} to {gate.max():+.3f}")
    print(f"   constructions §4 admits: {int((admitted > 0).sum())} positive of "
          f"{len(admitted)}, from {admitted.min():+.3f} to {admitted.max():+.3f}")
    print(f"   of which on the headline panel: {int((headline > 0).sum())} positive of "
          f"{len(headline)}, from {headline.min():+.3f} to {headline.max():+.3f}")
    print(RULE)


if __name__ == "__main__":
    main()
