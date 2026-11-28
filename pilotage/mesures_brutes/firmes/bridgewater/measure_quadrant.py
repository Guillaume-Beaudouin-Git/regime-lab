"""Count the transitions of a growth x inflation quadrant. Counting only.

No return is read anywhere in this file. It opens vintage macro parquets,
builds the two surprise axes with the H3 machinery, forms the four-quadrant
label, and counts how often the label changes. That is a property of the
classifier, not of any strategy.
"""
from __future__ import annotations
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import sys
import numpy as np
import pandas as pd

MM = f"{_REPO}/chantiers/macro-momentum"
sys.path.insert(0, MM)
from macro_momentum.surprise import first_releases, model_surprise, decayed_score  # noqa: E402

RAW = MM + "/data/raw/h3_macro/"

TRANSFORMS = {
    "payems": "growth", "unrate": "diff", "cpi": "growth", "core_cpi": "growth",
    "indpro": "growth", "houst": "growth", "permit": "growth", "dgorder": "growth",
    "retail": "growth", "sentiment": "diff", "capacity": "diff", "hours": "diff",
    "claims": "growth",
}
GROWTH = {"payems": +1, "unrate": -1, "indpro": +1, "houst": +1, "permit": +1,
          "dgorder": +1, "retail": +1, "sentiment": +1, "capacity": +1,
          "hours": +1, "claims": -1}
INFLATION = {"cpi": +1, "core_cpi": +1}

events = {}
for name, kind in TRANSFORMS.items():
    frame = pd.read_parquet(RAW + f"{name}.parquet")
    rel = first_releases(frame)
    ev = model_surprise(rel, kind=kind).dropna(subset=["z"])
    events[name] = ev
    print(f"{name:10s} releases={len(rel):5d} usable_z={len(ev):5d} "
          f"first_z={str(ev['released_at'].min())[:10]} last={str(ev['released_at'].max())[:10]}")

grid = pd.bdate_range("1998-01-01", "2026-09-10")

def axis(members, half_life):
    total = pd.Series(0.0, index=grid)
    for name, sign in members.items():
        ev = events[name].copy()
        ev["z"] = ev["z"] * sign
        total = total + decayed_score(ev, grid, half_life=half_life)
    return total / len(members)

print("\n--- quadrant time constant, by kernel half-life ---")
print(f"{'half_life_d':>11} {'start':>12} {'n_days':>7} {'years':>6} "
      f"{'transitions':>11} {'per_year':>9} {'median_spell_d':>14} {'min_spell':>9}")
rows = []
for hl in (10.0, 21.0, 63.0, 126.0, 252.0):
    g = axis(GROWTH, hl)
    i = axis(INFLATION, hl)
    lab = (g > 0).astype(int) * 2 + (i > 0).astype(int)
    # burn-in: start once every axis member has at least one usable surprise
    start = max(max(events[n]["released_at"].min() for n in GROWTH),
                max(events[n]["released_at"].min() for n in INFLATION))
    lab = lab.loc[lab.index >= start]
    changes = int((lab.diff().fillna(0) != 0).sum())
    years = len(lab) / 252.0
    spells = lab.ne(lab.shift()).cumsum()
    lens = lab.groupby(spells).size()
    rows.append((hl, str(start)[:10], len(lab), years, changes, changes / years,
                 float(lens.median()), int(lens.min())))
    print(f"{hl:11.0f} {str(start)[:10]:>12} {len(lab):7d} {years:6.1f} "
          f"{changes:11d} {changes/years:9.2f} {lens.median():14.0f} {lens.min():9d}")

# same, excluding claims (vintage starts only 2009) to lengthen the sample
print("\n--- growth axis without 'claims' (its vintage starts 2009) ---")
G2 = {k: v for k, v in GROWTH.items() if k != "claims"}
for hl in (21.0, 63.0, 126.0):
    g = axis(G2, hl); i = axis(INFLATION, hl)
    lab = (g > 0).astype(int) * 2 + (i > 0).astype(int)
    start = max(max(events[n]["released_at"].min() for n in G2),
                max(events[n]["released_at"].min() for n in INFLATION))
    lab = lab.loc[lab.index >= start]
    changes = int((lab.diff().fillna(0) != 0).sum())
    years = len(lab) / 252.0
    spells = lab.ne(lab.shift()).cumsum(); lens = lab.groupby(spells).size()
    occ = lab.value_counts(normalize=True).sort_index()
    print(f"hl={hl:5.0f} start={str(start)[:10]} years={years:5.1f} "
          f"transitions={changes:4d} per_year={changes/years:5.2f} "
          f"median_spell={lens.median():4.0f}d  occupancy={[round(float(x),3) for x in occ]}")

# how many QUARTER-END observations change quadrant: the rebalance-relevant count
print("\n--- at a quarterly rebalance grid (what a construction actually sees) ---")
for hl in (63.0, 126.0):
    g = axis(G2, hl); i = axis(INFLATION, hl)
    lab = (g > 0).astype(int) * 2 + (i > 0).astype(int)
    start = max(max(events[n]["released_at"].min() for n in G2),
                max(events[n]["released_at"].min() for n in INFLATION))
    lab = lab.loc[lab.index >= start]
    q = lab.resample("QE").last().dropna()
    ch = int((q.diff().fillna(0) != 0).sum())
    print(f"hl={hl:5.0f} quarters={len(q):3d} quadrant_changes={ch:3d} "
          f"per_year={ch/(len(q)/4):5.2f}  occupancy={[round(float(x),3) for x in q.value_counts(normalize=True).sort_index()]}")
