"""A LEVEL quadrant, for comparison with the surprise quadrant. Counting only."""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import sys, numpy as np, pandas as pd
sys.path.insert(0, str(_REPO))
from regime_lab.data.pit import build_panel, validate

RAW = f"{_REPO}/data/raw/macro/"
frames = [pd.read_parquet(RAW + f + ".parquet") for f in
          ["macro_indpro", "macro_payems", "macro_cpi", "macro_unrate"]]
pit = validate(pd.concat(frames, ignore_index=True))
grid = pd.bdate_range("1990-01-01", "2026-09-10")
panel = build_panel(pit, grid)
print("panel", panel.shape, panel.index[0].date(), panel.index[-1].date())
print(panel.notna().sum().to_string())

# year-on-year growth of the real-time level, then a state against its own trailing median
g_ip = panel["macro_indpro"].pct_change(252)
g_pay = panel["macro_payems"].pct_change(252)
infl = panel["macro_cpi"].pct_change(252)
growth = (g_ip.rank(pct=True) + g_pay.rank(pct=True)) / 2  # for display only
comp_g = (g_ip / g_ip.expanding(756).std() + g_pay / g_pay.expanding(756).std()) / 2
comp_i = infl

print(f"\n{'axis rule':44} {'start':>12} {'years':>6} {'transitions':>11} {'per_year':>9} {'median_spell_d':>14}")
def report(name, gs, isr, start):
    lab = (gs > 0).astype(int) * 2 + (isr > 0).astype(int)
    lab = lab.loc[lab.index >= start].dropna()
    ch = int((lab.diff().fillna(0) != 0).sum())
    yrs = len(lab) / 252.0
    sp = lab.ne(lab.shift()).cumsum(); lens = lab.groupby(sp).size()
    occ = lab.value_counts(normalize=True).sort_index()
    print(f"{name:44} {str(lab.index[0])[:10]:>12} {yrs:6.1f} {ch:11d} {ch/yrs:9.2f} {lens.median():14.0f}"
          f"   occ={[round(float(occ.get(k,0.0)),3) for k in (0,1,2,3)]}")

start = pd.Timestamp("1996-01-02")
# (a) level against an expanding median
report("(a) yoy vs expanding median",
       comp_g - comp_g.expanding(756).median(), comp_i - comp_i.expanding(756).median(), start)
# (b) 3-month change of the yoy level: "rising or falling"
report("(b) 63d change of yoy (rising/falling)",
       comp_g.diff(63), comp_i.diff(63), start)
# (c) 12-month change
report("(c) 252d change of yoy (rising/falling)",
       comp_g.diff(252), comp_i.diff(252), start)
# quarterly observation grid for (a) and (b)
print()
for nm, gs, isr in [("(a) quarterly", comp_g - comp_g.expanding(756).median(), comp_i - comp_i.expanding(756).median()),
                    ("(b) quarterly", comp_g.diff(63), comp_i.diff(63))]:
    lab = ((gs > 0).astype(int) * 2 + (isr > 0).astype(int)).loc[lambda s: s.index >= start].dropna()
    q = lab.resample("QE").last().dropna()
    ch = int((q.diff().fillna(0) != 0).sum())
    same = float((q == q.shift()).mean())
    print(f"{nm}: {len(q)} quarters, transitions {ch} -> {ch/(len(q)/4):.2f}/yr, "
          f"P(same as last quarter) = {same:.3f}")
