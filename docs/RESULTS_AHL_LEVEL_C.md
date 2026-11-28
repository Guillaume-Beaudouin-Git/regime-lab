# AHL level C — the gate passes to the letter, and the lock left the arm no route to a pass

`docs/PRESPEC_AHL.md`, locked at `6a3e41b` (`92e4e9e` before the history rewrite of
2026-10-29, see `docs/COMMIT_MAP.md`). The instrument and its criterion were committed
at `219859a`, reviewed independently and amended at `faec86d`, both **before** the
instrument was run. First run of the instrument: `f67f8f5`. The reading: `aeb011f`.

```bash
.venv/bin/python scripts/run_ahl_level_c.py          # the gate and the instrument
.venv/bin/python scripts/run_ahl_level_c.py --read   # C1, a trial; refused a second time
.venv/bin/python scripts/audit_ahl_c0_gate.py        # the search for the lost gate
```

Outputs as they were printed: `docs/artifacts/ahl/c1_instrument.txt`,
`c1_reading.txt`, `c0_gate_audit.txt`.

**In three sentences.** The gate C0 is positive and indistinguishable from zero
(+0.253 of gross Sharpe over 2016-2026, t 0.84), so it passes to the letter and C1 was
due. Before any mean was read, the instrument showed that the arm is **dead on cost** by
§6's locked line and **void by KX**, and that the pair resolves 0.865 of Sharpe where §9
had already declared the portfolio question unresolvable at 0.331. C1 was then read once,
as §9 requires: **−0.825 of net Sharpe**, which changes nothing, and level C falls.

The instrument's figures and the reading were recomputed by an independent agent of
another model, with its own implementation: every figure matches to the printed
precision. Its remarks on this document are applied below. That second implementation
is not committed: the match is reported, and cannot be re-run from here.

The two saved outputs, `c1_instrument.txt` and `c1_reading.txt`, open with the sentence
"not reproduced by any admissible construction". It was written before the audit's last
correction and is too strong: two cells of the audit return +0.067 alone, on the
sensitivity panel (below). The script now prints "not reproduced together"; the outputs
are records and keep the sentence they were printed with.

## The gate C0: a published figure with no code

The reversal leg is §4's: `−sign(P[t] / P[t−5] − 1)`, cross-sectionally demeaned. KC0
kills level C if its unconditional premium, gross of costs, is not positive over
2016-2026.

On 2026-09-22 the gate was published as +0.067 of gross Sharpe, t 0.22. Three things
are wrong with that figure, and all three are declared in `docs/PROTOCOL_FREEZE.md`.

1. **It has no code.** The script that printed it was never committed and is not among
   the files rescued from the temporary scratchpad. Only its output survives
   (`pilotage/mesures_brutes/firmes/ahl/day1_c0_gate.txt`).
2. **Its three figures cannot be reconstructed together.** `scripts/audit_ahl_c0_gate.py`
   runs 23 causal constructions on the three stored panels, with the signals built on
   the whole history or on the history cut at the sample start: 138 cells. None returns
   the three published figures (whole sample +0.130, 2016-2026 +0.067, 2003-2015
   +0.187). Two cells do return the gate figure itself, +0.067 with t 0.22: the §5
   construction on the *sensitivity* panel, demeaned over every instrument that has a
   5-session sign. Their other two figures are +0.337 and +0.573, or +0.341 and +0.568.
   Whether that is the lost construction with something else changed, or a coincidence
   among 138 cells, cannot be settled.
3. **It was read before the lock.** The saved output is dated 12:50 (the file's
   timestamp on the author's disk, which git does not record); the lock was
   committed at 13:02 the same day. The lock's sentence "no statistic of the tree has
   been read" is not true of C0. The gate's criterion had been in the plan since 00:39
   that day, so the criterion precedes the reading; the lock does not.

The gate is therefore recomputed from the frozen text, and this is the reading of
record: leg R standing alone in the §5 construction (the demeaned sign times
`0.10 / σ₆₃` capped at 3, lagged one session, the book at its own 10% target), gross of
costs, HAC lag 6. **This recomputation is not blind.** The audit was run while looking
for the lost construction, so the value was known before the row was fixed. The row is
the one closest to the text: §4 defines the leg and §5 names the 10% target. The text
does not say across which instruments the demeaning runs. The row takes those with a
defined risk scale; taking every instrument with a 5-session sign gives +0.251 on the
headline panel and +0.067 on the sensitivity panel.

| leg R, gross of costs | 2016-2026 | before 2016 | whole sample |
|---|---|---|---|
| **own 10% target (the gate of record)** | **+0.253, t 0.84** | +0.613, t 2.18 | +0.447, t 2.17 |
| gross pinned to one | +0.180, t 0.57 | +0.703, t 2.43 | +0.474, t 2.22 |
| no portfolio scaling | +0.228, t 0.73 | +0.688, t 2.37 | +0.467, t 2.19 |
| at the base's gross, unlevered | +0.156, t 0.49 | +0.748, t 2.50 | +0.450, t 2.06 |
| the gate's row on §11's sensitivity panel | +0.069, t 0.22 | | |

2,788 sessions in the gate window. The rows under the first are unconditional, are not
among §11's declared sensitivities, and are printed for the record and not chosen
between.

**C0 passes, to the letter only**, as the first reading said and for the same reason.
What the audit adds is how little the sign is worth:

- across the 138 cells, the 2016-2026 figure runs from −0.083 to +0.767, positive in
  112;
- across the constructions §4 admits, it runs from −0.083 to +0.266 and is positive in
  22 of 24; the two negative cells are the pinned book on the sensitivity panel;
- on the headline panel alone it is positive in all 8, from +0.179 to +0.253, and no t
  reaches 1.

The premium is not dead on this universe the way it is on US equities: before 2016 it
reads +0.613 with a t of 2.18, gross. It reads lower after 2016, a difference of about
one standard error that this sample does not resolve. That is a description of one leg,
gross, on 46 instruments. It is not a tradable result: the next section prices it.

## C1: what was fixed before any number

§10 names C1's question, "does the consolidating state improve the reversal leg by at
least the MDE", and not its statistic. KC1 says "as KA2": a portfolio gap in net excess
Sharpe below 0.331 is UNDERPOWERED, never a pass. Everything below was written in the
script's docstring and committed before the instrument was run.

| piece | definition |
|---|---|
| the base | the M3 headline book, 46 instruments, as levels A and B read it |
| the state | level A's state, unchanged: BOCPD on ER63, 21-session dwell, lagged one session |
| leg R as held | the demeaned sign across the instruments the base holds, at the same risk scale, rescaled each session to the base's gross (§10 prescribes this step for level B) |
| the arm | the base's own exposure on trending sessions, leg R on consolidating ones, **the base's portfolio multiplier on both** |
| C1 | Sharpe(arm) − Sharpe(base), net of headline costs, in excess of cash; stated sign positive |
| threshold T | the largest of the locked 0.331 and the pair's own tree-corrected readings |

Two locked rules pull apart at this level, and one had to give. P-E requires the arm's
gross to stay within 2% of the base's, in mean, median and p95; §13 requires daily
volatility targeting. A demeaned leg carries less volatility per unit of gross than a
directional one, so an arm held at its own 10% target would carry more gross than the
base. The arm carries the base's multiplier instead: P-E holds exactly, and the arm's
volatility is an outcome, reported below. Whether an arm at its own target would have
stayed inside the 2% was not measured by committed code.

**The criterion.** A verdict the lock gives "whatever it reads" is fixed by the
instrument before any mean is read. C1 is then read once all the same, because §9 lists
it as reported and §8 makes α and β mandatory for every conditioned arm, and the
reading cannot lift that verdict. The first committed version said such an arm would
not be read. An independent review, made before the first run, objected that not
reading a primary the lock lists as reported is itself a deviation and saves no
correction; the criterion was amended, still before any number existed.

**The expectation**, declared from arithmetic: dead on cost, void by KX, and a threshold
of 0.7 to 0.9. Every part held.

## The instrument: three verdicts before a mean is read

4,969 usable sessions, 2007-08-23 to 2026-09-10. The state is level A's to the digit:
244 changepoints, trending on 47.5% of sessions, 128 state changes after the dwell.

| rule of the lock | limit | measured | |
|---|---|---|---|
| P-E, relative gap in gross | 0.02 | 2 × 10⁻¹⁶ | holds, by construction |
| KZ, cap binding | 5% of sessions | 0.00% | holds |
| **§6, incremental cost** | 3.31% a year, 0.331 of Sharpe | **+6.07% a year, +0.590** | **dead on cost** |
| **KX, β on the base** | 1 ± 0.05 | **0.572** | **void** |
| §9, power | 0.331 | **0.865** | underpowered in advance |

- **Cost.** The arm turns over 267 times a year against 58 for the base. The instrument
  expected it: the sign of a 5-session return was expected to flip on about a fifth of
  sessions (an expectation written in the script, not a measurement; the turnover is
  the measurement). At the headline schedule the arm
  pays 7.65% a year against 1.58%. The death line is read in both of §6's units, per
  cent a year and Sharpe, because they agree only at a 10% volatility; it is crossed in
  both. The arm dies at 1.58 bp of blended round-trip cost in the first unit and at about
  1.6 bp in the second (2.90 × 0.331 / 0.590, from the printed figures), and pays 2.90.
  **The line is the locked one, and that is an asymmetry to know.** §6 defines the death
  line as "the tree-corrected MDE of 0.331 Sharpe". For the threshold T this document
  sets 0.331 aside as a bar the pair cannot resolve, and uses the pair's own 0.865. Had
  the death line been moved the same way, the cost would not reach it: 0.590 against
  0.865, and the arm would die near 4.2 bp, above the 2.90 it pays. Both choices were
  written before any number and both go against the arm, the locked line because §6
  gives it as a number and T because a bar should not be easier than the sample allows.
  "Dead on cost" therefore means dead against the line the lock wrote, not against the
  pair's own resolution. The KX verdict does not depend on this.
- **KX.** An arm that holds a market-neutral leg on half the sessions cannot have a β
  of 1 ± 0.05 on the book it replaces. β is 0.572 and the correlation 0.583. KX did not
  void C1 by measurement: it voided it on the day the lock was written. The exposure
  rules of §8 and §12 were written for the speed switch of level A and applied to every
  level without that check.
- **Power.** The tree-corrected readings are 0.851 / 0.856 / 0.865 at blocks 21 / 63 /
  126, and 0.611 for the rotation null. The locked 0.331 was derived for an arm
  correlated 0.88 to 0.93 with the base. This pair resolves 0.865.
- **The rescaling of leg R** is mild in the median (1.05) and reaches 2.59. On 18 of
  2,607 consolidating sessions one instrument carries more than three times its own
  `0.10 / σ₆₃`, 4.50 at most. The per-instrument risk scale is therefore not untouched
  at this level, which the docstring declares.
- **In notional the leg goes where the base never does, and this was not declared
  before the reading.** §5 caps the *scale* `0.10 / σ₆₃` at 3.0, so the base never holds
  more than 3.0 of any instrument. A demeaned sign can be near 2 in size: an instrument
  whose scale already sits at the cap then carries far more. On consolidating sessions
  the largest position of leg R has a median of 3.32 and reaches 9.07; a position
  exceeds 3.0 on 1,729 of the 2,607 sessions, most often in SHY, AGG and TIP, two of
  which pay the highest cost rate. The gate's leg has the same property (5.22 at most,
  1,503 of 2,788 sessions). The lock caps the scale and not the position, so this is
  inside its letter; it concentrates cost, and it was found by the independent
  recomputation, not by the instrument. `scripts/describe_ahl_level_c_positions.py`,
  `docs/artifacts/ahl/c1_positions.txt`.
- The arm's volatility is 10.34% against 10.54% for the base, so the denominator is not
  where a gap could come from.

## The reading

One trial, logged to the register before it was printed.

| | |
|---|---|
| fixed before the reading | DEAD ON COST (§6) and VOID BY KX (§12) |
| **gap, net of headline costs** | **−0.825 of Sharpe** (HAC lag 6 t of the daily difference −3.63) |
| conservative / stress columns | −1.407 / −2.662 |
| threshold T | 0.865 |
| rotation null (P1) | centred at −0.657; the gap sits at its 14.8th percentile |
| volatility switch, reversal when volatility is high / low | −0.350 / −0.829 |
| P-B | α −7.18% a year (t −3.53), β 0.572 (se 0.027) |
| five consecutive folds | −0.331, −0.690, −0.998, −1.278, −0.772: none positive |

The gap is inside (−T, T), so the reading's own label is **UNDERPOWERED, never a
pass**. It does not matter: the verdict was fixed before it.

That label must not be read as "the loss is unresolved". T is a minimum detectable
effect at 80% power, 3.77 standard errors; the label is the comparison the table
committed to. As a test against zero, the gap is 3.6 bootstrap standard errors below it
and the HAC t of the daily difference is −3.63, beyond the tree-corrected 2.638: **the
arm loses, significantly, in the direction opposite to the stated one.** Most of that
is cost. Before costs the arm earns 2.35% a year against 4.87% for the base (the net
figures below plus each book's cost above).

| | base | arm |
|---|---|---|
| net excess return a year | +3.29% | −5.30% |
| volatility | 10.54% | 10.34% |

The gap at the base's volatility is −0.815: it is all in the numerator.

Two descriptive readings, reported and not tested:

- **A content-free switch loses almost as much.** Rotating the state against the
  calendar gives −0.657 on average. The state's own timing adds −0.17 to that, the
  wrong way, and sits at the 14.8th percentile of its null. The loss is the cost of
  holding a 5-day leg at all, not something the state does.
- **The state sorts the two legs the wrong way round.** Gross Sharpe by state:

  | | leg R | leg S |
  |---|---|---|
  | consolidating, 2,607 sessions | +0.074 | +0.633 |
  | trending, 2,362 sessions | +0.718 | +0.448 |

  The device holds R where R earns +0.074 and gives up S where S earns +0.633. The
  thesis asked for the opposite on both lines. These are four gross sub-sample Sharpes
  on a state that changes 128 times; no interval is attached, and none of them is a
  finding.

## What this does and does not say

It says that the level-C device, as the lock defines it, cannot pass on this universe:
its cost alone is 1.8 times the locked death line, the lock's own exposure rule voids it
whatever it earns, and what it did earn is a significant loss.

It does **not** say that "the effect is absent" in the sense §14 reserves for a
powered panel test. C1 is a portfolio test that resolves 0.865 of Sharpe. A gross
conditional effect of ordinary size, positive or negative, is invisible to it. The
only thing measured with any force here is cost.

It does not say that reversal is dead on cross-asset instruments either. Gross, the
leg reads +0.447 over the whole sample with a t of 2.17. At the turnover it needs,
that is not a book.

## Deviations declared

All in `docs/PROTOCOL_FREEZE.md`, rows of 2026-11-28:

- C0 recomputed from the frozen text, not blind; the published figure withdrawn;
- C0 read twelve minutes before the lock was committed;
- the arm not held at its own 10% volatility, because P-E forbids it at this level;
- leg R rescaled to the base's gross, which moves per-instrument risk scales;
- the cost death line read in both of its units, against the locked 0.331 while the
  threshold T uses the pair's own 0.865;
- a volatility-driven switch added as a control, in both directions;
- the criterion amended once after independent review, before the first run;
- positions of leg R above 3.0 in notional, found after the reading.

One label in the instrument's output is loose: the conservative and stress rows of
"Sharpe at each book's own volatility" divide by the headline volatilities. No verdict
uses those two rows.

The register holds two new rows, family `ahl_level_c`: C0, which had never been
logged, and C1.

## Where the tree goes

Nowhere further. `docs/RESULTS_AHL.md` is the closure, and it says what the tree
does and does not establish, level by level. The one reading that was still owed when
this document was written, A1 on the headline leg (126, 10), was ordered and made on
2026-11-28: −0.191 points for a threshold of 1.59, killed by KA1
(`RESULTS_AHL_LEVEL_A.md`).
