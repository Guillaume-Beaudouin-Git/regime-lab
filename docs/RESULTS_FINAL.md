# Final results

Out of sample April 2002 – September 2026, 6,377 sessions, returns in excess of
the three-month bill, states ordered by training volatility, costs at two basis
points round trip.

**Revised 2026-09-10 after an independent audit.** Three of the figures below are
lower than the version published two days earlier. What changed and why is at
the bottom of this file.

A one-line causal rule — realised volatility below its own expanding median —
appears in every table as `· vol placebo`. It costs nothing and it decides which
of these results mean anything.

## Layer 1 — the labelling is reliable

| family | mean run | vs chance | intra-block instability | NBER bal. acc | kappa |
| --- | --- | --- | --- | --- | --- |
| A jump model | 456 d | 97× | 0.9% | 93.3% | 0.49 |
| A′ sparse jump | 456 d | 83× | 0.6% | **93.2%** | **0.53** |
| B filtered HMM | 128 d | 54× | 0.7% | 84.7% | 0.24 |
| C gradient boosting | 18 d | 9× | 0.0% | 75.0% | 0.12 |
| C′ HAR-RV | 14 d | 7× | 0.0% | 78.2% | 0.17 |
| · vol placebo | 34 d | 16× | 0.0% | — | — |

The project's own pre-registered drawdown rule scores 91.1% / kappa 0.44 against
NBER (90.9% on the 6,371 days the audit of 2026-11-28 scores, `RESULTS_AUDIT_BASELINES.md`). The models are better, by two points of balanced accuracy and nine of
kappa — a real margin, and a smaller one than "the best stress detector of the
five" suggested.

Chance-corrected agreement between methods runs 0.28 to 0.83, all positive.
Before the ordering was fixed the two camps sat at −0.39, which was one sign
error in one wrapper and nothing else.

**On the third column.** It measures disagreement between the online and offline
labels *within each six-month block*. It cannot detect a uniform lag: a model
three months late in both passes scores 1.00. For families C and C′ it is 0.00
by construction, since their offline prediction returns the online one. Measured
separately against NBER peaks, real detection latency is **0 to 13 calendar
days** — which supports the conclusion better than the number that was published
as evidence for it.

## Layer 2 — it separates variance, and only variance

| family | mean spread | MDE | detected | vol spread | MDE | detected |
| --- | --- | --- | --- | --- | --- | --- |
| A jump model | −1.02% | 19.5% | no | −6.51% | 4.5% | yes |
| A′ sparse jump | −0.46% | 21.9% | no | −6.59% | 5.0% | yes |
| B filtered HMM | −2.58% | 11.3% | no | −5.42% | 2.9% | yes |
| C gradient boosting | −0.84% | 8.0% | no | −4.54% | 2.2% | yes |
| C′ HAR-RV | −3.12% | 9.2% | no | −4.99% | 2.4% | yes |
| **· vol placebo** | −2.22% | 10.1% | no | **−3.52%** | 2.4% | **yes** |

Five out of five detect the variance separation and zero out of five detect the
mean separation — but so does the placebo, and the states are *ordered by
training volatility*, so "they separate variance" is close to a tautology on the
persistence of that order. The spread alone does not establish anything.

**What does establish it** is the marginal contribution over a volatility
quantile, and it has to be read on both targets:

| | forward RETURNS | | forward VOLATILITY | |
| --- | --- | --- | --- | --- |
| | incremental R² | t | incremental R² | t |
| A jump model | +0.022 pt | 0.24 | **+3.47 pt** | −3.46 |
| A′ sparse jump | +0.030 pt | 0.27 | **+3.93 pt** | −3.40 |
| B filtered HMM | +0.007 pt | −0.22 | +2.26 pt | −4.59 |
| C gradient boosting | +0.023 pt | 0.52 | +2.13 pt | −6.34 |
| C′ HAR-RV | +0.008 pt | −0.30 | +0.19 pt | −1.84 |
| · vol placebo | +0.000 pt | −0.03 | **+0.004 pt** | 0.21 |

**This is the study's strongest positive result and it was missing from the
first write-up.** The fitted models add two to four points of R² about forward
volatility beyond what a volatility quantile already knows; the one-line placebo
adds nothing at all. About forward returns, everything — models and placebo
alike — adds nothing.

> **Added 2026-11-28, after an adversarial audit (`RESULTS_AUDIT_BASELINES.md`).** The
> two sentences above hold for the control and the placebo that were chosen, and not much
> beyond them. The control is the *rank* of volatility, which discards the size of 2008
> and 2020: beyond the *level* of the same volatility A′ adds +0.91 point (t −2.28, and
> −1.98 at a HAC lag of a year), and beyond the book's own HAR and the VIX, nothing. The
> placebo is a median split of the variable already in the regression, so it could not
> add anything; the project's own drawdown rule, in the state's place, adds +7.48 points
> beyond the rank and +2.39 beyond the level, more than A′ on both (+3.93 and +0.91). "The study's
> strongest positive result" is a result about the rank.

## Layer 3 — timing rule against sizing rule, all eleven rows

| family | rule | Sharpe | net | vol | maxDD | CEQ | turnover |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base 60/40 | — | 0.47 | 0.47 | 10.5% | −35.6% | 2.16% | — |
| A jump | on/off | 0.54 | 0.54 | 7.5% | −22.3% | 2.66% | 0.0020 |
| A jump | sized | 0.50 | 0.50 | 10.6% | −29.3% | 2.45% | 0.0014 |
| A′ sparse | on/off | 0.55 | 0.55 | 7.9% | −22.3% | 2.80% | 0.0020 |
| A′ sparse | sized | 0.49 | 0.49 | 10.5% | −31.2% | 2.40% | 0.0013 |
| B HMM | on/off | 0.47 | 0.46 | 5.7% | −13.7% | 1.83% | 0.0077 |
| B HMM | sized | 0.50 | 0.49 | 10.6% | −30.4% | 2.42% | 0.0057 |
| C gradient boosting | on/off | 0.48 | 0.42 | 4.5% | −10.2% | 1.39% | 0.0540 |
| C gradient boosting | sized | 0.52 | 0.50 | 10.0% | −32.5% | 2.49% | 0.0393 |
| C′ HAR-RV | on/off | 0.57 | 0.50 | 5.1% | −13.4% | 1.87% | 0.0707 |
| C′ HAR-RV | sized | 0.56 | 0.53 | 11.4% | −33.5% | 2.76% | 0.0749 |

The earlier version showed seven of these eleven rows, keeping the better rule
per family on gross Sharpe — a selection on the reported metric, unannounced.
The omitted rows are not all unfavourable: C′ sized has the second-best net Sharpe in
the table (0.53, after A′ on/off at 0.55) and the second-best certainty equivalent.

Every improvement over the base book sits inside the 0.271–0.399 detection
threshold measured in T2. **At the portfolio layer nothing here is decidable.**

## What the project establishes

1. **The classification is reliable and measurable.** 93% balanced accuracy
   against NBER, kappa 0.53, persistence 83–97× chance, five methods in
   agreement, real-time latency of 0–13 days. *Added 2026-11-28, so that this figure is
   not read alone:* the test window holds two recessions only (2008-09 and 2020), and the
   same method reduced to the 30 variables available since 1926 recognises 6 recessions
   of 14 over 1937-2026, no better than a volatility rule (`RESULTS_LONGHIST.md`).
2. **What it carries is variance, not mean** — and it carries variance *beyond a
   volatility quantile*, which the placebo does not. Two to four points of
   incremental R² on forward volatility, t between −3.4 and −6.3. *Added 2026-11-28:*
   beyond the level of volatility and not its rank, under one point with a t near −2;
   see the note under the Layer 2 table and `RESULTS_AUDIT_BASELINES.md`.
3. **It is a sizing signal, not a timing signal.** An on/off rule is a timing
   rule.
4. **At the portfolio layer the question is underpowered** by a factor of two to
   four in sample length — except for A′ sparse jump, where the sample resolves
   0.27 and the measured difference is −0.03. There, the benchmark is not beaten
   and that is a measurement.

## What was corrected, and what remains open

Corrections after the audit, all lowering a published figure:

| | published | corrected |
| --- | --- | --- |
| NBER balanced accuracy, A′ | 95.1% / kappa 0.56 | 93.2% / kappa 0.53 |
| recession recall, A | 434 / 434 | 431 / 435 |
| recession recall, A′ | — | 419 / 435 |
| detection threshold range | 0.33 – 0.55 | 0.271 – 0.399 |
| sample shortfall | factor 3 to 7 | factor 2 to 4 |
| years to settle | 68 – 188 | 46 – 101 |

The NBER label had been routed through the lagged macro path, giving the
classifier up to 45 days of hindsight at every regime boundary. It is now scored
against the calendar month it describes.

*Correction, 2026-09-25.* Until this date the table read "recession recall, A |
434 / 434 | 419 / 435". The 434 / 434 was A's, but 419 / 435 is the recall of
**A′** sparse jump, the classifier behind the 93.2%. A's corrected recall is
431 / 435. Recomputed from `data/cache/states.parquet` against the calendar-month
NBER label.

Open, and declared rather than quietly omitted:

- **Stop rule 2 fires and was never announced.** The charter reduces phases 4
  and 5 to a minimal demonstration if incremental R² on forward returns is below
  0.2 point for every family. Measured: 0.007 to 0.030 point. It fires. The
  finding on forward *volatility* is what makes the study worth continuing, and
  that is a departure from the frozen rule, not a satisfaction of it.
- **Three of the six falsification tests were never implemented — closed
  2026-09-13, and two of the three weaken this study.** T1, T3 and T5 now exist
  as `scripts/run_t1_control.py`, `run_t3_control.py` and
  `run_t5_refit.py` + `run_t5_control.py`; results in
  `docs/RESULTS_FALSIFICATION.md`. What they found: **T1** — no family beats the
  one-line volatility-quantile placebo at strategy level, gaps of −0.04 to +0.06
  Sharpe against minimum detectable effects of 0.22 to 0.44 (corrected 2026-09-25: this
  line said "+0.04 to +0.06"; B and C are at −0.04 and −0.02 in the source table), and stopping rule 1
  passes on 0 folds of 5 against a threshold of 3. **T3** — the overlay sits at
  the 89th-97th percentile of its matched-exposure placebo on Sharpe and alpha
  but at the 13th-76th on mean return and the **0th on beta**: the apparent alpha
  arrives through the denominator, and the one-line placebo produces the same
  profile. **T5** — the partition is stable, adjacent refits agreeing at 73-137×
  the matched null with all 48 adjacent pairs above the 95th percentile of both
  nulls, except C gradient boost, whose traded-block ARI is 0.255 with 19% of
  blocks relabelled. T4 was described in the code as "the placebo test of the
  charter", which substituted one test for another; that remains true.
- **The five folds are declared and never used — closed 2026-09-13.** Evaluated
  in `docs/RESULTS_FOLDS.md`. The central result survives fold fixed effects
  (3.683 points, t −3.51, against 3.929 and t −3.40 pooled) and
  leave-one-fold-out, never falling below 1.74 points at t −2.42. But **two of
  A′ sparse jump's five folds contain a single state across 1,279 trading days**,
  so the charter's three-of-five stopping rule is uncomputable for it: a
  classifier with a 456-day mean run length cannot be cut into five five-year
  windows and still vary inside each one. The expanding protocol with 49 refits
  is now the declared walk-forward of record, journalled in
  `docs/PROTOCOL_FREEZE.md`, with the fold slice kept as a dispersion diagnostic.
- **The second frozen base strategy was never evaluated.** `equal_risk_momentum`
  has no call site. The charter says both are reported whatever happens.
- **Revisions are not stored.** The loader requests initial releases only, so
  `realtime_trace` is exercised by tests and not by the data. The panel serves
  the first print of a period forever, which is conservative rather than exact —
  the README claim that any past panel is rebuilt "exactly as it stood" is
  wrong, and is corrected there.
- **The trials log held 83 distinct configurations on 2026-09-10**, not the 805 evaluations
  its row count suggests; repeated runs stack duplicates.
