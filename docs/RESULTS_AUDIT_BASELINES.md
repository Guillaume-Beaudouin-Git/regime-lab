# Audit of the two headline claims — what the classifier was measured against

28 November 2026. An adversarial review of the main study, made by an independent agent
asked to find the fault in the method, and then reproduced here by committed code.

```bash
.venv/bin/python scripts/audit_headline_baselines.py > docs/artifacts/audit_baselines.txt
```

**What the review did not find.** No look-ahead in the states. The standardisation is
expanding, the training slices stop strictly before each refit, the hidden Markov state
is a forward filter, state ordering uses the training window only, past blocks are never
relabelled, the penalty search uses training data only, NBER is scored against the
calendar month, and forward targets start at t+1. Every headline number reproduces from
`data/cache/states.parquet`: 93.2% and κ 0.53, +3.93 points at t −3.40, +0.030 at t 0.27,
13 changes of state, 49 refits.

**What it found.** The two positive results of the study are stated against opponents
that flatter them. Change the opponent and most of each result goes.

**The status of this document.** It is post hoc and not pre-registered. The alternatives
below were fixed after the reviewer had scored about thirty one-line rules against NBER,
so nothing here is a fair race, and no row should be quoted as "the rule that beats the
model". The rows show how far a headline moves when its opponent changes. Each family
of alternatives is shown whole. No strategy return is read; no trial is logged.

## 1. "+3.93 points of R² on forward volatility": the control is a rank

The published test regresses the forward 21-session volatility of the 60/40 book on a
control, then adds the state (`regime_lab/evaluation/predictive.py`). The control is the
**percentile rank** of the S&P 500's 21-session volatility. A rank is capped at one: it
keeps the order of 2008 and 2020 and discards how far they went. A binary state that is
on in exactly those episodes picks up the magnitude the rank threw away.

| control | sessions | R² of the control | added by the state | t, HAC lag 21 | lag 63 | lag 126 | lag 252 |
|---|---|---|---|---|---|---|---|
| **rank of S&P 21-day volatility (published)** | 6,335 | 27.4% | **+3.93 pt** | −3.40 | −2.43 | −2.10 | −2.13 |
| the same rank, expanding (causal) | 6,084 | 26.5% | +4.51 pt | −3.16 | −2.21 | −1.91 | −1.99 |
| **level** of the same volatility | 6,335 | 42.7% | **+0.91 pt** | −2.28 | −2.13 | −2.03 | −1.98 |
| log of it | 6,335 | 37.0% | +1.57 pt | −2.78 | −2.17 | −1.92 | −1.88 |
| the book's own HAR (1 / 5 / 21 / 63 days) | 6,294 | 46.9% | +0.85 pt | −2.33 | −1.94 | −1.78 | −1.77 |
| the book's HAR and the VIX | 6,294 | 53.2% | +0.02 pt | −0.32 | −0.25 | −0.23 | −0.22 |

Three things to read in it.

- **The shape of the control is most of the result.** Against the level of the very
  volatility whose rank was used, the state adds 0.91 point, not 3.93. Against the
  book's own heterogeneous autoregression, 0.85. Against that and the VIX, nothing.
  The last line agrees with test P of `RESULTS_CRISE.md` (+0.20 beyond the VIX), which
  the study already publishes.
- **The published rank is not causal**: it ranks each day within the whole sample. Made
  expanding, it changes little (+4.51).
- **The t-statistic ignores how long the state lasts.** The published lag is the
  horizon, 21 sessions. The state's mean run is 456 sessions and it has seven stress
  episodes. At a lag of a year the published −3.40 is −2.13. Over the five model
  families, Šidák asks for |t| ≥ 2.57: beyond the level, no lag reaches it.

## 2. "The one-line placebo adds nothing": that depends on the placebo

`RESULTS_FINAL.md` says the models add two to four points "beyond what a volatility
quantile already knows; the one-line placebo adds nothing at all". The placebo is a
median split of the same 21-session volatility whose rank is already in the regression.
It is nearly a coarsening of the control, so it cannot add anything. Other one-line rules
can.

| regressor, in the state's place | beyond the rank | beyond the level |
|---|---|---|
| **A′ sparse jump, the classifier** | **+3.93 pt, t −3.40** | **+0.91 pt, t −2.28** |
| median split of 21-day volatility (the published placebo) | +0.00 pt, t 0.21 | +0.05 pt, t −0.58 |
| 126-day volatility below its expanding 80th percentile | +3.28 pt, t −3.78 | +0.56 pt, t −1.92 |
| **S&P 500 within 10% of its 252-day high** | **+7.48 pt, t −5.81** | **+2.39 pt, t −4.12** |
| Baa–Aaa spread below its expanding 90th percentile | +2.94 pt, t −2.74 | +0.49 pt, t −1.58 |

The drawdown rule is the project's own reference label, written before any model
(`reliability.drawdown_reference`), not a rule found by this audit. Under the published
control it adds nearly twice what the classifier adds, and under the level it adds more
than twice. A longer volatility window gets most of what the classifier adds (+3.28 against +3.93
beyond the rank, +0.56 against +0.91 beyond the level).

## 3. "93.2% against 84.0% for the best one-line volatility rule": a weak opponent

"Best" is the better of two rules, both on a 21-session window, which switch 104 and
165 times where the classifier switches 13.

| label | balanced accuracy | κ | recall | specificity | days in stress | changes |
|---|---|---|---|---|---|---|
| **A′ sparse jump** | **93.2%** | **0.53** | 96.3% | 90.0% | 15.9% | 13 |
| 21-day volatility above its expanding median (published) | 77.2% | 0.14 | 99.5% | 54.8% | 48.9% | 165 |
| 21-day volatility above its expanding 80th percentile (published, "best") | 84.0% | 0.34 | 85.3% | 82.8% | 21.8% | 104 |
| 126-day volatility above its expanding 80th percentile | 89.2% | 0.38 | 95.6% | 82.8% | 22.5% | 34 |
| S&P 500 more than 10% below its 252-day high | 90.9% | 0.44 | 95.9% | 85.9% | 19.7% | 89 |
| Baa–Aaa above its expanding 80th percentile | 87.6% | 0.31 | 97.5% | 77.8% | 27.3% | 89 |
| Baa–Aaa above its expanding 90th percentile | 93.1% | 0.56 | 94.9% | 91.2% | 14.7% | 49 |
| Baa–10-year above its expanding 80th percentile | 89.5% | 0.35 | 98.6% | 80.4% | 25.0% | 35 |
| Baa–10-year above its expanding 90th percentile | 92.3% | 0.54 | 94.0% | 90.5% | 15.2% | 41 |

6,371 scored days, 435 of them in a recession, two recessions.

- The four credit rules are one family and must be read together: 87.6% to 93.1%. The
  90th-percentile ones were found by search and are not evidence that a credit rule
  "beats" the model. What the family shows is that **every one of its members, and the
  drawdown rule, and a longer volatility window, sits above the 84.0% the headline
  names as the best a one-line rule can do**. The credit spread is one of the model's
  own inputs.
- The honest comparison, on a rule fixed before any model, is the drawdown rule: 90.9%
  and κ 0.44 against 93.2% and κ 0.53. `RESULTS_FINAL.md` already gives it (as 91.1%);
  the headline sentence of the README does not.
- On two recessions, of which the first holds about nine recession days in ten, a gap of
  two points of balanced accuracy is not a ranking.

## 4. Since April 2022 the classifier is a constant

The state last changed on 2021-04-05. None of the 1,158 sessions since April 2022 is in
stress, the 2022 bear market included. `docs/PROTOCOL_FREEZE.md` already declares why:
at the last three calibrations no candidate penalty passes the 0.5-to-12 switches-a-year
band, and the code falls back to λ = 20, outside the grid. What it does not say is that
`models/calibrate.py` gives that band as the definition of a regime model, so by the
module's own rule those nine refits do not qualify as one.

All the incremental R² therefore comes from before 2022: +5.27 points against the rank
(t −3.92) and +1.41 against the level (t −2.69).

## 5. Defects found on the way, declared and not corrected

Each would change stored features or states, and so every result, if corrected: that is
a decision about the pipeline and it is not taken here.

- **Industrial production growth is computed across base-year changes.**
  `features/macro.py` takes `pct_change(252)` of the first-release *level*. First
  releases from different vintages are on different bases: the level falls 20.5% at the
  rebasing of December 2002, 8.6% in November 2005, 10.6% in July 2010. For a year
  after each, `mac_indpro_yoy` is wrong: it averages −19.8%, −5.6% and −5.7% over the
  twelve months that follow those three dates, when production was growing. This
  contradicts the module's own docstring. The sparse jump model gave
  these features no weight in the windows the reviewer refitted; the families that use
  all fifty features are exposed.
- **The drawdown reference reads "no stress" for its first year.** `run_evaluation.py`
  builds it on the out-of-sample prices only, so the 252-session high does not exist
  for the first 251 days, and a missing value compared with a threshold is false. All
  251 were in fact more than 10% below the high. A′ against that reference is 72.4%
  and κ 0.45 as committed, 79.3% and κ 0.63 computed on the full history. No document
  cites the first pair.
- **Ken French returns are carried forward.** The three panels end on 2026-07-31 and
  the states on 2026-09-08: for the last 27 sessions, and on every US holiday, the
  previous day's industry returns are repeated inside the rolling windows. The
  cross-sectional features keep moving on stale inputs (`xs_breadth_63` goes from +0.33
  to −0.89 over that stretch). The A′ state does not change there.
- **Two claims of the point-in-time contract are wider than the code.** Weekly jobless
  claims and the NFCI are taken at their current vintage with a lag, not as first
  releases (`data/universe.py`); `AVANCEMENT.md` and `RESULTS_FINAL.md` say so, the
  README, `OVERVIEW_EN.md` and the docstring of `data/pit.py` did not.
- **The classification metric had no criterion written beforehand.** The charter names
  NBER only as an external reference; it sets no balanced accuracy, no κ and no
  threshold. Layer 1 was added on 8 September after T2 had failed, as its commit
  message says. The README's "decision criteria written down before the results" is
  true of T2 and of the later studies, and not of the 93.2%.
- **The trial register starts after a first pass.** The commit that introduces the
  penalty calibration says the first, hard-coded pass "switched nine times in
  twenty-four years"; the 0.5 switches-a-year floor arrives in that same commit, and
  the first register row is later. "Every configuration evaluated is logged" is true
  from the calibration on.
- The exported states say US holidays "carry the previous state". They do not: the
  models run on those days like on any other, and A′ changes state on one of them.

## What this changes

Nothing in the numbers the study publishes; a good deal in what they mean.

- **"The classifier works as a classifier"** stands as a description (93.2%, κ 0.53,
  13 changes) and falls as a comparison. One-line rules written on a drawdown, on a
  longer volatility window or on a credit spread reach 88% to 93%. What the model has
  that they lack is parsimony of switching: 13 changes against 34 to 89.
- **"It carries variance"** shrinks from +3.93 points to under one once the control is
  the level of volatility and not its rank, with a t near −2 that does not survive a
  correction over the five families, and to nothing beyond HAR and the VIX.
- **The project's conclusion is reinforced, not reversed.** It already said that no use
  of the regime beats a one-line rule. This audit says the same of the two results that
  were left standing as positive.

Which of these goes into the first lines of the README, and in what words, is the
author's decision. The caveats are added where the figures are quoted; the figures
themselves are not rewritten.
