# Refutation — angle: placebos and exposure

Scope: §11 P1 / P3 of the M3 evaluation, and the question of whether M3's Sharpe
gain is an exposure gain. Everything below was re-executed; no file in the
repository was written.

Reproduction: `run_m3_evaluation.py` re-run under the repo venv is **byte-identical**
to `evaluation.txt` (`diff` empty). All the placebo figures quoted in the evaluation
reproduce: M3 placebo mean +0.2646, sd 0.1215, p95 +0.4491, real +0.4029, 88.5th
percentile; regime placebo mean +0.3990, sd 0.0200, p95 +0.4299, real +0.4180, 81.8th;
P3 mean gross 3.2022 and 3.1933; scale-invariance residual 1.110e-16.

Controls: `verif_placebo.py`, `verif_regime.py`, `verif_inversion.py`, `verif_clean.py`
in this directory; raw numbers in `verif_part1..4.json`.

---

## R1. The regime placebo rotates the ratio on the wrong side of the division

`run_m3_evaluation.py:373-388` builds each draw as `m = roll(ratio, k) * other`, with
`other = clip(VOL_TARGET / sigma_63, upper=3.0)` (call site line 770-775). The arm it is
supposed to place under the null is built at line 313-317 as
`multiplier = clip(VOL_TARGET / (sigma_63 * ratio))`. The ratio **divides** in the arm
and **multiplies** in the placebo.

Measured on the regime sample (5,535 sessions):

| identity | max abs deviation from the real multiplier |
|---|---|
| `clip(V/sigma_63) / ratio` | 2.78e-17 |
| `clip(V/sigma_63) * ratio` (as shipped) | 3.91e-02 |

The first line also proves the cap is inert here, so this is not a cap-placement
question: it is an inversion. Consequence, the identity draw:

- placebo as shipped at k = 0: **+0.3812**, against the real arm's +0.4180 — off by
  **-0.0369, i.e. 1.84 placebo standard deviations**;
- placebo corrected (`other / roll(ratio)`) at k = 0: **+0.418034**, exact to 1e-17.

So the real value is not a member of the family the 400 draws are drawn from, and the
declared unbiasedness check ("placebo mean +0.399 against M3 on the same dates +0.404,
gap -0.005") is measured on a device that is not the arm under test. Corrected, 400
draws, same seed: mean +0.4028, sd 0.0165, **percentile 80.8%** instead of 81.8%.
M3's own placebo has no such defect — its k = 0 draw reproduces +0.402914 to -5.6e-17.

The K4 verdict survives. The placebo that supports it does not.

## R2. P1's verdict on M3 is produced by the burn-in, not by the book

`unscaled_weights` returns `.fillna(0.0)`, so the book-return series fed to
`portfolio_scalar` is **identically zero on the 253 sessions before 2004-07-07**. The
rolling 63-session sigma is therefore estimated on zeros at the start and `0.10/sigma`
explodes: the multiplier's median is 0.0717 and its first five values are
2.0805, 1.3355, 1.3137, 1.2711, 0.8864 — **21 sessions above 3x the median, all before
2004-08-04**. The gross of 43.77 on 2004-07-07 is that, and nothing else: on the sample
without the first 63 sessions the maximum gross falls to **7.96**.

Those 21 sessions carry the placebo. Rotating them lands a 29x multiplier on an
arbitrary date, which is where the draws' spread comes from. Same code, same seed,
same 400 draws, sample starting 63 sessions later (2004-10-04, 5,722 of 5,785 sessions):

| sample | real | placebo mean | placebo sd | percentile |
|---|---|---|---|---|
| as shipped | +0.4029 | +0.2646 | 0.1215 | 88.5% |
| minus the first session | +0.3829 | +0.2697 | 0.1079 | 86.0% |
| minus the first 63 sessions | **+0.4510** | +0.2970 | **0.0485** | **99.8%** |

The evaluation's own words call the 43.8 maximum "un artefact de decoupe, pas une
propriete du livre". On the sample cleaned of that artefact, P1 for M3 **passes the
95th percentile**, and the conclusion's sentence "les deux placebos echouent a
distinguer quoi que ce soit" is false for M3. The percentile is stable in everything
else I varied — seeds 1 / 7 / 12345 give 89.0 / 89.0 / 88.8%, 4,000 draws give 89.0% —
so the fragility is specifically the burn-in, not sampling noise.

Side effect on the headline: the same 63 sessions move K1 from +0.403 to **+0.4510**
and the K3 gap from +0.131 to **+0.1896**.

## R3. P3 is an algebraic identity, and its control changes the weighting scheme

Two measurements.

1. Scale invariance is exact — my own measurement over 8 rescalings of both books gives
   a maximum residual of **1.110e-16**. It follows that `sharpe(pinned * k) == sharpe(pinned)`
   for every k, so P3's row "M3 vs constant exposure, gap +0.131" **is** K3's gap,
   recomputed, and "regime vs M3 rescaled, gap +0.014" **is** K4's gap. P3 adds no
   information about either arm; it cannot fail once scale invariance holds.
2. The control chosen, `pinned_weights * 3.2022`, does not hold the book fixed and vary
   its exposure. The pinned book renormalises by the time-varying gross of the raw book
   (`raw.div(gross)`), which is a second conditioning device. The book actually held at a
   constant leverage is `raw * c`, whose mean gross can be set to M3's own:

| control at M3's exposure | mean gross | median gross | net excess Sharpe |
|---|---|---|---|
| `pinned * k` (the study's P3 control) | 3.2022 | 3.2022 | **+0.2719** |
| `raw * c`, mean gross matched | 3.2022 | 3.2071 | **+0.3345** |
| `raw * c`, median gross matched to 3.08 | 3.0800 | 3.0850 | **+0.3345** |

So the answer to "a constant-exposure book carrying 3.08 of gross gives what" is
**+0.3345**, not +0.2719. The +0.131 of K3 decomposes, measured:

- pinned +0.2719 -> raw at constant leverage **+0.3345**: **+0.0626**, de-pinning alone,
  no volatility targeting anywhere in it;
- raw at constant leverage +0.3345 -> M3 +0.4029: **+0.0684**, the time variation of the
  leverage, which is what M3 actually is.

Just under half of the gap the evaluation attributes to portfolio-level volatility
targeting is a change of weighting scheme. The volatility-targeting part alone is
**0.28x the locked MDE of 0.246** and 0.23x the pairing's own resolution of 0.300 — the
evaluation's "not established" reading holds a fortiori, but on a figure roughly half
the size of the one reported. On the burn-in-free sample the split is +0.0640 of
de-pinning against +0.1257 of timing, so the de-pinning share falls from 48% to 34%
but never disappears. The +0.3345 figure is already computed inside the script, as
P1's unbiasedness reference; it is simply not used where it decides something.

## R4. The channel — measured, and not reported by the evaluation

The evaluation reports percentiles in Sharpe only. Split, 400 draws, same seed:

| arm | sample | Sharpe | mean | vol |
|---|---|---|---|---|
| M3 | as shipped | 88.5% | **72.0%** | 0.2% |
| M3 | burn-in free | 99.8% | 100.0% | 1.0% |
| M3+regime (corrected placebo) | as shipped | 80.8% | 84.0% | **96.2%** |

On the shipped sample, M3's 88.5th percentile is carried entirely by the denominator —
realised vol 10.90% against a placebo mean of 13.45%, the 0.2nd percentile — while the
numerator sits at the 72nd, which is nothing. A volatility-targeting device cannot fail
that channel: it is its definition. On the burn-in-free sample both channels go extreme
(100th in the mean), so the "all denominator" reading is itself an artefact of the
contaminated sample; what survives in both readings is that the shipped percentile is
not a measurement of the book.

For the regime arm the claimed mechanism runs the wrong way: the arm's realised vol is
**10.7148%** against M3's **10.5741%** on the same 5,535 sessions (ratio 1.0133) while its
mean is 4.4792% against 4.2739% (ratio 1.0480). The covariate that is supposed to spend
less risk in turbulence raised the book's volatility; its whole non-significant gain is
a mean effect, at the 84th percentile.

## R5. Two statements asserted rather than measured

- "une rotation circulaire preserve exactement la moyenne du chemin de levier : chaque
  tirage est deja apparie en exposition". The first half is exact (mean multiplier
  0.075506 before and after rotation). The second half is false: mean **gross** across
  the 400 draws runs 3.0887 to 3.2570, sd 0.0324 = 1.01% of the level, and only **70.2%**
  of draws sit within 1% of the real 3.2022 — because the raw book's own gross varies
  over the sample. Scale invariance makes the consequence nil, which is why it matters
  only as a claim.
- "preserves the autocorrelation of the leverage path exactly" (§11). Exact for the
  circular autocorrelation; the linear sample ACF over lags 1..20 moves by up to
  **0.0148** against ACF(1) = 0.8216, the seam. Cosmetic.

## R6. One cost convention differs between the arm and its own placebo

`rotation_placebo` line 380 uses `np.diff(w, axis=0, prepend=0.0)`, charging the opening
position; `charge_by_instrument` uses `weights.diff().abs().fillna(0.0)`, charging
nothing on the first session. Measured: k = 0 under the shipped convention reads
**+0.400783** against the real +0.402914, a **-0.00213** handicap that every draw pays
and the real value does not. Re-running the 400 draws under the arm's own convention
leaves the percentile at 88.5%. Real, small, worth a line in the log.

---

## What survives

K1's kill at the RESEARCH_PASS gate survives all of this: the cleanest version of the
book I could build here reads +0.4510, below 0.50 and far below 0.70. K3 and K4 remain
non-established, more clearly than reported once the de-pinning share is removed.

## What does not

- The reported P1 verdict for M3. 88.5% is a statistic of the first 63 sessions; the
  book reads 99.8% without them, and the conclusion's "the two placebos distinguish
  nothing" is false as written.
- The regime placebo as implemented. It rotates the wrong device; its identity draw
  misses the arm by 1.84 of its own standard deviations.
- P3 as a test. It is scale invariance restated, on a control that also changes the
  weighting scheme, and it moves the attribution of K3 by roughly half.
