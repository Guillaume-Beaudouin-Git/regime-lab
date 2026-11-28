# AHL — the tree is closed, and what it does and does not establish

`docs/PRESPEC_AHL.md`, locked at `6a3e41b` (`92e4e9e` before the history rewrite of
2026-10-29, `docs/COMMIT_MAP.md`). This is level D of the tree, the closure §14 asks for.
It was first written on 2026-11-28 with one reading still owed, A1 on the headline leg.
That reading was ordered and made the same day; the sentences it changes are marked.

**The tree asked** whether a change-point state built on a latent that is *not*
volatility (the directional efficiency of prices, ER63), changing state several times a
year, could *select between signals* on a 46-instrument library without touching
exposure. It was the first study of the programme to leave all four axes of the six
earlier refutations at once.

**It closes without a positive result.** No level passes. One level is a resolved
negative about the mechanism. One is undecidable. The third is a resolved loss, net of
costs, of a device the lock had already voided, and says nothing about the mechanism.

## Level by level

| level | test | what happened | what it establishes |
|---|---|---|---|
| **A1** | panel: does the state shift the hit rate of the fast signal against the slow one? | **read on both legs.** Headline leg F = (126, 10), 2026-11-28: Δ = **−0.191 points** against a threshold of 1.59. Sensitivity leg F′ = (63, 5), 2026-09-22: Δ = −0.068 against 2.12. KA1 on both: negative, and far below the threshold | a resolved absence on the leg the lock names and on its sensitivity: the instrument sees 1.6 to 2.1 points and reads an eighth of that or less. The sign of so small a gap is not itself resolved |
| A2 | portfolio, speed switch | not built: A1 fell on the leg that was read, and §9 lists A2 as reported, never decisive | nothing |
| **B1** | does a correlation break predict the book's volatility miss? | **undecidable, not read**: the threshold is 49.6% of the mean miss against a limit of 25% written beforehand | nothing about the effect. The book-level test cannot see it |
| B2 | portfolio, reset covariance | not built | nothing |
| **C0** | is the unconditional 5-day reversal premium positive, gross, over 2016-2026? | **passes to the letter**: +0.253, t 0.84, recomputed from the frozen text because the figure first published (+0.067) had no code | the gate opens on a number indistinguishable from zero, whose size depends on the panel (+0.069 on the sensitivity panel) and whose sign depends on the construction |
| **C1** | portfolio: trend when trending, reversal when consolidating | **dead on cost and void by KX before any mean was read**; read once all the same: −0.825 of net Sharpe under a threshold of 0.865 | the device cannot pass, and it loses: net, the gap is 3.6 standard errors below zero, beyond the tree-corrected 2.638. Its cost alone is 1.8 times the locked death line of §6 (against the pair's own resolution, 0.865, the cost would not reach the line). Nothing about a gross conditional effect, which the test cannot resolve |

Documents: `RESULTS_AHL_LEVEL_A.md`, `RESULTS_AHL_LEVEL_B.md`, `RESULTS_AHL_LEVEL_C.md`.

## What §14 said would be written if everything fell, checked line by line

§14 promised five things for this outcome. Not all of them were earned.

1. *"The four qualifiers drop off the programme's narrow sentence, each with a number."*
   **Partly.** The four axes were crossed, and the numbers exist: the latent is
   orthogonal to volatility (r = +0.096 Pearson, −0.044 Spearman against VOL63, §1); the
   detector fires 12.81 changepoints a year and the state changes 128 times in 19 years,
   against 13 in 24 for the programme's classifier; the level-C device is gross-neutral
   by construction, though its β on the base is 0.572, which KX counts as a change of
   exposure; the object is a library and not one book. But a
   qualifier only "drops off" where a test with power said no, and that happened at one
   level: A1, now on both legs. The honest sentence is narrower than §14 hoped:

   > On 46 instruments over 2007-2026, a change-point state on path efficiency does not
   > move the relative accuracy of a faster trend signal against a (252, 21) one. On the
   > (126, 10) leg the pre-registration names, the test resolves 1.59 points and reads
   > −0.191; on (63, 5), it resolves 2.12 and reads −0.068. Both are inside their null. The
   > two other mechanisms the tree proposed could not be tested on this sample: one is
   > undecidable at book level, and the other is a device the lock's own rules void.

   *(Rewritten after the headline reading of 2026-11-28. The first version said the
   headline leg was "decidable and unread".)*

2. *"`EXTENSIONS.md` §1 gets the measured cause of its own failure."* **Yes**, from §1
   of the lock: the correlation *level* that device used is +0.594 / +0.633 correlated
   with volatility. That was measured before the lock and stands.

3. *"A pre-declared cost frontier at 13.5 bp for the whole switching family."* **Yes
   for the speed switch, and a measured one for the reversal switch.** §6 derived 13.5
   bp for F and 7.9 bp for F′ from flip rates. Level C measured its own: the reversal
   switch dies at **1.58 bp** of blended round-trip cost (about 1.6 in Sharpe units; §6's
   line has two) and pays 2.90 at the headline schedule. This device, which swaps a slow
   signal for a 5-session one on half the sessions, sits on the wrong side of the locked
   line before it earns anything. The line is the locked 0.331; measured against the
   pair's own resolution it would sit near 4.2 bp, above what the device pays.

4. *"A signal-level denominator of 138 audited legs."* **Yes, since 2026-11-28**: the
   slow leg, F′ and F on 46 instruments. Before the headline reading it was 92.

5. *"The methodological result that a panel test with ~50× the effective sample still
   sees nothing — meaning the effect is absent, not hidden."* **Yes for A1, on both
   legs, and only there.** That is the tree's one real finding, and it is a finding about method
   as much as about markets: the same sample that cannot resolve 0.33 of portfolio
   Sharpe resolves 2 points of hit rate. It must not be stretched over levels B and C.
   B1 is undecidable, **which is not a failure**. C1 resolves 0.865 of Sharpe, so
   "absent" is not a word it can support.

## What the tree says about identifying a trending regime

The project's question is the identification of regime and trend, not a strategy. Read
that way, the tree tested whether the state "trending / consolidating" identifies the
sessions where a trend signal is right.

- With power: it does not, on either leg. The slow signal beats the fast one in both
  states, and the two margins differ by 0.19 point on F (0.25 against 0.06) and by about
  0.07 on F′ (0.474 against 0.407), for thresholds of 1.59 and 2.12.
- Descriptively, without a test, the level-C reading goes the same way and further.
  Gross, the trend leg earns +0.633 of Sharpe on the sessions the state calls
  consolidating and +0.448 on those it calls trending; the reversal leg earns +0.074
  and +0.718. The label is, if anything, upside down. Four sub-sample Sharpes on a
  state that changes 128 times are not evidence. The headline reading of A1, made since,
  did not rescue the thesis either.

So the state is a different object from the programme's classifier (it is orthogonal
to volatility, and twelve times faster), and this tree gives no support for calling
what it identifies a trend regime.

## What the lock got wrong, so the next one does not

- **It was not blind where it said it was.** C0 was read twelve minutes before the
  lock was committed.
- **Its gate had no code.** The sixth published figure of the programme without its
  script, and the first inside a locked tree.
- **A1 was first read on the leg the lock had discarded.** The code fixed (63, 5) while
  §4 named (126, 10). The headline reading came two months later, on a written order.
- **Its exposure rules were written for one level and applied to three.** KX cannot
  be met by a device that replaces the leg; P-E and daily volatility targeting pull
  apart for a demeaned leg, and this construction kept the first exactly and gave up
  the second; the cap on the risk scale stops capping the position once the sign is
  demeaned. A lock should run its own kill criteria against each level's construction,
  on paper, before it is committed.
- **Its portfolio bar was one number for three arms.** 0.331 was derived for an arm
  correlated 0.9 with the base. The level-C arm is correlated 0.58 and resolves 0.865.

## Accounting

Six primaries were declared (§11). Read: A1 (first on the wrong leg, logged with
`fast=[63, 5]` and annotated, then on the headline leg, logged with `fast=[126, 10]`
and the text of the order), C0 (first by uncommitted code and never logged; now logged
from committed code), C1. Not read: B1, undecidable. Not built: A2, B2. The register
holds five rows for the tree, in families `ahl_level_a` and `ahl_level_c`.
Holm over the six rejects nothing in the stated direction: the gate reads positive at
t 0.84 and nothing else is positive. In the opposite direction C1 does reject: its
daily difference has a HAC t of −3.63 against the tree-corrected 2.638. That is a net
loss, most of it cost, of a device the lock had voided.

The C1 reading and the figures of its instrument were recomputed by an independent
agent of another model, with its own implementation; every figure matches. That
implementation is not committed: the match is reported and cannot be re-run from here.

## What stays open

- ~~A1 on the headline leg (126, 10).~~ **Read on 2026-11-28, on Guillaume's written
  order, and killed by KA1**: Δ = −0.191 points for a threshold of 1.59, recomputed
  independently to the last digit
  (`docs/artifacts/ahl/a1_headline_reading.txt`, `RESULTS_AHL_LEVEL_A.md`). Nothing of
  the pre-registered tree is owed any more.
- The panel version of B (do pairwise covariance forecasts fail after a break, across
  378 pairs) would have power. It was not pre-registered; it is a new study and is not
  opened here.
