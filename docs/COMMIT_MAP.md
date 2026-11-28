# Commit identifiers before and after the history rewrite of 29 October 2026

On 2026-10-29 the history of this repository was rewritten to remove a trailer line from
every commit message, and `origin/main` was force-pushed (`AVANCEMENT.md`, last
paragraph). A rewrite changes every commit identifier. **The identifiers this repository
cites as proof that a criterion was committed before its result was read were written
before that date, and none of them is on `main` any more.** This table restores the link.

- Column *before* is the identifier a document may cite; column *after* is the commit
  on `main` that carries the same tree, author date and message today. `git show <after>`
  shows it.
- **Where the old identifiers resolve: nowhere, since 2026-11-28.** The rewrite of
  29 October force-pushed `main` but not the two tags, `charter-v2` and
  `dossier-2026-09-25`. For a month the hosting side therefore kept two histories: a
  fresh clone made earlier on 2026-11-28 resolved 133 of the 141 identifiers of
  column *before*, through the tags, as commits that were not ancestors of `main`, and
  with them the commit messages the rewrite was meant to remove. On 2026-11-28 the two
  tags were pushed again, onto the rewritten commits (`9523b4d` and `69bd343`), on the
  author's written order. A fresh clone made afterwards resolves none of the 141.
  **This table is now the only bridge to the identifiers cited in the locked
  documents.**
- What this means for a third party. Nothing on the hosting side dates a commit
  earlier than 2026-10-29 any more, and nothing dates the tags earlier than
  2026-11-28. Author dates were preserved by the rewrite, so the order "criterion, then
  reading" can still be read from `git log`, but an author date is declared by the
  author and not recorded by anyone else. The SHA-256 of `docs/CHARTER.html` in
  `docs/PROTOCOL_FREEZE.md` is a property of the file: it shows that the charter is the
  document that was hashed, and it does not date it.
- The hand-off documents and the hand-written results files (72 citations in 15
  Markdown files) were updated to the identifiers of column *after* on 2026-11-28. What
  is a record is not edited, and its identifiers are read through this table: the
  locked documents (`docs/PRESPEC_*.md`, `docs/CHARTER.html`), the amendment log
  (`docs/PROTOCOL_FREEZE.md`), recorded run outputs (`docs/artifacts/`), the four
  `docs/RESULTS_TWOSIGMA*.md` files, which a script writes and which quote the lock
  verbatim, the research plans, and the docstrings and constants of the code.

The table is generated from the map the rewriting tool left behind; 141 commits.

| before | after | author date | subject |
|---|---|---|---|
| `955d052` | `6d9cea2` | 2026-09-08 14:59 | Phase 0: point-in-time data contract and ingestion |
| `572006e` | `9523b4d` | 2026-09-08 15:13 | Freeze charter v2 and record the protocol hash |
| `9a11796` | `b9011d1` | 2026-09-08 15:37 | Close phase 0: real vintages, quality screen, power calculation |
| `dc7e626` | `98db23e` | 2026-09-08 15:37 | Track the point-in-time core, which .gitignore was excluding |
| `fa76f62` | `f8cd1bb` | 2026-09-08 15:48 | Phase 1: 44 features in seven families, and the test that admits them |
| `5e437f1` | `0217918` | 2026-09-08 16:08 | Phase 2: three families under one protocol, and the T2 the charter demands |
| `6d37912` | `c74c945` | 2026-09-08 16:12 | Record a boundary solution, and decline to fix it |
| `f5b4196` | `f7b0857` | 2026-09-08 16:32 | Add the missing asymmetry family, and put every phase on excess returns |
| `80df270` | `41b9f54` | 2026-09-08 16:33 | Establish that the Hurst failure is the window, not the code |
| `261c68c` | `943aeed` | 2026-09-08 16:49 | T2 fires the pre-registered stopping rule |
| `ca4e87f` | `aaf97d9` | 2026-09-08 17:11 | Charge transaction costs, and instrument detection latency |
| `d52f540` | `6bbf2af` | 2026-09-08 17:46 | Evaluate the classifier as a classifier, not as a portfolio |
| `aaef86e` | `c0ed6f4` | 2026-09-08 18:01 | The classifier works; the label ordering was inverted |
| `3664cc1` | `2020487` | 2026-09-09 23:49 | Order states by volatility, add the sizing rule, close the study |
| `e87fa02` | `3bb10f3` | 2026-09-09 23:58 | Close the two data failures properly: guard both paths, test both shapes |
| `dac9a36` | `d1297af` | 2026-09-10 01:09 | Act on the independent audit: lower four figures, declare six omissions |
| `39df8d4` | `8d1e2bc` | 2026-09-10 11:09 | Hypothesis 1 falsified; hypothesis 2 frozen before touching data |
| `8eef2b1` | `0435d79` | 2026-09-10 11:09 | The reversal premium is gone, measured before anything was conditioned |
| `5c86f28` | `8b83754` | 2026-09-10 11:17 | Hypothesis 2 falsified: the cross-section it trades no longer exists |
| `b416bd3` | `07c3d7a` | 2026-09-10 11:38 | Extensions: the volatility regime replicates, no device monetises it |
| `1ad381e` | `9e5b372` | 2026-09-10 11:45 | Salvage the validated persistence estimators and the published pages |
| `642ff0e` | `5193433` | 2026-09-10 14:20 | Freeze hypothesis 3 before touching data: macro surprises, not states |
| `57bc508` | `1509dda` | 2026-09-10 14:28 | Hypothesis 3 falsified: the placebo beats the signal |
| `0903c27` | `e790ea7` | 2026-09-10 15:26 | Replicate Shu et al. (2024): the risk reproduces, the return does not |
| `dbbd1e2` | `7a46591` | 2026-09-10 15:44 | Extensions: le code des sections 2-3 n'existait pas, il existe maintenant |
| `3779941` | `adc60c3` | 2026-09-10 15:45 | Classifier: signaler que cette page est anterieure a l'audit NBER |
| `6bf7021` | `f53bebc` | 2026-09-14 13:41 | The three promised controls, and the five folds that were never evaluated |
| `b0291aa` | `937a6af` | 2026-09-14 13:41 | The cross-section H2 traded was legislated away in March 1999 |
| `b44a29a` | `40c7270` | 2026-09-14 13:41 | H1's signal placebo was not the one that was pre-registered |
| `7901568` | `0543eef` | 2026-09-14 14:25 | The barrier does not see the regime: 89% of failing accounts never leave one state |
| `7ecad66` | `039281f` | 2026-09-21 17:16 | Find the propfirm simulator instead of assuming where it sits |
| `5fcb1a6` | `c3065b7` | 2026-09-21 18:17 | Lock the pre-registration that makes the trend book the subject |
| `56882ae` | `8a37865` | 2026-09-21 18:31 | Keep the private sibling repository out of a public repository |
| `cfc435f` | `aea2162` | 2026-09-21 18:36 | Two of the ten FX series are already aligned, and the locked repair would break them |
| `9c933d8` | `99d0690` | 2026-09-21 18:38 | Point the handoff document at the task list the other session needs |
| `d653f6f` | `ed64a36` | 2026-09-21 18:53 | Substituting the vehicle would cost 14 years and the gate with them |
| `ead0794` | `4b93dd1` | 2026-09-21 18:59 | M1 applied: the pound now falls on the day it fell |
| `28644b9` | `df14e9d` | 2026-09-21 19:07 | M3 built, and a leverage cap that means two different things |
| `588202a` | `aadd167` | 2026-09-22 00:06 | The repaired book does not clear a gate either, and the regime line closes |
| `4e9a1b6` | `5774a4c` | 2026-09-22 01:05 | Narrow a conclusion that went past its own measurement |
| `630ee16` | `cc8b6e0` | 2026-09-22 12:53 | The panel question is decidable, and it is the first power check that is |
| `92e4e9e` | `6a3e41b` | 2026-09-22 13:02 | Lock the AHL pre-registration, threshold measured, nothing read |
| `3c8159e` | `f3f8d3f` | 2026-09-22 13:06 | Wrap the line that was over the limit |
| `f5b70c1` | `c68c1eb` | 2026-09-22 13:06 | A1 refuted on the sign: the state leaves the speed ranking intact |
| `1622854` | `8b2ce60` | 2026-09-22 14:16 | Test the sign map the code claimed was tested |
| `1868379` | `b06ac5a` | 2026-09-22 14:16 | Declare regime-lab as a path dependency |
| `9e507f4` | `a503d8f` | 2026-09-22 14:16 | Nine hygiene items, and the lint baseline is clean for the first time |
| `53cd23f` | `cdcd629` | 2026-09-22 14:38 | B1: write the missing arm, then withdraw the row it fails to reproduce |
| `9602526` | `6d15761` | 2026-09-22 23:15 | AHL level B: the instrument and its criterion, committed before any MDE |
| `6812bca` | `97eda9f` | 2026-09-22 23:19 | AHL B1 undecidable at book level, not read, no trial spent |
| `733ed88` | `ed354f2` | 2026-09-22 23:22 | Merge macro-momentum into chantiers/macro-momentum, with its full history |
| `910d127` | `fa1df34` | 2026-09-22 23:22 | Merge reversal-lab into chantiers/reversal-lab, with its full history |
| `af74901` | `79a776b` | 2026-09-22 23:26 | One environment for the three studies: a uv workspace, and a clean lint |
| `4dd0eb6` | `49bdba0` | 2026-09-22 23:30 | Correct my own explanation of the 7.26 alarms: log returns, not causality |
| `3820d7d` | `98ee556` | 2026-09-22 23:36 | One repository, readable from scratch: README, AVANCEMENT, pilotage |
| `b322941` | `d126119` | 2026-09-22 23:38 | Correct my own claim: A1 was read on the sensitivity leg, not the headline |
| `22abbe0` | `7e6ea66` | 2026-09-23 01:00 | Two Sigma plan, phase 1 build: library, folds, context, placebo, protocol |
| `3b64ab2` | `0705a0e` | 2026-09-23 05:37 | Two Sigma lock audits: pin the cells, the smoothing, the kill base rate |
| `f5f04ec` | `7f21c15` | 2026-09-23 08:30 | Not a mémoire: a 10-minute presentation, and the aim behind it |
| `30f7d69` | `64dc3fa` | 2026-09-23 09:55 | Lock the Two Sigma pre-registration: approved, second-validated, audited, nothing read |
| `e23c6f7` | `7291bd7` | 2026-09-23 10:04 | Claim the Two Sigma instruments and readings for the account-B session |
| `540a778` | `abef8e4` | 2026-09-23 10:35 | Two Sigma §13.1: the shared core the three level instruments build on |
| `b737ea9` | `dcb7339` | 2026-09-23 10:38 | Month-end Treasury rally × sparse jump state: protocol and criterion, before any return |
| `df75119` | `b3a21a8` | 2026-09-23 10:43 | Month-end Treasury rally × regime: insensitive, neither coupling is useful |
| `ae6466e` | `2142617` | 2026-09-23 10:45 | Explore a faster sparse jump model, and correct a stale calibration note |
| `f2a017a` | `9c23ee7` | 2026-09-23 10:51 | Month-end Treasury × regime: add STOP (flat in stress), declared after the first reading |
| `d24e2d1` | `7765d97` | 2026-09-23 10:52 | Month-end Treasury × regime: STOP read, underpowered like REDUCE |
| `0a2ab84` | `16a441e` | 2026-09-23 10:53 | RESULTS_B1_COUPLAGE: list the third coupling in the header |
| `795e94d` | `282c9df` | 2026-09-23 13:26 | Eight strategies, alone and coupled with the regime: none helped, two hurt |
| `44410b5` | `a1a0d31` | 2026-09-23 13:50 | Presentation synthesis CSV: inputs, how each model works, results, why the sparse jump model |
| `d998925` | `6189cbe` | 2026-09-23 14:05 | Presentation deck (PDF): data, models, why the sparse jump model, results per model |
| `dfdbaea` | `59b2290` | 2026-09-23 14:19 | Presentation part 1: the path from HMM to the sparse jump model, in plain words |
| `7d5b95c` | `e0fd97e` | 2026-09-23 14:55 | Crisis objects x sparse jump state: protocol and criterion, before any conditioned return |
| `7003b51` | `0a4e2bb` | 2026-09-23 14:59 | Correct my own claim on 2018-02-05: timing explains only part of the gap |
| `d3e7c48` | `0c74de0` | 2026-09-23 14:59 | Crisis objects x sparse jump state: the one reading, 9 trials logged |
| `5d86d73` | `14fb408` | 2026-09-23 15:02 | Handoff: crisis objects x regime tested, verdict in AVANCEMENT and TACHES |
| `892683c` | `04dc365` | 2026-09-23 15:02 | Crisis objects x regime: results note for the presentation's second part |
| `5872d6b` | `9c384c4` | 2026-09-23 15:13 | Safe-haven switch: protocol and criterion, before any conditioned return is read |
| `0fefc00` | `5b775cd` | 2026-09-23 15:16 | Safe-haven switch read: no switch helps; stress states also hold the rebounds |
| `af79000` | `74ba8fb` | 2026-09-23 15:53 | Safe havens, second test: each tested strategy replaced in stress; none helps |
| `9905eb7` | `639024f` | 2026-09-23 16:08 | Two Sigma §13.1: the instruments of A, B and C, and the one CLI that runs the tree |
| `42011e9` | `0b2eddf` | 2026-09-23 21:38 | Two Sigma C-1: rule on an atom null before any reading, and harden the guards |
| `d29de38` | `5a154cb` | 2026-09-23 21:59 | Two Sigma instruments committed before any reading (§13.1 step 3) |
| `2d1315f` | `8ae9da4` | 2026-09-23 22:34 | Finish level A's reading from its artifact after the register refused a row |
| `27d2cae` | `d24d2fd` | 2026-09-23 22:35 | Two Sigma level A read: A-1 FAIL, A-2 NOT SHOWN, 2 trials logged |
| `1fc44fe` | `ce9ab2f` | 2026-09-23 22:37 | Two Sigma level B read: B-1 NOT SHOWN, B-2 UNDERPOWERED, 2 trials logged |
| `0ba0775` | `556ece5` | 2026-09-23 22:38 | Two Sigma Holm step: nothing is rejected; A FAIL, B UNDERPOWERED, C NOT SHOWN |
| `90938fe` | `f0a6ca7` | 2026-09-23 22:38 | Two Sigma level C read: C-1 NOT SHOWN (S_C = 0), C-2 BOUND, 2 trials logged |
| `74dae25` | `c96b682` | 2026-09-23 22:47 | Two Sigma sensitivities read: 14 rows, no level changes, one sign reversal |
| `e97501d` | `50e640e` | 2026-09-23 22:48 | Two Sigma: write the closure of the tree, level by level, with its numbers |
| `94338d7` | `14bc210` | 2026-09-23 22:49 | Handoff: the Two Sigma tree is read and closed |
| `e726953` | `27da239` | 2026-09-23 22:58 | Advisor note: six ranked ideas and an honest part-2 storyline, no trial spent |
| `527063a` | `96206ac` | 2026-09-23 23:01 | Retract three overstatements the advisor review caught, everywhere they appeared |
| `60d78f4` | `d72e195` | 2026-09-23 23:09 | Trials log: serialise concurrent writers with a file lock |
| `d1bc935` | `9b8262f` | 2026-09-23 23:15 | PROTOCOL_FREEZE: open the AQR sealed holdout (1971-04 to 1989-12) for the longhist study |
| `ba62a0c` | `6ddef18` | 2026-09-23 23:56 | longhist: fetch script for the 1926-2026 public series |
| `42c02c8` | `048490c` | 2026-09-24 00:00 | Couverture (idea 3): protocol, instrument and tests, before any reading |
| `b12f193` | `ea0f9f5` | 2026-09-24 00:12 | Risque (idea 6): pre-registration and instrument, committed before any reading |
| `571f1b5` | `37feeb3` | 2026-09-24 00:20 | Risque: log the 16 trial rows together at the end of the reading |
| `1e812bf` | `31459c7` | 2026-09-24 00:22 | factorsjm: pre-register one sparse jump model per factor, before any reading |
| `350f070` | `1eb8cc2` | 2026-09-24 04:52 | Risque read once: the state improves no risk forecast, on no panel and no book |
| `9762836` | `9953621` | 2026-09-24 04:52 | longhist: reduced SJM features, labels, validation metrics, verdict, and the fit script |
| `f449bb3` | `d960090` | 2026-09-24 04:52 | Couverture read, once: V2 predicts, V1 not shown, no hedge choice helps |
| `628a05d` | `9f95643` | 2026-09-24 04:54 | Couverture results: the correlation regime forecasts risk, not which hedge |
| `8e29841` | `4b4f24a` | 2026-09-24 04:54 | Risque results note: the state improves no risk forecast; the VIX improves all |
| `e6cda54` | `5102d68` | 2026-09-24 04:54 | Budget de risque (idea 4): the socle makes 1.52 gross, the regime as a risk budget adds nothing |
| `440c796` | `228e56e` | 2026-09-24 04:55 | longhist: PRESPEC committed before the fit, the validation and any reading |
| `4443d8a` | `8d27dab` | 2026-09-24 04:59 | longhist: validation (Phase A) and UMD test (Phase B) scripts, before any state is read |
| `4f1555c` | `5f03c41` | 2026-09-24 05:04 | factorsjm: instrument read before the reading; the four axes are crossed, the MDE is high |
| `3003569` | `8e063bd` | 2026-09-24 05:11 | factorsjm: the one reading — no regime book beats holding the six factors |
| `d22496b` | `d3964c4` | 2026-09-24 05:13 | factorsjm: results write-up — six regimes cross the four axes and still lose to holding |
| `88a8a8d` | `af8ddd3` | 2026-09-24 14:54 | longhist fit: skip calibration candidates already in the trials log |
| `36a8c93` | `d2f843f` | 2026-09-24 14:56 | Claim the Bridgewater plan for the account-B session |
| `10f5350` | `329b3b6` | 2026-09-24 15:16 | Bridgewater: the sleeves and the state-blind book, measured before the lock |
| `39030cc` | `6259f3b` | 2026-09-24 15:18 | Bridgewater quadrant: SPF fetch, point-in-time labels, blind measurement |
| `f43df2f` | `f6266cf` | 2026-09-24 15:25 | Bridgewater evaluation machinery: D, both balanced readings, P1/P2/P3, level C, witness |
| `bf6a580` | `93b66eb` | 2026-09-24 15:54 | longhist Phase A read: FAIL-A, and the axis-1 gate closes before Phase B |
| `aa25750` | `4379039` | 2026-09-24 15:57 | longhist Phase B instrument, committed before the single reading |
| `9779db2` | `ff65da0` | 2026-09-24 16:01 | longhist Phase B read once: B1 UNDERPOWERED, B2 NOT USEFUL, B3 UNDERPOWERED |
| `d1c4e85` | `694ae0e` | 2026-09-24 16:09 | longhist: RESULTS written; validation reports the lambda fallbacks |
| `f3b24ef` | `f15a472` | 2026-09-24 16:09 | longhist RESULTS: two sentences said more than the numbers |
| `bf28c66` | `fb8e4ec` | 2026-09-24 20:09 | Handoff: consolidate the five advisor studies; the 93% and the +3.93 carry their caveats |
| `71b14bc` | `ff45fb3` | 2026-09-24 20:38 | Part-2 provenance: drop the private book's trial-family name from the public file |
| `b65e519` | `642ebe7` | 2026-09-24 20:38 | Presentation part 2 (PDF): the filter on three strategies, six ways to use it |
| `39ef608` | `218c344` | 2026-09-24 21:05 | Bridgewater build integrated: power of the declared tests, measured blind before the lock |
| `9edad05` | `696f001` | 2026-09-24 23:37 | Part-2 matrix: deltas computed before rounding, identical to the 10-minute deck |
| `b86bb02` | `ed29d4d` | 2026-09-25 02:03 | Bridgewater lock audits: declared objects in the package, contemporaneous partition, fetch that cannot overwrite locked inputs |
| `20ab75a` | `fe4387f` | 2026-09-25 11:35 | AVANCEMENT: the 10-minute deck now has 13 slides in two styles; both links |
| `adef0cb` | `28b0eac` | 2026-09-25 15:14 | Declare three protocol deviations, fix a misattributed recall, correct the part-1 note |
| `1fbd6b4` | `eda595d` | 2026-09-25 15:18 | Both presentation PDFs: fix five overstatements before they go into the handout |
| `f740075` | `d9b3460` | 2026-09-25 16:39 | Course handout (dossier_regimes.pdf), and a retraction: A' does not keep "at most 10" features |
| `e38b81b` | `d06edac` | 2026-09-25 17:13 | Handout and README: make it plain that the code is on GitHub, and where each part is |
| `d45e27e` | `69bd343` | 2026-09-25 20:47 | Handout audit: four misleading passages fixed, the volatility rule scored against NBER, refits exposed |
| `aa33eec` | `83f8f88` | 2026-10-29 16:52 | README: English summary and CI badge at the top; add GitHub Actions test workflow |
| `d0b4a2f` | `4b165a8` | 2026-10-29 17:56 | README: name the five models, drop CLAUDE.md from the index, add a docs/ reading guide; rename the private-repo variable in run_barrier.py |
| `4eb8a78` | `9d0883a` | 2026-10-29 18:00 | README: say the project was carried out jointly by its two authors |
| `a3749ff` | `1b3d82b` | 2026-10-29 18:12 | docs/README: drop two PRESPEC/RESULTS pairs that do not exist as pairs; README: remove the stale pointer to the bottom summary, reword the joint-authorship line |
| `ce1f31a` | `4e6b881` | 2026-10-29 18:34 | README: cite the file behind the 62-uses / 13-strategies count; docs/README: link every file it names |
| `2a0dd71` | `277a7f6` | 2026-10-29 19:47 | WIP on main: 4e6b881 README: cite the file behind the 62-uses / 13-strategies count; docs/README: link every file it names |
| `6a00eab` | `6cf13ab` | 2026-10-29 19:47 | untracked files on main: 4e6b881 README: cite the file behind the 62-uses / 13-strategies count; docs/README: link every file it names |
| `a7b8f0b` | `eaa38e0` | 2026-10-29 19:47 | index on main: 4e6b881 README: cite the file behind the 62-uses / 13-strategies count; docs/README: link every file it names |
