# Relance du 28/11/2026

Tous les scripts de ce dossier qui n'ont pas besoin de données privées ont été relancés
le 28/11/2026, un par un, depuis la racine du dépôt, sur les données de `data/` telles
qu'elles étaient ce jour-là. La sortie imprimée de chacun est dans
`sorties_2026-11-28/`, au même chemin que le script. Les sorties de septembre sont
laissées telles quelles à côté des scripts : ce sont elles que citent les plans et les
verdicts des contre-expertises.

**42 scripts relancés, 42 terminés sans erreur.** 5 non relancés :

| script | raison |
|---|---|
| `firmes/rentec/measure_power.py`, `measure_stability_cost.py`, `measure_timeconstant.py` | données minute du dépôt privé voisin |
| `firmes/twosigma/inspect4.py` | futures quotidiens du dépôt privé voisin |
| `a4/run_m3_evaluation_avant_correctif.py` | version périmée de l'évaluation ; elle écrirait par-dessus `a4/evaluation.json` |

## Ce qui se compare à une sortie de septembre

| script | sortie de septembre | résultat |
|---|---|---|
| `firmes/ahl/day1_mde.py` | `day1_mde_output.txt` | **identique**, ligne pour ligne |
| `firmes/aqr/measure_states2.py` | `out2.txt` | **identique** |
| `a4/verif_couts/check_costs.py`, `check_costs2.py` | `check_costs.txt`, `check_costs2.txt` | **identiques** (les fichiers réécrits sont les mêmes à l'octet près) |
| `a4/verif_placebo/verif_placebo.py`, `verif_regime.py`, `verif_inversion.py`, `verif_clean.py` | `verif_part1.json` à `verif_part4.json` | **identiques** à l'octet près |
| `firmes/twosigma/measure_clock.py`, `measure_clock2.py`, `measure_library.py`, `measure_library2.py` | `clock.csv`, `clock_resid.csv`, `corr_industries.csv`, `corr_multiasset.csv` | **identiques** à l'octet près |
| `a4/run_m3_evaluation.py` | `evaluation_corrigee.txt` | **identique sauf le bloc du Sharpe déflaté**, voir ci-dessous |
| `a4/verif_fuite/leak_controls.py`, `placebo_form.py`, `residual_checks.py` | les `.txt` et `.json` du même nom | **diffèrent, cause vérifiée**, voir ci-dessous |
| `a4/verif_multiplicite/check_count.py`, `check_gate.py`, `check_power.py` | les `.json` du même nom | **diffèrent, cause non examinée ligne à ligne**, voir ci-dessous |

Les 23 autres scripts n'avaient pas de sortie sauvée : la relance établit seulement
qu'ils tournent, et leurs sorties d'aujourd'hui sont dans `sorties_2026-11-28/`. Les
chiffres que les plans en tirent n'ont pas été recomparés un à un.

## Les trois écarts

**Les contrôles de fuite datent d'avant le correctif de financement.** Leurs sorties de
septembre reproduisent un Sharpe net en excès de **+0,4029** pour le livre de tendance ;
la relance donne **+0,3588**, le chiffre publié. Entre les deux, le correctif du 22/09
(`docs/PROTOCOL_FREEZE.md`, « §7 financing corrected ») a séparé la liste des
instruments à financer de celle des instruments sans future. La cause a été vérifiée le
28/11 par un recalcul fait en séance : avec l'ancienne liste (NOK, SEK, AGG, BWX, EMB,
HYG, LQD, TIP), le livre rend +0,4029 ; avec la liste actuelle (les neuf ETF
obligataires), +0,3588. **Le code de ce recalcul n'est pas commité** : les deux chiffres
sont dans des sorties commitées, l'attribution de l'écart à la liste ne se relance pas
d'ici telle quelle. Les conclusions des contrôles de fuite ne portent pas sur ce niveau mais sur
des écarts entre variantes ; elles n'ont pas été rejugées ici.

**Le Sharpe déflaté dépend de la taille du registre, qui a grossi.** `a4/run_m3_evaluation.py`
rend aujourd'hui la même sortie qu'en septembre à une exception près : le bloc K5. Le
registre d'essais comptait 83 configurations distinctes ; il en compte 758 au moment de
la relance, calibrations comprises. L'excès déflaté passe de +0,240 à −0,607 et le
verdict K5 de PASS à KILL, sans qu'aucun rendement ait changé. `docs/PROTOCOL_FREEZE.md`
classait déjà K5 comme « non établi », et depuis le 13/11 le Sharpe déflaté se rapporte
à titre informatif. Cette relance montre pourquoi : il mesure le compteur autant que le
livre.

**Les trois contrôles de multiplicité** lisent à la fois le registre et le livre. Leurs
`.json` diffèrent de ceux de septembre, ce que les deux causes ci-dessus suffisent à
expliquer en principe ; cela n'a pas été vérifié ligne à ligne.

## Refaire la relance

Un script à la fois, par exemple :

```bash
.venv/bin/python pilotage/mesures_brutes/a4/verif_fuite/leak_controls.py
```

Les scripts de `a4/` réécrivent leurs fichiers de sortie à côté d'eux : `git diff` montre
alors ce qui a changé par rapport à septembre, et `git checkout -- pilotage/mesures_brutes`
remet les sorties d'origine.
