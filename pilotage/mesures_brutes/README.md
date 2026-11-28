# Mesures brutes — les scripts derrière les cinq plans et les contre-expertises A4

Ces scripts ont produit les chiffres « mesurés avant le verrou » que citent les cinq plans
de recherche (`pilotage/plans_de_recherche/`) et les quatre contre-expertises de
l'évaluation du véhicule de tendance (`pilotage/feuille_de_route/SYNTHESE_A4_contre_expertises.md`).
Ils vivaient dans un dossier temporaire, qu'un redémarrage aurait effacé ; ils ont été
copiés ici le 22/09/2026 et commités le 28/11/2026, une fois leurs chemins nettoyés.

**Ce sont des pièces d'archive, pas du code maintenu.** Ils sont laissés tels qu'ils ont
tourné, au chemin près, et `ruff` ne les lit pas (`pyproject.toml`). Le code de référence
du dépôt est dans `regime_lab/` et `scripts/`.

## Ce qui a changé par rapport aux fichiers sauvés

- **Chemins.** Chaque chemin absolu est remplacé par la racine du dépôt, calculée depuis
  `Path(__file__)` (variable `_REPO` en tête de fichier). Rien d'autre n'est modifié dans
  le code.
- **Données d'entrée déplacées dans `data/`** (non versionné, comme toutes les données) :
  `firmes/aqr/verif/` → `data/raw/plans/aqr/` (49 secteurs et momentum Ken French depuis
  1926, 25 portefeuilles, NFCI, ANFCI, BAA) ; `firmes/bridgewater/probe/` →
  `data/raw/plans/bridgewater_probe/` (médianes du *Survey of Professional Forecasters*).
- **Données privées.** Quatre scripts lisent des données qui ne sont pas dans ce dépôt
  (prix minute et futures quotidiens du dépôt privé voisin). Ils prennent leur dossier
  dans une variable d'environnement et s'arrêtent avec un message si elle manque :
  `firmes/rentec/measure_power.py`, `measure_stability_cost.py`, `measure_timeconstant.py`
  (`REGIME_LAB_PRIVATE_MINUTE`) et `firmes/twosigma/inspect4.py`
  (`REGIME_LAB_PRIVATE_DAILY`). Leurs sorties sauvées (`firmes/rentec/*.csv`) sont
  conservées telles quelles ; elles ne se relancent pas d'ici.
- **Non repris**, parce que déjà dans le dépôt ou en double : les copies brutes des plans
  et des pré-enregistrements (les versions nettoyées sont dans
  `pilotage/plans_de_recherche/`), six copies identiques de `a4/evaluation.txt`, une copie
  identique de `a4/evaluation.json` et une de `a4/run_m3_evaluation_avant_correctif.py`.

## Où est quoi

| dossier | contenu |
|---|---|
| `a4/` | l'évaluation du véhicule de tendance avant et après son correctif de financement, ses sorties, et les quatre contre-expertises : `verif_couts/`, `verif_fuite/`, `verif_multiplicite/`, `verif_placebo/`, chacune avec son `VERDICT.md` |
| `firmes/ahl/` | mesures d'avant verrou du plan AHL (constante de temps, latentes), l'instrument du jour 1 et les sorties du jour 1. `day1_mde.py` est devenu `scripts/run_ahl_panel_power.py`. **Le script de la porte C0 n'y est pas** : seule sa sortie (`day1_c0_gate.txt`) a été sauvée, voir `docs/RESULTS_AHL_LEVEL_C.md` |
| `firmes/aqr/` | puissance et états du plan AQR |
| `firmes/bridgewater/` | quadrant, poches et puissance du plan Bridgewater, avant l'outillage commité dans `regime_lab/construction/` |
| `firmes/rentec/` | constante de temps, stabilité et puissance du plan Rentec, sur données privées |
| `firmes/twosigma/` | bibliothèque de signaux, horloge, coûts et puissance du plan Two Sigma, avant l'outillage commité dans `regime_lab/selection/` |
| `decomposition.txt`, `shu_cv.txt`, `vehicle_coverage.txt` | sorties de `scripts/run_decomposition.py`, `scripts/replicate_shu2024.py` et `scripts/audit_vehicle_coverage.py` au 22/09 |

## Relancer

Depuis la racine du dépôt, avec les données de `AVANCEMENT.md` §3 en place :

```bash
.venv/bin/python pilotage/mesures_brutes/firmes/ahl/measure_two.py
```

Le tableau de ce qui a été relancé le 28/11/2026, et de ce qui se reproduit à
l'identique, est dans `RELANCE.md`.
