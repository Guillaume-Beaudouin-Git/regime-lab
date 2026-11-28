# Projet Big Data — régimes de marché. Consignes pour les sessions Claude Code

L'état du projet, l'inventaire des données et ce qui reste sont dans `AVANCEMENT.md` : lis-le d'abord. Ce
fichier ne garde que ce que le dépôt ne dit pas de lui-même.

## Le dépôt

- Depuis le 22/09, tout le programme tient dans ce dépôt, qui est public. Les anciens dépôts `macro-momentum` et
  `reversal-lab` sont dans `chantiers/` avec leur historique. Les identifiants de commit cités comme preuves de
  pré-enregistrement ont tous changé à la réécriture d'historique du 29/10 : cite ceux d'aujourd'hui, et lis ceux
  des documents verrouillés à travers `docs/COMMIT_MAP.md`. Les anciens dossiers `1_Etude_principale/`, `2_Chantiers_derives/`,
  `4_Feuille_de_route/` et `5_Plans_de_recherche/` n'existent plus ; les deux documents verrouillés qui les citent
  sont couverts par la correspondance de `docs/PROTOCOL_FREEZE.md`.
- Rien sur les stratégies de trading personnelles de Guillaume, aucun chemin absolu, aucun nom ni chemin de son
  dépôt privé : on écrit « le dépôt privé voisin » (règle appliquée le 21/09 puis le 22/09).
- Aucune ligne d'attribution dans les commits, ni `Co-Authored-By` ni `Claude-Session`. Guillaume a arrêté les
  `Co-Authored-By` partout le 13/11 (« Oui il faut arrêter les co-authored partout. ») et laissé le reste à la
  session principale (« Fait au mieux »), qui a tranché ainsi parce que l'historique de ce dépôt public a été
  nettoyé de ses signatures le 29/10 : les trailers « Co-Authored-By: Claude » en ont été retirés et `origin/main`
  a été force-poussé (voir la fin d'`AVANCEMENT.md` pour réaligner un clone).
  Il reste 35 commits publiés (du 08/09 au 21/09) qui portent une ligne `Claude-Session` : la réécriture du 29/10
  n'a retiré que les `Co-Authored-By`. Guillaume a écrit le 28/11 « On supprime tout les "Claude-Session" » pour
  les nouveaux commits, et, pour l'historique déjà publié, « on garde tel quel » : pas de réécriture.

## Deux sessions en parallèle

- Une deuxième session peut tourner en même temps et ne voit que le disque. Commite tout, mets la raison dans le
  message, et tiens à jour ce fichier, `AVANCEMENT.md` et `pilotage/feuille_de_route/TACHES.md`.
- Le dossier de travail est partagé : n'ajoute que tes fichiers, avec des chemins explicites, jamais `git add -A`.
- Plan Bridgewater (lancé le 24/09 par Guillaume) : la session du compte B construit
  l'outillage, le verrou, les instruments et les lectures. L'autre session ne touche pas à
  `regime_lab/construction/`, `scripts/*bridgewater*`, `scripts/fetch_spf.py`, `tests/test_bridgewater_*`,
  `docs/PRESPEC_BRIDGEWATER.md`, `docs/RESULTS_BRIDGEWATER*`, `docs/artifacts/bridgewater/`, `data/raw/spf/`, ni
  aux lignes `bridgewater` de `data/trials.parquet`. Recouvrement connu, à déclarer dans le verrou : l'idée 3
  « Couverture » (`docs/RESULTS_COUVERTURE.md`) et l'idée 4 « Budget de risque » (`docs/RESULTS_BUDGET_RISQUE.md`).

## Nature du projet (Guillaume, 23/09 et 13/11)

- Ce n'est pas un mémoire : c'est un projet de cours de M2, restitué par une présentation d'une dizaine de minutes
  au format entreprise. L'oral a eu lieu le 25/09 ; le dossier remis est `docs/presentation/dossier_regimes.pdf`
  (`scripts/build_dossier.py`, étiquette `dossier-2026-09-25`). Depuis le 28/11 (décision de Guillaume), le
  dossier, les deux PDF de présentation et les decks restent tels que remis : une correction s'écrit dans
  `docs/ERRATA.md`, pas dans ces documents. Les trois scripts `scripts/build_*.py` n'écrivent plus que la page
  HTML ; leur option `--pdf` écraserait un document remis, ne l'emploie pas sans son ordre. Ces scripts, les
  trois pages HTML et les pages Markdown ne donnent aucun niveau d'une stratégie privée : seulement l'agrégat de
  leurs Sharpe et l'effet du filtre sur chacune.
- L'objectif (Guillaume, 13/11) : « l'objectif n'est pas les stratégies, mais bien l'identification du régime ou
  de la tendance, du sentiment. » Il remplace l'objectif de trading du 23/09 (stratégies dépendantes du régime),
  abandonné le 13/11 : un document plus ancien qui le porte encore ne le remet pas en vigueur.
- Un résultat d'identification se juge sur les mesures que le dépôt emploie déjà : exactitude équilibrée, kappa,
  rappel, spécificité et changements d'état par an contre les récessions NBER, face à une règle de volatilité d'une
  ligne (`docs/artifacts/temoin_nber.txt`) ; R² incrémental sur la volatilité future (`docs/RESULTS_CRISE.md`, test P) ou
  sur les rendements futurs (`AVANCEMENT.md` §0), avec son t. L'hygiène reste la même : critère pré-enregistré, walk-forward, placebo, MDE.
- Pour une étude qui teste un usage en trading (dimensionnement, interrupteur) : coûts de tête institutionnels,
  futures 1 bp, matières premières 1,5 bp, actions US 5 bp, ETF sans future 7,5 bp ; les colonnes prudente et de
  stress restent rapportées à côté. Les barèmes déjà verrouillés ne changent pas.

## Ce qui reste

Les priorités sont dans `AVANCEMENT.md` §4 et §5, et c'est Guillaume qui les fixe : ne choisis pas à sa place.
- Le plan Two Sigma est fermé depuis le 23/09 (`docs/RESULTS_TWOSIGMA.md`) : il n'y a plus rien à lire, et
  `scripts/run_twosigma_tree.py` refuse toute seconde lecture.
- L'arbre AHL est fermé depuis le 28/11 (`docs/RESULTS_AHL.md`, niveau C dans `docs/RESULTS_AHL_LEVEL_C.md`). Le
  pré-enregistrement verrouillé est `docs/PRESPEC_AHL.md` (commit `6a3e41b`, `92e4e9e` avant la réécriture du
  29/10) ; ne le modifie pas. C1 a été lu une fois et `scripts/run_ahl_level_c.py` refuse toute seconde lecture.
- A1 d'AHL a été lu sur la jambe principale (126,10) le 28/11, sur l'ordre écrit de Guillaume : il tombe sous KA1
  (Δ −0,191 point pour un seuil de 1,59). `scripts/run_ahl_level_a_headline.py` refuse toute seconde
  lecture. Plus rien de l'arbre AHL n'est dû.
- `pilotage/mesures_brutes/` est versionné depuis le 28/11, sans chemin absolu ni privé. Quatre de ses scripts
  lisent des données du dépôt privé voisin par une variable d'environnement et ne se relancent pas d'ici.

## Citer les résultats sans les déformer

Les résultats eux-mêmes sont dans `AVANCEMENT.md` §0-1 et les `docs/RESULTS_*.md`. Ce qui suit dit comment les
citer.
- Le 93,2 % d'exactitude équilibrée contre le NBER (`docs/artifacts/temoin_nber.txt`) repose sur deux récessions
  seulement (2008-09, 2020), et la même méthode réduite à 30 variables sur 1926-2026 n'en reconnaît que 6 sur 14,
  pas mieux qu'une règle de volatilité (`docs/RESULTS_LONGHIST.md`). Ne cite pas le 93 % sans ces deux faits.
- Le +3,93 points de R² sur la volatilité future est « au-delà d'une règle de volatilité passée », jamais « au-delà
  du VIX » : au-delà du VIX il n'ajoute que +0,20 point, t −1,34 (`docs/RESULTS_CRISE.md`, test P).
- Depuis l'audit du 28/11 (`docs/RESULTS_AUDIT_BASELINES.md`) : le 84,0 % est la meilleure de deux règles de
  volatilité sur 21 jours, pas « la meilleure règle d'une ligne » ; une règle de drawdown fixée avant tout modèle
  fait 90,9 %, et des règles d'écart de crédit 87,6 à 93,1 %. Le +3,93 est mesuré au-delà du *rang* de la
  volatilité : au-delà de son *niveau*, +0,91 point (t −2,28 ; −1,98 avec un retard d'un an). Ne cite ni le
  93,2 % ni le +3,93 comme un avantage sur les règles simples.
- AHL niveau B est indécidable, ce qui n'est pas un échec.
- `states_offline.parquet` est la version **avec recul** (chaque bloc de six mois réétiqueté en le connaissant en
  entier), pas une version « avec latence ». L'étude de barrière et une sensibilité de T1 l'ont utilisée sous ce
  mauvais nom : leurs résultats valent a fortiori, leur intitulé est faux. La série utilisable en temps réel est
  `states.parquet`.
- Un écart sous son MDE ne « aide » pas et le centile du placebo ne mesure pas le hasard : il compare les dates de
  l'état à des dates tirées au hasard. Le momentum coupé en stress vaut +0,166 pour un MDE de 0,395 (t 1,05).
- 54 essais (couplages, bascules refuge sur neuf stratégies, budget de risque) ont été pré-enregistrés dans le dépôt
  privé voisin : dis-le chaque fois que tu écris « critère écrit avant la lecture » à leur sujet. Le registre
  d'essais est un minorant : dix scripts et les deux chantiers n'y écrivent pas.
- L'arbre AHL ne contient qu'un négatif résolu : A1, sur ses deux jambes (Δ −0,191 point pour un seuil de 1,59 sur
  (126,10) ; −0,068 pour 2,12 sur (63,5)). Dis « l'instrument ne voit rien », pas « l'effet est de signe
  contraire » : un écart à 12 % de son seuil n'a pas de signe résolu. B1 est indécidable. C1 est mort sur les coûts et nul par KX, deux verdicts
  fixés avant sa lecture (−0,825 de Sharpe net sous un seuil de 0,865) : cela ne dit pas que « l'effet est absent ».
  La porte C0 vaut +0,253 de Sharpe brut (t 0,84), jamais +0,067 : ce chiffre du 22/09 n'avait pas de code.
- Le livre de 9 stratégies à 1,52 de Sharpe brut (2005-2026) n'est pas un résultat de régime, et c'est un plafond :
  sans coût, stratégies choisies en connaissant ces années.
- Le SJM entre en stress tard et y reste pendant les reprises, en partie à cause des réestimations : trois des six
  entrées en stress d'A′ tombent un jour de réestimation (le filtrage repart de `train.tail(252)` dans
  `regime_lab/models/base.py`).
- La portée exacte des mesures, et ce qu'elles ne disent pas, est dans `pilotage/plans_de_recherche/ARBITRAGE.md`
  §6. Pour une étude qui teste un usage en trading, une piste neuve qui réunit les quatre propriétés du « septième
  dispositif » (latente ordonnée par la
  volatilité, moins de ~2 transitions par an, usage de dimensionnement ou d'interrupteur, objet de dimension
  effective inférieure à 4) tombera sur le même placebo d'une ligne : elle doit différer sur au moins un axe et le
  chiffrer.

## Règles dures

Pour toute étude :
- Signal en T−1, trade en T, sans exception ; HAC lag 6.
- Tests multiples : Šidák sur la famille testée dans l'étude, jamais de pénalité par un compteur global
  (décision du 30/10).
- Walk-forward d'au moins 5 plis, réellement évalués.
- Au moins 30 instruments pour une affirmation transversale.
- Le nombre de modifications d'une hypothèse et le DSR se rapportent à titre informatif ; ce ne sont pas des portes
  (Guillaume, 13/11 : « On garde les 3 modifs et le DSR à titre informatif, c'est juste qu'ils ne suffisent pas en
  tant que portes. »).
- Ces deux règles (Šidák sur la famille de l'étude ; trois modifications et DSR à titre informatif) valent pour les
  études à venir : les documents verrouillés gardent leurs règles d'origine, et un écart se déclare dans
  `docs/PROTOCOL_FREEZE.md`.
- Bootstrap stationnaire par blocs, via `regime_lab/analysis/bootstrap.py`.
- Placebo apparié sur toute affirmation conditionnelle.
- Un écart sous le MDE est UNDERPOWERED, pas un PASS.
- Un critère s'écrit et se commite avant de toucher la donnée.
- Un document verrouillé ne se modifie pas : les écarts vont dans `docs/PROTOCOL_FREEZE.md`.

Pour une étude qui teste un usage en trading (dimensionnement, interrupteur), en plus :
- Rendements nets en excess, seule métrique de décision.
- Ciblage de volatilité quotidien.

## Les sept pièges qui se sont produits ici

1. Un chiffre publié sans code commité, sept fois ; la cinquième, les scripts des mesures qui ont fondé les cinq
   plans vivaient dans un dossier temporaire. Relance le code avant d'écrire un nombre, et n'écris pas une mesure qui
   compte dans un dossier temporaire. La sixième : la porte C0 d'AHL (+0,067), dont le script n'a jamais été
   retrouvé et dont le chiffre ne se reconstruit pas. La septième : les deux lignes « cible de volatilité » de la
   réplication de Shu (0,61 et 0,62), qu'aucun script ne produit, et dont la première est dans le dossier remis.
2. La troncature déguisée en signal, deux fois.
3. Un NaN qui se lit comme un verdict : tout script de décision refuse de rendre un verdict sur une lecture non finie.
4. Comparer des niveaux de prix à des rendements : `trend_universe*.parquet` stocke des prix.
5. Le gain qui passe par le dénominateur : montre qu'un gain n'est pas un gain d'exposition.
6. Affirmer une cause sans l'avoir vérifiée. Le 22/09, l'écart de 7,26 contre 9,10 alarmes par an a d'abord été
   attribué à une standardisation non causale ; la vraie cause était le type de rendement (log contre simple),
   corrigé dans `49bdba0`.
7. Décrire un réglage au lieu de le mesurer. Le 25/09, « le Sparse Jump Model garde au plus 10 variables » a remplacé
   « ≈ 10 effectives » partout, alors que `max_feats = 10` borne le nombre effectif et que 17 à 24 variables gardent
   un poids non nul (`scripts/measure_sjm_sparsity.py`).

## Environnement

```bash
uv sync --all-packages --extra dev     # un seul .venv à la racine, les trois paquets en éditable
.venv/bin/python -m pytest -q          # environ 900 tests au 28/11 (903 avec données), 5 à 6 min
.venv/bin/ruff check .                 # doit rester propre ; la CI (tests.yml) lance ruff sur regime_lab, scripts, tests
```

- Toujours `.venv/bin/python`, pas le Python système. Si le dossier est déplacé, recrée le venv
  (`rm -rf .venv && uv sync --all-packages --extra dev`) plutôt que de réparer les chemins.
- `data/` est gitignoré (inventaire dans `AVANCEMENT.md` §3). `scripts/run_phase2.py` prend 15 à 20 minutes et
  réécrit `states.parquet` : ne le relance pas à la légère.
- `.env` (gitignoré) contient `FRED_API_KEY` et, depuis le 28/11, trois emplacements du dépôt privé voisin, un par
  variable (`.env.example` les décrit) : `scripts/run_barrier.py` en lit deux (le simulateur de barrière et ses
  règles), `scripts/audit_vehicle_coverage.py` et `scripts/apply_m1_realignment.py` le troisième (les futures
  quotidiens). `SIMULATOR_PATH` n'est plus lue. Aucun nom de dossier ni de module du dépôt privé ne s'écrit dans
  le code : un nouvel emplacement passe par `regime_lab.config.private_location`.
- Le gitignore global de la machine contient `config.py` : un nouveau fichier de ce nom s'ajoute avec `git add -f`.
- La littérature (PDF sous droits) est hors du dépôt, dans le dossier `3_Litterature/` voisin.
