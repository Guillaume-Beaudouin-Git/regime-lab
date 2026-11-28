# Réfutation — angle : multiplicité et puissance

Cible : `run_m3_evaluation.py`, `RAPPORT_EVALUATION.md`, `evaluation.txt` (a4).
Contrôles : `check_power.py`, `check_count.py`, `check_gate.py` (ce dossier).
Venv : `regime-lab/.venv/bin/python`. Rien n'a été écrit dans le dépôt.

Le script a été relu intégralement puis ré-exécuté. `diff evaluation.txt rerun.txt`
est **vide** : la sortie est reproductible au bit près. Tous les chiffres ci-dessous
sont recalculés, pas lus.

---

## Ce qui tient, et qui a été vérifié plutôt que cru

- **Le bootstrap est bien stationnaire par blocs.** `regime_lab/analysis/bootstrap.py`
  implémente Politis-Romano (blocs de longueur géométrique, continuation avec
  probabilité `1 − 1/mean_block`, enroulement en fin d'échantillon) ; la branche iid
  n'est atteinte que si `mean_block <= 1`, or les blocs employés sont 21, 63, 126.
  `paired_sharpe_difference` tire **le même chemin d'indices pour les deux jambes**,
  donc la comparaison reste appariée. Aucune implémentation maison, aucun `np.random
  .choice` sur les rendements, aucun `shuffle` dans le fichier.
- **HAC lag 6 partout où un t est rapporté.** 12 appels à `hac_t`, tous via
  `sm.OLS(...).fit(cov_type="HAC", cov_kwds={"maxlags": 6})`, comptés par
  instrumentation du module.
- **Aucun écart sous le MDE n'est appelé PASS.** `verdict_label` renvoie
  UNDERPOWERED pour K3 (+0,131) et K4 (+0,014), et les deux lectures (§8 réfutation
  / §10 sous-puissance) sont portées ensemble.
- **Les trois longueurs de bloc sont reportées** pour les MDE de K3 (0,300/0,314/0,335
  recalculés, 0,246/0,264/0,273 verrouillés) et de K4 (0,043/0,048/0,052).
- **Le compte d'essais existants est complet** : 83 `config_hash` distincts dans
  `data/trials.parquet`, repris tels quels.

---

## R1. K5 — le PASS est produit par une ligne de code non déclarée

`run_m3_evaluation.py:689` :

```python
distinct = trials.dropna(subset=["m_sharpe"]).groupby("config_hash")["m_sharpe"].mean()
```

`data/trials.parquet` contient **5 à 10 Sharpe par `config_hash`** (médiane 10). Cette
ligne les **moyenne**, ce qui écrase la dispersion d'un facteur **4,90** : sd 0,2274 sur
les Sharpe effectivement journalisés, sd 0,0471 après moyennage. C'est ce 0,0471 qui
devient `V[SR]` en ligne 706, et `V[SR]` décide entièrement K5.

Le même fichier, quatre collapses également défendables, N = 87 dans les quatre cas :

| pool | n | sd[SR] | SR₀ | SR − SR₀ | K5 |
|---|---|---|---|---|---|
| moyenne par config + 4 bras (**la lecture prise**) | 61 | 0,0471 | +0,117 | **+0,286** | PASS |
| médiane par config + 4 bras | 61 | 0,0986 | +0,245 | +0,158 | PASS |
| première ligne par config + 4 bras | 61 | 0,1574 | +0,391 | +0,012 | PASS |
| **les 480 Sharpe journalisés + 4 bras** | 484 | 0,2265 | +0,562 | **−0,159** | **KILL** |

Point de bascule : K5 passe à KILL dès sd[SR] = 0,1624. La lecture retenue est à
0,0471, soit **3,45× sous** son propre point de bascule ; la lecture littérale du
fichier est **1,39× au-dessus**.

Aggravant : le pool importé n'est pas celui d'une recherche sur le livre de tendance.
Les 57 configurations porteuses d'un Sharpe sont `family = jump` (50) et
`sparse_jump` (2) au `stage = calibration`, plus les cinq dispositifs A/A'/B/C/C' —
c'est la grille de calibration du **classifieur**, dont les Sharpe moyennés se
serrent entre 0,281 et 0,566. Bailey–López de Prado demande la variance des Sharpe
**de la recherche que l'on défle**, sur la même unité de mesure que le candidat ; ici
un Sharpe plein échantillon unique (M3, +0,403) est comparé à un SR₀ calibré sur des
moyennes de 5 à 10 fenêtres, dont la dispersion est mécaniquement réduite de √n.

Test indépendant du même point : la dispersion que le **pré-enregistrement lui-même**
publie pour ce livre (§1, tableau D2 : 0,163 / 0,269 / 0,410 / 0,638 / 0,375 / 0,586 /
0,316 / 0,498) vaut sd = 0,1611 → SR₀ = +0,400 → excès déflaté **+0,003**. Avec D1
ajouté (13 valeurs) : +0,016.

Le bloc `DECLARED` fixe `trials_existing_distinct: 83` et **rien** sur l'estimateur de
variance. Le seul contrôle de robustesse que le rapport porte sur la déflation est le
compte (N = 87 contre N = 91) — j'ai mesuré ce qu'il déplace : **0,001**. Le paramètre
testé est celui qui ne décide rien ; celui qui décide tout n'est jamais varié.

| N | SR₀ | SR − SR₀ |
|---|---|---|
| 87 (titre) | +0,117 | +0,286 |
| 90 (+ bras tronqué défectueux, §8(k) fidèle au §3, drop21) | +0,117 | +0,285 |
| 91 (conservateur du rapport) | +0,118 | +0,285 |
| 1 000 | +0,153 | +0,249 |
| 10 000 | +0,182 | +0,221 |

## R2. K5 — la lecture du critère a été choisie après coup, et c'est celle qui ne mord pas

Le §8 écrit « DSR ≤ 0 ». Le rapport observe qu'une probabilité ne peut pas être ≤ 0 et
retient l'excès déflaté. Mais la convention de la source d'où vient la statistique
retient une stratégie à **DSR > 0,95**. Mesuré, sous les quatre pools :

| pool V[SR] | DSR probabilité | verdict sous « excès > 0 » | verdict sous « prob > 0,95 » |
|---|---|---|---|
| lecture prise | 0,9133 | PASS | **KILL** |
| D2 du pré-enregistrement | 0,5063 | PASS | **KILL** |
| D1+D2 | 0,5298 | PASS | **KILL** |
| les 15 constructions de ce run | 0,8269 | PASS | **KILL** |

Sous la lecture conventionnelle, K5 se déclenche dans les **quatre** cas, y compris
celui du rapport. Le rapport reporte 0,9132 à côté du verdict, ce qui est honnête ;
il n'écrit nulle part que sous l'autre lecture le critère tue. Le bloc `DECLARED` ne
fixe pas la lecture : elle a été tranchée après avoir vu les deux.

## R3. La conclusion revendique sur la porte 0,70 une résolution que son propre bootstrap n'a pas

Le §9 du rapport : « Ce que l'étude établit, **sans réserve** : ce livre de tendance à
46 instruments ne franchit pas une porte de recherche à 0,70 ». Mesuré sur la série du
titre, 2 000 tirages, bootstrap stationnaire par blocs :

| bloc | IC95 | P(tirage > 0,50) | P(tirage > 0,70) | P(tirage < 0) |
|---|---|---|---|---|
| 21 | [−0,047 ; +0,854] | 0,333 | **0,093** | 0,038 |
| 63 | [−0,018 ; +0,812] | 0,318 | **0,085** | 0,035 |
| 126 | [−0,015 ; +0,779] | 0,311 | **0,057** | 0,029 |

0,70 est **à l'intérieur** de l'intervalle à 95 % aux trois longueurs de bloc. L'écart
observé à la porte vaut 1,37 erreur-type de Lo. Le rapport applique un standard
inférentiel au seuil 0,50 (« ce que l'étude n'établit pas : que le livre est
au-dessous de 0,50 ») et un standard de point au seuil 0,70 (« sans réserve »), dans
le même paragraphe, et l'asymétrie va dans le sens qui fait paraître la conclusion
plus tranchée qu'elle n'est.

## R4. La puissance du test de niveau n'est jamais écrite

Plus petit Sharpe autonome résoluble contre zéro, SE de Lo (2002), 80 % de puissance,
α = 5 % : **0,638** à 23,2 ans, **0,642** sur l'échantillon actif de 22,96 ans. La
porte est à 0,70, soit 0,06 au-dessus. Le §10 du pré-enregistrement conclut « le
niveau H est **powered** » — contre zéro, ce qui est vrai et n'est pas la question
posée par une porte à 0,70. Le rapport ne mentionne ni 0,638, ni 0,642, ni aucune
puissance du test de niveau : `grep -i "résolu|0,63|0,64|puissance"` ne rend que des
occurrences relatives aux paires K3/K4. La question posée par le protocole — une porte
à 0,70 est-elle décidable sur cet échantillon — reste sans réponse écrite.

## R5. La perte maximale, seconde jambe de la porte, ne porte aucune incertitude

`max_drawdown` n'est calculé qu'en point estimate (lignes 169, 226, 1029). Or c'est la
statistique la plus instable du rapport et elle porte la moitié du verdict
RESEARCH_PASS. Même bootstrap que pour le Sharpe, même série :

| bloc | IC95 de la perte max | P(perte max > −25 %) |
|---|---|---|
| 21 | [−59,6 % ; −20,8 %] | 0,117 |
| 63 | [−55,1 % ; −20,9 %] | 0,119 |
| 126 | [−52,6 % ; −20,9 %] | **0,120** |

−25 % tombe à l'intérieur de l'intervalle aux trois longueurs. 12 % des rééchantillons
du même livre rendent une perte maximale moins profonde que la limite de la porte.
La phrase « Sa perte maximale dépasse la limite de la porte dans les deux
constructions » est vraie du point estimate et n'est pas établie au-delà.

## R6. Un choix de longueur de bloc non reporté, sans conséquence — mais c'en est un

`run_m3_evaluation.py:545` fixe le bloc à **126** pour l'intervalle de K1, et lui seul
est rapporté. Le §12 n'exempte les trois longueurs de bloc qu'« reportées sans choisir
entre elles ». Mesuré : le verdict survit aux trois (bornes basses −0,047 / −0,018 /
−0,015, l'intervalle contient zéro partout). La direction de l'omission est
**contre** le livre — c'est au bloc 21 que la cause du quasi-passage est la plus forte
(borne haute +0,854, P(>0,50) = 33,3 %). Cosmétique, mais c'est bien une sélection.

## R7. Combien de comparaisons ont réellement été regardées

Compté par instrumentation d'un run complet :

- **156** appels à `sharpe()` hors bootstrap et hors placebos ;
- **800** Sharpe supplémentaires à l'intérieur des deux placebos (2 × 400) ;
- **2 000** évaluations de Sharpe pour l'IC de K1, **24 000** pour les six MDE ;
- **12** t de Newey-West ;
- **16 constructions distinctes** du livre, dont 4 seulement comptent comme essais
  (N = 87) et 8 dans le compte conservateur (N = 91).

Les trois manquantes au compte conservateur sont nommables : le bras régime **tronqué
défectueux**, que le §12 vise explicitement (« including configurations abandoned
after one look ») ; la construction **fidèle au §3** (+0,505) et la variante **drop21**
(+0,490) du §8(k), que le §12 rend essais rétroactivement dès qu'un choix est fait
entre elles — et le rapport fait ce choix (« Le titre n'est pas changé », décidé après
avoir vu les deux lectures). Le compte défendable est donc ≥ 90. Mesuré : SR₀ passe de
+0,117 à +0,117. **La lettre du §12 est enfreinte et le chiffre ne bouge pas** — ce qui
est la démonstration que le compte n'est pas ce qui décide K5.

Aucune correction pour tests multiples n'est appliquée aux t rapportés : ni Bonferroni,
ni Holm, ni Benjamini-Hochberg, ni AMTP n'apparaissent dans le fichier. Les trois t
primaires (K1 +1,73, K3 +1,86, K4 +0,97) échouent tous à un Bonferroni sur 3 tests
seulement (|t| > 2,39 requis). La direction est conservatrice — tous les verdicts sont
déjà des échecs — mais la règle dure du §13 (« correction pour tests multiples dès que
n_tests > 1 ») n'est satisfaite que par la déflation K5, dont R1 et R2 montrent qu'elle
ne tient pas.

## R8. P2, le seul placebo qui teste le signal, est absent et son absence n'est pas déclarée

Le §11 spécifie trois placebos et les dit obligatoires. Le run n'en exécute que deux :
`grep -i "shuffl"` ne rend rien dans `run_m3_evaluation.py`, et le titre du §8 du
rapport est « Les deux placebos », qui redéfinit silencieusement l'ensemble. P1
(rotation du chemin de levier) et P3 (exposition appariée) sondent tous deux le
**chemin d'exposition** ; rien dans la batterie ne donne une distribution nulle au
**signal de tendance lui-même**. Le rapport laisse la question de niveau ouverte à
+0,505 sur la construction fidèle au §3 : le placebo manquant est précisément celui
qui pourrait dire si ce quasi-passage survit au hasard. Le rapport déclare plusieurs
faiblesses contre lui-même ; celle-ci, non.

## R9. La règle K2 s'effondre en une seule condition, satisfaite à sa frontière

`wf_sign_flip_reference` définit un retournement comme un pli de signe opposé au signe
plein échantillon. Le Sharpe plein échantillon étant positif, **tout pli négatif est un
retournement**, donc « ≥ 3 positifs ET < 2 retournements » équivaut à « ≥ 4 positifs
sur 5 ». Le rapport énonce les deux conditions comme si elles étaient indépendantes
(« les deux tiennent ») ; en réalité une seule est en jeu et le résultat est exactement
à sa frontière — 4 positifs, 1 retournement ; un cinquième pli négatif tuait K2.
Taille du test sous un nul symétrique : P(≥ 4/5) = **0,1875**, contre 0,5000 pour la
règle telle qu'énoncée. K2 est donc un test plus strict que le rapport ne le dit, et
un test faible en valeur absolue — ce que le rapport reconnaît par ailleurs (« ce
n'est pas une défense »).

---

## Verdict

Non solide, mais l'erreur ne va pas dans le sens qui sauverait le livre.

Le cœur du travail résiste : reproductibilité au bit près, bootstrap stationnaire par
blocs authentique et apparié, HAC 6 partout, trois longueurs de bloc reportées pour
K3 et K4, aucun écart sous le MDE promu en PASS, compte des 83 configurations
existantes honoré. Les verdicts K1, K3, K4 ne bougent sous aucun de mes contrôles.

Ce qui ne tient pas : **K5**. Son PASS n'est pas une propriété du livre, c'est une
propriété d'une ligne de code non déclarée (`groupby(...).mean()`, ligne 689) qui
écrase la dispersion des essais d'un facteur 4,90, combinée à une lecture du critère
tranchée après coup. Sous les Sharpe tels que `data/trials.parquet` les journalise,
l'excès déflaté vaut −0,159 et K5 **se déclenche**. Sous la convention usuelle de la
statistique, K5 se déclenche aussi, et sous les quatre pools. Le rapport présente
comme contrôle de robustesse la variation du compte d'essais, qui déplace la réponse
de 0,001, et ne varie jamais la variance, qui la déplace de 0,45.

Et **la conclusion revendique plus de résolution qu'elle n'en a** : le bootstrap du
rapport lui-même place 0,70 à l'intérieur de son IC95 aux trois longueurs de bloc, et
place −25 % à l'intérieur de l'IC95 de la perte maximale, avec 12 % des rééchantillons
au-dessus de la limite. « Sans réserve » n'est pas soutenu. Le plus petit Sharpe
résoluble de cet échantillon, 0,638 à 23,2 ans et 0,642 sur les 22,96 ans réellement
utilisés, n'est écrit nulle part alors que la porte est à 0,70.

Gravité : un verdict sur six ne survit pas, et une phrase de conclusion doit être
retirée. Le résultat de l'étude — le livre meurt, H-a et H-b ne sont pas établies —
n'est pas renversé ; il est renforcé, puisque K5 correctement déflaté tue lui aussi.
