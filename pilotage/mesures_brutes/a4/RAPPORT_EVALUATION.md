# M3 — évaluation contre les six critères d'arrêt du §8

Pré-enregistrement : `docs/PRESPEC_TREND_VEHICLE.md`, verrouillé le 2026-09-21.
Registre d'amendements : `docs/PROTOCOL_FREEZE.md`.
Script : `run_m3_evaluation.py`. Sortie : `evaluation.txt`, `evaluation.json`.
Rien n'a été écrit dans le dépôt.

Le livre meurt sur K1 et les deux hypothèses subsidiaires ne sont pas établies.
Ce rapport dit aussi où ma propre implémentation s'est trompée, et où la
construction commitée s'écarte du §3 d'une manière qui déplace K1 de part et
d'autre de son seuil.

---

## 0. Ce qui a été décidé avant de lire le moindre résultat

Le pré-enregistrement laisse quatre points ouverts. Ils sont fixés dans le bloc
`DECLARED` en tête du script, imprimés avant le premier Sharpe, et chacun est
adossé à une source du dépôt plutôt qu'à un choix.

| point ouvert | lecture retenue | source |
|---|---|---|
| « exposition financée » (§7) | exposition **signée** des huit instruments sans véhicule future | l'algèbre de `w_i(r_i − r_f)` ; c'est la lecture que D1 emploie en passant 0,520 à 0,413 |
| famille de régime | `A' sparse jump` | `DECLARED["primary_family"]` de `run_barrier.py` |
| covariable de régime | **mélange**, pas remplacement | voir §5 ci-dessous |
| « retournement de signe » (K2) | pli de signe opposé au signe plein échantillon du même bras | — |

Le taux 3 mois est lu à `available_at`, jamais à `period`. La variante littérale
du financement — tout le brut doit être financé, le 0,145 de D1 — est reportée
dans `evaluation.json` sous `funding_gross_sharpe` et ne remplace rien.

**Déclaré contre l'étude.** `states_offline.parquet` est le ré-étiquetage **avec
recul** (`regime_lab/models/base.py` : *« the same block assigned with hindsight,
used only to price latency »*). Il favorise H-b. Une réfutation sous cette série
vaut a fortiori ; un passage aurait exigé la série en ligne. La série en ligne est
reportée comme sensibilité et donne le même verdict.

---

## 1. Échantillon et intégrité de construction

Échantillon actif **2004-07-07 → 2026-09-10, 5 785 séances**. Le livre tient entre
30 et 46 instruments, médiane 46, **aucune séance sous 30**. Aucune date n'est
supprimée faute de prix : un instrument sans cotation porte une exposition nulle
au lieu de tronquer le panneau.

Quatre quantités déjà mesurées par `scripts/run_m3_construction.py` sont
recalculées ici indépendamment et retombent dessus :

| quantité | ici | gelée |
|---|---|---|
| rotation, construction épinglée | 15,358×/an | 15,36 |
| rotation, M3 | 58,921×/an | 58,92 |
| volatilité réalisée M3 | 10,90 % | 10,90 % |
| brut médian M3 | 3,080 | 3,08 |

**Signal en T−1.** Le même livre avec le chemin d'exposition décalé d'une séance
dans chaque sens : +0,574 en même séance (interdit), **+0,403 tel que construit**,
+0,345 avec une séance de plus. La chaîne causale perd quand on la retarde et
gagne quand on l'avance, ce qui est la seule vérification disponible de l'endroit
où le décalage mord.

---

## 2. Les bras, nets et en excess

Colonne de décision : `headline`. Toutes les colonnes du §6 sont reportées.

| bras | brut | **headline** | conserv. | stress | ALL_CASH | perte max | rotation | brut moyen |
|---|---|---|---|---|---|---|---|---|
| épinglée | 0,417 | **0,272** | 0,172 | −0,059 | 0,093 | −15,9 % | 15,36× | 1,00 |
| **M3 (le titre)** | 0,612 | **0,403** | 0,259 | −0,074 | 0,141 | −29,5 % | 58,92× | 3,20 |
| M3 sensibilité M1 | 0,646 | **0,431** | 0,282 | −0,061 | 0,164 | −30,5 % | 60,26× | 3,29 |
| M3 panneau stocké | 0,625 | **0,412** | 0,264 | −0,077 | 0,147 | −31,2 % | 59,61× | 3,25 |
| M3 + régime | 0,635 | **0,418** | 0,267 | −0,080 | 0,155 | −29,4 % | 59,09× | 3,19 |

Aucun signe ne bouge entre `headline` et `conservative` : aucun résultat n'est
reporté comme indécis pour ce motif. La colonne `stress` met tous les bras en
négatif, y compris la construction épinglée — à 5 bp sur les futures et 30 bp sur
le cash, ce livre ne paie plus ses frais.

Décomposition de M3, colonne headline : rendement brut **6,67 %/an**, coût
**1,57 %/an** (23,5 % du brut), financement **0,71 %/an**, **net en excess
4,39 %/an** pour 10,90 % de volatilité. L'exposition signée moyenne sur les huit
instruments cash est +0,456, contre un taux 3 mois moyen de 1,77 %.

**M1 déclaré contre lui-même.** Le réalignement rend au livre une observation
d'une séance plus fraîche, la direction qui flatte un backtest. Mesuré : panneau
stocké 0,412, M1 titre 0,403, sensibilité M1 à trois séries 0,431. **La réparation
n'a pas flatté** — le panneau réparé lit sous le panneau non réparé. Aucun verdict
ne bouge entre les trois.

---

## 3. K1 — niveau : **KILL H**

**Sharpe net en excess du titre : +0,403**, contre un seuil de 0,50.

- IC95 par bootstrap stationnaire par blocs (bloc moyen 126, 2 000 tirages) :
  **[−0,015 ; +0,779]**. L'intervalle contient zéro.
- t de Newey-West à 6 retards sur le rendement quotidien moyen : **+1,73**.
- Colonne conservative : +0,259. Pas de changement de signe.

K1 se déclenche. H est tuée : le livre réparé ne bat pas le seuil que le
pré-enregistrement lui a fixé avant de le mesurer.

**Réserve, et elle est sérieuse — voir §8(k).** Sur la construction que les mots
du §3 impliquent, le même livre lit **+0,505**, soit 0,005 au-dessus du seuil.
Aucune des deux lectures ne tranche le niveau : 0,50 tombe à l'intérieur du même
intervalle de bootstrap.

---

## 4. K2 — walk-forward : **PASS**

`regime_lab.models.protocol.walk_forward`, cinq plis, partitionnés et imprimés
avant la lecture du moindre résultat de pli.

| pli | fenêtre | séances | M3 net excess | épinglée |
|---|---|---|---|---|
| 0 | 2014-07 → 2016-12 | 636 | +0,072 | +0,147 |
| 1 | 2016-12 → 2019-05 | 636 | **−0,190** | −0,419 |
| 2 | 2019-05 → 2021-10 | 635 | +0,244 | +0,077 |
| 3 | 2021-10 → 2024-04 | 636 | +0,676 | +0,185 |
| 4 | 2024-04 → 2026-09 | 634 | +0,555 | +0,634 |

**4 plis positifs sur 5, un seul retournement de signe.** K2 passe (il faut ≥ 3
positifs et < 2 retournements).

Déclaré contre l'étude : le défaut de `walk_forward` entraîne sur dix ans, donc
les cinq plis ne couvrent que 2014-07 → 2026-09 et la première décennie de
l'échantillon n'est jugée que par K1. L'outil nommé est employé tel que nommé. Les
cinq blocs égaux sur tout l'échantillon actif sont reportés sans choisir entre les
deux partitions (§12) : +0,942 / +0,170 / +0,262 / −0,013 / +0,602, soit 4/5
positifs également.

---

## 5. K3 — dimensionnement : **sous le MDE, H-a non établie**

M3 contre la construction épinglée qu'il remplace, mêmes dates, 5 785 séances.

- M3 **+0,403**, épinglée **+0,272**, **écart +0,131**.
- t de Newey-West à 6 retards sur la différence quotidienne : **+1,86**.
- Écart sous la colonne conservative : +0,087. Le signe ne bouge pas.
- MDE recalculé sur cette paire, bootstrap stationnaire, 2 000 tirages :
  **0,335** (bloc 21), **0,314** (63), **0,300** (126). Le MDE verrouillé est
  0,273 / 0,264 / **0,246**.

L'écart est sous le MDE verrouillé **et** sous la résolution propre de la paire.
Les deux lectures sont portées ensemble parce qu'elles ne disent pas la même
chose : le §8 fait d'un écart sous le MDE la **réfutation de H-a**, le §10
interdit de l'appeler un passage et le nomme **UNDERPOWERED**. Ici c'est la
seconde qui est soutenue par les chiffres — l'effet est plus petit que ce que
cette comparaison peut voir. Ce n'est en aucun cas un passage.

Conséquence publiable, telle que le §15 l'écrit : **le ciblage de volatilité
n'est pas démontré comme la couche de base universelle que la pratique
revendique**, au moins pas net de coût sur cet univers. Il ajoute 0,131 de
Sharpe et 43,6× de rotation par an.

---

## 6. K4 — régime : **sous le MDE, H-b non établie. La ligne régime se ferme.**

### L'implémentation, écrite avant de regarder le résultat

H-b exige que l'état entre comme **une** covariable du budget de risque et
**jamais** comme un interrupteur. Remplacer σ₆₃ par un σ conditionnel à l'état
ferait de l'état la **seule** covariable et, l'état étant binaire, produirait un
levier à deux niveaux — un interrupteur sur le budget de risque sous un autre nom.
Le titre est donc le **mélange** :

```
sigma_regime(t) = sigma_63(t-1) x [ sigma_hat(etat = s(t-1)) / sigma_hat(poole) ]
```

les deux `sigma_hat` étant des écarts-types expanding estimés strictement avant
*t*, l'ensemble décalé d'une séance. L'estimateur réalisé reste en place et l'état
n'apporte qu'un niveau relatif estimé sur le passé. Aucun paramètre libre : le
bras n'ajoute aucun degré de liberté sur M3. Le remplacement pur est reporté comme
la lecture dégénérée, étiqueté comme telle, et compté comme essai.

### Le résultat

Échantillon commun 2005-06-22 → 2026-09-10, **5 535 séances**.

- M3 + régime **+0,418**, M3 aux mêmes dates **+0,404**, **écart +0,014**.
- t de Newey-West à 6 retards : +0,97. Écart conservative : +0,012.
- MDE de cette paire : 0,052 / 0,048 / **0,043**.
- L'écart vaut **0,3×** la résolution de sa propre paire et **0,06×** le MDE
  verrouillé.
- Sensibilités : lecture par remplacement **+0,359** (écart **−0,045**), états en
  ligne **+0,412** (écart +0,008).

H-b n'est pas établie. Sous la règle propre du §8, elle est réfutée ; sous le §10,
l'effet est sous le MDE et n'est pas un passage. Le régime quitte le budget de
risque. C'est le **sixième** dispositif indépendant à échouer, et son a priori
était bas et écrit.

### Le mécanisme, mesuré

La volatilité du livre non mis à l'échelle vaut **163,9 %** dans l'état turbulent
contre **151,6 %** dans l'état calme, **ratio 1,081**, sur **699 séances de 5 535
(12,6 %)**. La covariable ne peut déplacer le budget de risque que de la distance
entre ces deux nombres, sur la part du temps qu'occupe l'état rare. Il n'y a pas
de dispositif à construire là-dedans : le classifieur porte la variance du
**marché**, pas celle de **ce livre**.

---

## 7. K5 — Sharpe déflaté : **PASS** (et K6 : **PASS**, repris)

`data/trials.parquet` contient 805 lignes pour **83 configurations distinctes**.
Quatre configurations sont des essais sous ce pré-enregistrement — épinglée, M3,
M3 + régime (mélange), M3 + régime (remplacement) — parce qu'un choix est fait
entre les deux lectures du régime. **N = 87**.

Ne sont pas des essais (§12, reportés sans choisir entre eux) : les trois colonnes
de coût, ALL_CASH, les trois longueurs de bloc, le panneau de sensibilité M1, le
panneau stocké, la sensibilité états en ligne, les deux partitions de plis.

| | |
|---|---|
| V[SR] sur 61 Sharpe (annualisés) | 0,00222 |
| Sharpe maximum attendu sous le nul, SR₀ | **+0,117** |
| observé | +0,403 |
| **excès déflaté SR − SR₀** | **+0,286** |
| DSR comme probabilité | 0,9132 |
| compte conservateur N = 91 (tous les bras) | excès déflaté +0,285 |

Le §8 écrit « DSR ≤ 0 ». Une probabilité ne peut pas être ≤ 0, donc le critère ne
mord que sous la lecture où la quantité est l'**excès déflaté SR − SR₀**. C'est la
lecture retenue, et la probabilité est reportée à côté. K5 ne se déclenche pas.

**Rien n'a été ajouté à `data/trials.parquet`** : ce travail n'écrit pas dans le
dépôt. Les quatre lignes restent à journaliser.

**K6 est tranché** et le chiffre est repris sans recalcul : le plafond est lu sur
le **multiplicateur**, il mord sur **0,00 %** des séances. Lu sur le brut il
mordrait sur 52,24 % et ramènerait la volatilité de 10,90 % à 9,14 %, ce que K6
disqualifie. Sous la lecture retenue le plafond est **inerte** : brut médian 3,08,
p95 5,30, maximum **43,8** le 2004-07-07 — voir §8(k), ce maximum tombe sur la
première séance de l'échantillon et c'est un artefact de découpe.

---

## 8. Les deux placebos, et deux défauts que je nomme

### P1 — rotation circulaire, 400 tirages

Chaque tirage est recalculé de bout en bout : les poids impliqués par le chemin
tourné, leur coût et leur financement propres.

| chemin tourné | moyenne | écart-type | p95 | réel | **percentile** |
|---|---|---|---|---|---|
| levier de M3 | +0,265 | 0,122 | +0,449 | +0,403 | **88,5 %** |
| ratio de régime | +0,399 | 0,020 | +0,430 | +0,418 | **81,8 %** |

**Ni l'un ni l'autre n'atteint le 95ᵉ percentile.** L'alignement calendaire du
chemin de levier de M3 n'est pas distinguable au seuil de 5 % d'un alignement
tourné au hasard, et celui du ratio de régime encore moins.

**Non-biaisitude, mesurée plutôt qu'affirmée.** La moyenne du placebo de M3 atterrit
sur le livre épinglé (+0,265 contre +0,272, écart −0,007) mais **sous** la version
à multiplicateur constant de sa propre construction (+0,335, écart −0,070,
t −11,5) : un chemin de levier aligné au hasard ajoute une variance qu'un chemin
constant n'a pas. Ce biais est commun au bras réel et à chaque tirage, puisqu'une
rotation circulaire préserve exactement la distribution marginale et
l'autocorrélation du chemin, donc le percentile n'est pas contaminé. Le placebo du
régime atterrit à +0,399 contre +0,404 pour M3 aux mêmes dates, écart −0,005.

### P3 — contrôle à exposition appariée

| bras | brut moyen | Sharpe du bras | contrôle apparié | écart |
|---|---|---|---|---|
| M3 contre exposition constante | 3,20 | +0,403 | +0,272 | **+0,131** |
| régime contre M3 remis à l'échelle | 3,19 | +0,418 | +0,404 | **+0,014** |

**Aucun gain n'est un gain d'exposition, et c'est mesuré, pas asserté.**
Multiplier un livre par une constante déplace son Sharpe net en excess de
**1,11 × 10⁻¹⁶** : coût et financement sont tous deux linéaires en exposition et
le plafond est inerte, donc aucun bras ici ne peut acheter du Sharpe avec de
l'exposition. Les percentiles P3 sont les percentiles P1 (88,5 % et 81,8 %), une
rotation circulaire préservant exactement la moyenne du chemin de levier : chaque
tirage est déjà apparié en exposition.

### (j) L'erreur que ce travail a commise

La première version exigeait 504 observations **dans chaque seau d'état**. L'état
turbulent ne compte que 699 séances actives et son seau n'atteint 504 que le
**2020-04-20** : toute séance turbulente antérieure rendait un ratio NaN et était
**supprimée de l'échantillon du bras**. Le bras régime était jugé sur un échantillon
dont 2008 et mars 2020 avaient été retirés — le piège de troncature, à l'endroit
exact où il comptait.

| | séances | turbulentes | Sharpe du bras | M3 mêmes dates | écart |
|---|---|---|---|---|---|
| version défectueuse | 5 032 | 199 | +0,458 | +0,464 | −0,006 |
| réparée, règle d'abstention | 5 535 | 699 | +0,418 | +0,404 | +0,014 |

La troncature **inversait aussi le mécanisme** qu'elle servait à mesurer : sur
l'échantillon tronqué le livre paraît **moins** volatil dans l'état turbulent
(137,5 % contre 151,7 %, ratio 0,907) ; sur l'échantillon complet il l'est
**davantage** (163,9 % contre 151,6 %, ratio 1,081). Le défaut a été trouvé en
demandant pourquoi l'état turbulent couvrait 4,0 % de l'échantillon du bras contre
11,6 % de celui du livre, pas parce que le résultat changeait. Le minimum par seau
est désormais 63 — la fenêtre de volatilité que le §5 verrouille déjà — et là où
un seau n'est pas estimable la covariable **s'abstient** à un ratio de 1,0 : plus
aucune date n'est supprimée.

### (k) Le point où K1 traverse son propre seuil

`scripts/run_m3_construction.py` découpe l'échantillon **avant** de construire le
signal. Un rétroviseur de 252 séances et une fenêtre de volatilité de 63 séances
démarrent donc à l'intérieur de la découpe : le livre ne s'anime que le
**2004-07-07** au lieu du **2003-07-17** du §3, et la première estimation du
multiplicateur se forme sur une fenêtre courte — ce qui explique que le maximum de
brut à 43,8× tombe sur la toute première séance de l'échantillon.

| construction | séances | net excess | brut max |
|---|---|---|---|
| découpée d'abord (titre, commitée) | 5 785 | **+0,403** | 43,8 |
| signal construit sur le panneau entier | 6 039 | **+0,505** | 8,0 |
| titre, 21 premières séances retirées | 5 764 | +0,490 | — |

Le §3 définit son début comme « la première séance où au moins 30 instruments ont
252 séances d'historique de prix », ce qui **affirme que le signal existe le
2003-07-17** : les mots du §3 placent le rétroviseur **avant** l'échantillon, pas
dedans. Sous cette lecture, K1 manque son seuil de **+0,005** au lieu de se
déclencher. Cette marge vaut 0,02 MDE et tombe à l'intérieur de l'IC95
[−0,015 ; +0,779].

Sur la construction fidèle au §3 : conservative +0,363, perte max −29,5 %,
épinglée +0,307, **écart K3 +0,198** (toujours sous 0,246), 4 plis positifs sur 5.
Aucun autre verdict ne bouge.

**Le titre n'est pas changé.** La construction commitée est celle sur laquelle les
chiffres gelés de K6, la rotation et les rotations circulaires ont tous été
mesurés, et déplacer le titre vers le bras qui lit plus haut, après avoir vu qu'il
lit plus haut, est exactement l'ajustement que ce protocole interdit. Le point est
journalisé pour `PROTOCOL_FREEZE.md` comme question d'amendement, pas résolu ici.

---

## 9. Portes et verdict

**RESEARCH_PASS : non.** Sharpe +0,403 contre > 0,70 : non. Perte maximale
−29,5 % contre > −25 % : non. Plis positifs 4/5 ≥ 3 : oui. DSR > 0 : oui.
**PROPFIRM_PASS : non**, comme le §9 l'annonçait.

| critère | verdict | le chiffre |
|---|---|---|
| **K1** niveau | **KILL H** | +0,403 ≤ 0,50 |
| **K2** walk-forward | PASS | 4/5 positifs, 1 retournement |
| **K3** dimensionnement | sous le MDE — H-a non établie | +0,131 contre 0,246 (paire : 0,300) |
| **K4** régime | sous le MDE — H-b non établie | +0,014 contre 0,246 (paire : 0,043) |
| **K5** Sharpe déflaté | PASS | excès déflaté +0,286, N = 87 |
| **K6** plafond | PASS (repris) | mord sur 0,00 % des séances |

K1 est le critère qui décide de H. K2, K5 et K6 passent, ce qui n'est pas une
défense : ce sont des contrôles d'intégrité sur un livre dont le niveau a déjà
échoué. K3 et K4 sont les deux résultats subsidiaires publiables, et tous deux
sont des non-établissements plutôt que des démonstrations d'absence — la différence
compte et elle est portée partout.

Ce que l'étude établit, sans réserve : **ce livre de tendance à 46 instruments ne
franchit pas une porte de recherche à 0,70**, sur 22 ans, net de son propre barème
de coût et en excess. Sa perte maximale dépasse la limite de la porte dans les
deux constructions. Le ciblage de volatilité au niveau du portefeuille ajoute
0,131 de Sharpe pour 43,6× de rotation annuelle supplémentaire, sous la résolution
de l'échantillon. Le régime n'ajoute rien de mesurable, pour la sixième fois.

Ce que l'étude n'établit pas : que le livre est **au-dessous** de 0,50. K1 se
déclenche sur la construction commitée et manque de 0,005 sur celle que le §3
implique. Le seuil de 0,50 tombe dans l'intervalle de confiance des deux côtés.
La mort est propre sur la porte, pas sur le seuil de K1.
