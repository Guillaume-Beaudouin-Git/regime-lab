# Errata — le dossier, les deux présentations et les decks du 25 septembre 2026

Page écrite le 28 novembre 2026.

Le dossier remis au professeur et les deux présentations restent, **dans leur version
PDF**, tels qu'ils ont été remis et présentés : les PDF ne sont pas régénérés, et les deux
decks en ligne de l'oral ne sont pas modifiés. Depuis, des relectures indépendantes du dépôt
ont fait corriger plusieurs phrases et retirer un chiffre dans les autres documents. Cette
page dit, pour chaque passage concerné, ce qui est écrit, ce qu'il faut lire à la place, et
d'où vient la correction.

Documents concernés, dans `docs/presentation/` :

- `dossier_regimes.pdf`, 19 pages, étiquette git `dossier-2026-09-25` ;
- `presentation_regimes.pdf`, 18 pages ;
- `presentation_partie2.pdf`, 16 pages ;
- les deux decks en ligne de l'oral, dont les chiffres sont ceux des deux PDF de
  présentation. Ils n'ont pas été rouverts pour écrire cette page : ce qui est dit des
  PDF vaut pour eux, sans numéro de diapositive.

**Ce qui a été aligné le 28 novembre, et ce qui ne l'a pas été.** Les versions HTML de ces
trois documents et les trois scripts qui les construisent (`scripts/build_dossier.py`,
`build_presentation.py`, `build_presentation_partie2.py`) ont été alignés sur un seul
point : ils ne donnent plus aucun niveau d'une stratégie privée (§7). Tout le reste de leur
texte est celui du 25 septembre, phrases corrigées ci-dessous comprises. **Les trois PDF
n'ont pas été alignés.** Les scripts n'écrivent plus que la page HTML ; l'option `--pdf`
écraserait un document remis par une page qui n'est plus la sienne.

Aucun chiffre de tête ne change. Ce qui change, c'est ce qu'on peut leur faire dire.

## 1. Un chiffre sans code : le 0,61 de la réplication de Shu

| où | ce qui est écrit | ce qu'il faut lire |
|---|---|---|
| dossier, p. 19 (annexe, tableau des études) ; `PARTIE1_CHEMINEMENT.md` | « le Sharpe publié (0,68) reste proche de celui d'une simple cible de volatilité (0,61) » | **Aucun script du dépôt ne produit ce 0,61**, ni le 0,62 de la ligne voisine du document de réplication. Le chiffre ne doit pas être cité. Ce qui tient sans lui : le S&P 500 conservé se reproduit au chiffre près, et la conclusion repose sur le balayage des huit pénalités |

Source : `docs/REPLICATION_SHU2024.md`, note du 28/11 ; `docs/PROTOCOL_FREEZE.md`.

## 2. Les deux comparaisons de tête

| où | ce qui est écrit | ce qu'il faut lire |
|---|---|---|
| dossier, p. 2, 6 et 7 | « 84,0 % » pour « la meilleure règle de volatilité d'une ligne » ; « il dépasse d'environ 9 points la meilleure règle de volatilité d'une ligne (84,0 %, κ = 0,34) » | 84,0 % est la meilleure de **deux** règles, toutes deux sur 21 jours. Sur les mêmes jours : volatilité sur 126 jours, 89,2 % ; règle de drawdown écrite avant tout modèle, 90,9 % ; quatre règles d'écart de crédit, 87,6 à 93,1 %. Le modèle : 93,2 %. L'avance sur une règle simple est de deux points, sur deux récessions |
| dossier, p. 2 et 8 ; présentation, p. 2, 10 et 12 | « +3,93 points » de R² sur la volatilité future, « au-delà d'une règle de volatilité » | Le test contrôle par le **rang** de la volatilité, qui efface l'ampleur des crises. Au-delà de son **niveau** : +0,91 point (t −2,28 ; −1,98 avec un retard d'un an). Au-delà du HAR du livre et du VIX : +0,02. Une règle de drawdown d'une ligne, à la place de l'état, ajoute +7,48 points |

Source : `docs/RESULTS_AUDIT_BASELINES.md`, `scripts/audit_headline_baselines.py`.

## 3. « Le filtre aide le momentum »

| où | ce qui est écrit | ce qu'il faut lire |
|---|---|---|
| partie 2, p. 2 | « le filtre aide la première » ; « le couper aide » | L'écart est **sous-puissant** : +0,166 de Sharpe pour un seuil de détection de 0,395, t 1,05, dans la lecture enregistrée (avril 2002 à juillet 2026). Une règle de volatilité au 80ᵉ centile fait autant (+0,163) |
| partie 2, p. 7 | « Le filtre aide le momentum, mais sans preuve suffisante » ; « Toutes les méthodes améliorent le momentum : +0,30 avec l'or, +0,23 en coupant. Aucun des 400 placements de stress au hasard ne fait aussi bien » | Aucun de ces écarts n'atteint son seuil. Le placebo ne mesure pas le hasard d'échantillonnage : il compare les dates de l'état aux mêmes coupures à des dates tirées au hasard, dont la médiane n'est pas zéro (−0,053) |
| partie 2, p. 11 (« Couper aide le momentum (+0,23) ») ; dossier, p. 9 (tableau : « +0,23 (0,70) ») et p. 10 (note) | un gain de +0,23 en coupant le momentum en stress | Le +0,23 porte sur une fenêtre qui commence en octobre 2002 (0,47 → 0,70) et n'est pas un essai journalisé ; la lecture enregistrée, depuis avril 2002, donne +0,166. Le dossier donne les deux fenêtres en note ; la présentation ne donne que la première |

Source : `docs/RESULTS_CRISE.md` et `docs/artifacts/crise/reading.txt` ;
`docs/RESULTS_REFUGE.md`.

## 4. « Pénalisées »

| où | ce qui est écrit | ce qu'il faut lire |
|---|---|---|
| présentation, p. 13 et 16 ; partie 2, p. 2, 5, 10, 11 et 14 ; dossier, p. 19 | stratégies « pénalisées » par le filtre (tendance crypto, prime overnight) | C'est une description, pas un verdict du critère. Les 21 couplages sont classés « pas utile » ou « sous-puissant » ; les deux écarts en cause (−0,24 et −0,12) restent sous leurs seuils de détection (0,90 et 0,60) |

Source : `docs/RESULTS_COUPLAGE_STRATEGIES.md`, précision du 28/11.

## 5. Ce qui était affirmé de la méthode

| où | ce qui est écrit | ce qu'il faut lire |
|---|---|---|
| dossier, p. 2 ; présentation, p. 2 | « chaque étude ultérieure a eu son protocole déposé dans git avant sa lecture » ; « 62 usages testés, avec un critère écrit avant chaque lecture » | Vrai des études lues dans ce dépôt. 48 des 62 usages, et le budget de risque, ont été pré-enregistrés dans un dépôt privé : ici, le premier commit qui en parle est leur document de résultats. Leur ordre ne se vérifie pas depuis ce dépôt |
| dossier, p. 17 | « Annotée mais non signée ; la date de publication sur GitHub fait foi » | L'historique a été réécrit le 29 octobre et les deux étiquettes repoussées le 28 novembre. Plus rien, côté hébergeur, ne date le cadrage ni un pré-enregistrement. L'empreinte SHA-256 du cadrage prouve qu'il n'a pas changé, pas sa date ; restent l'ordre des commits et leurs dates d'auteur |
| présentation, p. 3 (« configurations testées dans le programme, toutes journalisées ») ; dossier, p. 12 (« l'ensemble des configurations journalisées du programme ») | un journal qui couvrirait tous les essais | Le registre d'essais est un minorant : le véhicule de tendance, les contrôles T1, T3 et T5, la décomposition, la barrière, la réplication de Shu et les deux chantiers n'y écrivent pas |

Source : `docs/PROTOCOL_FREEZE.md`, lignes du 28/11 ; `docs/COMMIT_MAP.md`.

## 6. Des verdicts plus forts que leurs chiffres

| où | ce qui est écrit | ce qu'il faut lire |
|---|---|---|
| dossier, p. 19 | AHL : « niveau A, réfuté sur le signe » | A1 a été lu sur la jambe principale le 28 novembre : Δ −0,191 point pour un seuil de 1,59. Il tombe sous son critère, mais à 12 % du seuil : l'instrument ne voit rien, et le signe d'un écart aussi petit n'est pas résolu. Le niveau C, fait le même jour, est un dispositif que le verrou annule |
| dossier, p. 19 | momentum macro : « falsifiées (H2 : la dispersion des taux courts de la zone euro a disparu en 1999) » | H1 est falsifiée. H2 est **sous-puissante** sur ses neuf cellules ; la dispersion nulle est celle du taux interbancaire à 3 mois, que les pays de la zone partagent par construction, et non celle des taux à 2 ans que le pré-enregistrement nommait. H3 n'est **pas montrée** |
| dossier, p. 19 | prime de retournement : « Sharpe de 3,64 dans les années 1990, −0,18 depuis 2020 : falsifiée » | Étude descriptive, sans pré-enregistrement. Sur les vraies dates de la source : 3,55 et −0,21. La prime n'est **pas montrée** depuis 2020 ; ce n'est pas une réfutation |
| présentation, p. 11 | « La valeur vient du ciblage de volatilité (+0,44 %/an), pas du régime lui-même (−0,04 %/an avec recul…) » | Estimations ponctuelles, sans erreur-type ni seuil de détection : le signe de ces écarts n'est pas montré |

Source : `docs/RESULTS_AHL.md` ; notes du 28/11 en tête de
`chantiers/macro-momentum/docs/RESULTS_H2.md`, `RESULTS_H3.md`,
`chantiers/reversal-lab/docs/RESULTS.md` et `docs/RESULTS_DECOMPOSITION.md`.

## 7. Les niveaux des stratégies privées

Sept stratégies de la partie application vivent dans un dépôt privé. Depuis le 28
novembre, ce dépôt-ci n'en donne plus les niveaux : seulement l'agrégat de leurs Sharpe
(moyenne 0,63, médiane 0,62) et l'effet du filtre sur chacune. Ont été alignés ce jour-là
les pages Markdown, les trois pages HTML, les trois scripts de construction et
`docs/artifacts/partie2/lectures_trois_strategies.txt`. **Les trois PDF ne l'ont pas été**
et montrent encore ces niveaux, aux pages suivantes :

| document | pages | ce qui s'y trouve encore |
|---|---|---|
| dossier | p. 2 | le Sharpe de la tendance crypto, seule puis coupée en stress |
| dossier | p. 9 | le Sharpe de la tendance crypto seule (tableau des trois stratégies) et le Sharpe obtenu avec chaque méthode |
| dossier | p. 10 | le Sharpe de la tendance crypto en stress et en calme, en texte et en figure |
| présentation | p. 16 | le tableau des huit stratégies, avec le Sharpe seul de chacune |
| partie 2 | p. 5 | le Sharpe de la tendance crypto en stress et en calme |
| partie 2 | p. 10 | la tendance crypto : Sharpe (dont en stress et en calme), rendement, volatilité, perte maximale et rendements par période, seule et avec chaque méthode |
| partie 2 | p. 11 | le Sharpe de la tendance crypto, seule et avec chaque méthode |
| partie 2 | p. 13 | le Sharpe de « la meilleure stratégie seule » du livre de neuf, sans son nom |

L'historique git garde aussi les versions antérieures de toutes ces pages : il n'est pas
réécrit.

## 8. Trois défauts de données découverts depuis

Ils ne changent aucun chiffre des documents remis, parce qu'ils n'ont pas été corrigés :
les corriger changerait les variables d'entrée, donc tous les résultats.

- La croissance de la production industrielle est calculée à travers les changements
  de base de l'indice : pendant un an après chacun, la variable est fausse.
- Les rendements Ken French s'arrêtent le 31 juillet 2026 et sont reportés sur les 27
  dernières séances.
- L'étude de barrière et une sensibilité du contrôle T1 ont tourné sur les états
  « avec recul », pris pour des états « avec latence ».

Source : `docs/RESULTS_AUDIT_BASELINES.md` §5 ; `docs/artifacts/audit_baselines.txt` ;
`docs/PROTOCOL_FREEZE.md`.
