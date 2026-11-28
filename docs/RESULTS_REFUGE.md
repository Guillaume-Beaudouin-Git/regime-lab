# Actions en temps calme, valeur refuge en stress : le test

**Question de Guillaume, 23/09.** Un détecteur de crises rapporte-t-il davantage si l'on
**achète** en stress un actif qui gagne dans les crises, plutôt que de simplement couper
une exposition ? Deux idées étaient sur la table : un actif refuge (or, obligations
d'État) ou un straddle.

**Protocole.** Il est écrit dans le script `scripts/run_safe_haven_switch.py`, commité
**avant lecture** en `9c384c4`. Il y a eu une seule lecture, soit trois essais
`safe_haven_switch` dans `data/trials.parquet`. La sortie brute est dans
`docs/artifacts/refuge/reading.txt`.
- **Base** : les actions américaines (facteur marché de Ken French, dividendes compris),
  ciblées à 10 % de volatilité.
- **Bascule** : on garde les actions quand l'état connu la veille est calme. En stress,
  on tient à la place l'une de trois jambes, chacune ciblée à 10 % de volatilité :
  - **TLT**, des obligations d'État US à plus de 20 ans ;
  - **l'or**, via le future GC=F ;
  - **de la volatilité achetée** : le swap de variance synthétique de l'étude de crise,
    acheté au lieu de vendu. C'est l'équivalent d'un straddle couvert en delta.
- **Hypothèses** : aucun coût, rendements en excès du taux sans risque.
- **Période** : octobre 2002 à juillet 2026, 5 977 séances. TLT n'existe que depuis
  juillet 2002, et sa volatilité doit être estimée sur 63 séances.
- **Critère** : le même que pour l'étude de crise. La bascule doit dépasser le seuil de
  détection, avec un t HAC de même signe et au-dessus de 95 % du placebo. Elle doit aussi
  battre la même bascule pilotée par les règles d'une ligne sur la volatilité (la
  médiane, et le 80ᵉ centile).

## Résultats

| en stress, on tient… | Sharpe (actions seules : 0,64) | Δ | seuil | perte max. (seules : −24,9 %) | 2008 | rebond 2009 | Covid | verdict |
|---|---|---|---|---|---|---|---|---|
| des liquidités (référence) | 0,60 | −0,04 | — | −17,3 % | −6,8 % | −0,6 % | −13,0 % | — |
| **des obligations d'État (TLT)** | 0,57 | −0,07 | 0,43 | −24,7 % | **+0,1 %** | −6,3 % | −11,3 % | pas utile |
| **de l'or** | **0,68** | **+0,04** | 0,31 | **−18,5 %** | −9,0 % | +14,2 % | −15,7 % | sous-puissant |
| **de la volatilité (straddle)** | 0,39 | −0,25 | 0,73 | −28,5 % | **+14,8 %** | −22,3 % | −3,2 % | pas utile |

Pour comparer, les actions seules font −22,9 % en 2008, +20,3 % au rebond de 2009 et
−17,0 % pendant le Covid.

**Les témoins.** La bascule vers l'or pilotée par la simple règle médiane de volatilité
fait **mieux** que le modèle : Sharpe 0,77 contre 0,68. Pour TLT et pour la
volatilité, les règles de volatilité et le modèle échouent tous.

## Pourquoi ça ne marche pas : les périodes de stress contiennent aussi le rebond

La ligne la plus instructive de la lecture est descriptive. Une fois ciblées en
volatilité, les **actions rapportent autant en stress qu'en calme** : Sharpe 0,62 contre
0,64. Les états de stress du modèle couvrent la chute, mais aussi les rebonds qui suivent :
2003, mars à septembre 2009, avril 2020 à mars 2021.
- Basculer vers les **obligations** protège parfaitement en 2008 (+0,1 % au lieu de
  −22,9 %), mais fait rater le rebond de 2009 : −6,3 % au lieu de +20,3 %.
- Acheter de la **volatilité** gagne +14,8 % en 2008, mais la volatilité se paie cher en
  stress, puisqu'elle y perd 11,7 % par an en moyenne. On perd −22,3 % au rebond de 2009.
  Le modèle bascule aussi tard pour le Covid : il passe en stress le 11 mars 2020, quand
  le VIX est déjà passé de 14 à 54 (son pic est à 83, le 16 mars). La volatilité est donc
  déjà chère au moment où on l'achète.
- **L'or** est la seule jambe qui gagne davantage en stress (Sharpe 0,90) qu'en calme
  (0,63). D'où le seul Δ positif et la meilleure perte maximale. Mais l'écart est huit fois
  sous le seuil de détection, et une règle de volatilité fait mieux.

## Ce qu'on peut dire en présentation

1. **Le modèle protège bien pendant la chute.** Avec les obligations en stress, 2008
   passe de −22,9 % à 0 %. Avec la volatilité achetée, 2008 devient même +14,8 %.
2. **Mais il reste en mode crise pendant le rebond, et c'est là qu'il perd ce qu'il avait
   gagné.** C'est le prix d'un modèle calme, qui ne change d'avis que rarement : il sort
   de la crise tard.
3. **L'or est la meilleure valeur refuge des trois**, mais sans résultat démontrable, et
   une simple règle de volatilité fait aussi bien.

## Limites

- Tout est sans coût. L'achat de volatilité est synthétique : le prix d'exercice est égal
  au VIX, et il n'y a pas de vraies options.
- L'or est pris sur le future continu de Yahoo, non ajusté. Sa variation quotidienne
  approche celle du prix spot.
- Il n'y a que trois épisodes de stress, et le premier est tronqué au début de
  l'échantillon (octobre 2002).
- La règle opposable de `CLAUDE.md` s'applique pleinement. La latente est ordonnée par la
  volatilité, l'horloge fait moins de 2 transitions par an, l'usage est une bascule, et
  l'objet est de dimension 1. Ce test est donc un nouveau cas de la même famille, et il
  tombe de la même façon.

---

# Deuxième test : remplacer chacune des stratégies testées par une valeur refuge

**La vraie idée de Guillaume, précisée le 23/09.** On reprend les stratégies déjà
couplées au filtre (`docs/RESULTS_COUPLAGE_STRATEGIES.md`), plus le momentum actions.
Quand le modèle est en stress, on ne fait pas tourner la stratégie : on tient à sa place
de l'or, des obligations d'État longues (TLT) ou des options, c'est-à-dire de la
volatilité achetée, sous la forme du straddle synthétique. On compare ensuite la
stratégie seule avec la stratégie + filtre + jambe refuge.

**Protocole.**
- 9 stratégies × 3 jambes = 27 tests, à 0,05/27, avec le même critère que ci-dessus.
- Chaque jambe refuge est ciblée à 10 % de volatilité. Aucun coût.
- Le protocole a été commité avant lecture dans l'étude du dépôt privé voisin, qui
  contient sept des stratégies ; cela ne se vérifie donc pas depuis ce dépôt *(précisé
  le 28/11)*. Il y a eu une seule lecture : 27 essais
  `sjm_haven_switch` dans `data/trials.parquet`.
- Les séries « seules » reproduisent exactement les Sharpe déjà publiés. Seul le
  momentum passe de 0,52 à 0,47, parce que son échantillon commence en octobre 2002,
  quand les jambes refuges deviennent disponibles.

## Résultats : Δ de Sharpe avec la bascule, par rapport à la stratégie seule

| stratégie | Sharpe seule | → or | → obligations (TLT) | → options |
|---|---|---|---|---|
| **Momentum actions** | 0,47 | **+0,30** | +0,19 | +0,00 |
| Rebond obligataire de fin de mois | 0,85 | +0,04 | −0,10 | −0,16 |
| Momentum USDJPY | privée | +0,04 | −0,09 | −0,17 |
| Cassure d'ouverture (ORB) Nasdaq | privée | +0,04 | −0,08 | −0,15 |
| Tendance or | privée | +0,02 | −0,11 | −0,18 |
| Tendance énergie, long seul | privée | +0,00 | −0,17 | −0,28 |
| Tendance or + argent | privée | −0,01 | −0,14 | −0,21 |
| Prime overnight Nasdaq | privée | −0,10 | −0,26 | −0,35 |
| Tendance crypto | privée | −0,20 | −0,34 | −0,43 |
| *les sept stratégies privées, ensemble* | *moyenne 0,63, médiane 0,62* | | | |

*(Depuis le 28/11/2026, cette page ne donne plus le Sharpe de chaque stratégie privée, seulement leur
agrégat ; l'effet du filtre sur chacune reste. Le PDF de la partie 2 et le dossier, laissés tels que remis,
les montrent encore : `docs/ERRATA.md`.)*

**Aucune des 27 bascules n'est utile.** Les 8 positives sont sous-puissantes : le
momentum vers les trois jambes, et l'or à la place du rebond obligataire, du momentum
USDJPY, de l'ORB, de la tendance or et de la tendance énergie. Les 19 autres sont pas
utiles. Aucune n'est nuisible au sens strict du critère. *(Corrigé le 23/09 : la première
version disait 12 et 15, une erreur de comptage ; le registre `data/trials.parquet` fait
foi.)*

## Ce qu'on peut dire en présentation

1. **Le meilleur cas du programme : momentum actions + or en stress, 0,47 → 0,77.**
   - Le momentum s'effondre en stress (Sharpe −1,13 dans cet état) et l'or y gagne :
     les deux effets s'additionnent.
   - Le t vaut +2,68, et aucune des 400 rotations du placebo ne fait mieux.
   - La perte maximale passe de −26 % à −21 %, et le rebond de 2009 de −17 % à +18 %.
   - **À dire honnêtement** : l'écart reste sous le seuil de détection (0,62). L'essentiel
     vient de l'arrêt du momentum en stress (0,70 avec des liquidités à la place), et
     une simple règle de volatilité fait autant (0,82).
2. **L'or est la valeur refuge qui détruit le moins.** Il est positif sur 6
   stratégies sur 9, avec des gains minimes (+0,00 à +0,04) hors momentum, et négatif
   sur trois : −0,01, −0,10 (prime overnight) et −0,20 (tendance crypto). *(Corrigé le
   28/11 : la première version disait « ne détruit rien ».)*
3. **Les options détruisent presque partout** (−0,15 à −0,43), avec un profil très
   parlant :
   - pendant la chute de 2008, elles gagnent +29 % à +38 % selon la stratégie remplacée ;
   - pendant les rebonds, où le modèle reste en stress et où la volatilité s'effondre,
     elles perdent −18 % à −23 % en 2009 et −12 % à −20 % en 2020.
4. **Deux stratégies gagnent surtout en stress** : la tendance crypto et la prime
   overnight. Les remplacer par quoi que ce soit leur coûte.
   Le « stress » détecté n'est pas un mauvais moment pour toutes les stratégies.

**Le message d'ensemble reste le même.** Le filtre protège pendant la chute, mais il
reste en mode crise pendant le rebond, et c'est là qu'une couverture perd ce qu'elle a
gagné. **Le seul couple dont l'écart est nettement positif, momentum + or, l'est parce que le
momentum perd précisément dans ces rebonds ; cet écart reste sous le seuil de détection,
et la règle médiane de volatilité en fait autant.**
