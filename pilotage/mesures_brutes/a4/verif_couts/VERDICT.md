# Réfutation — angle coûts et excess

Contrôles : `check_costs.py`, `check_costs2.py`, `check_costs3.py` (+ sorties `.txt`),
et une ré-exécution isolée de `run_m3_evaluation.py` dans `rerun/`.
Rien n'est écrit dans le dépôt.

---

## 0. Ce qui se reproduit exactement

`rerun/evaluation.json` est **identique** à `evaluation.json` (diff sur JSON trié :
aucune ligne). Et par un chemin de code indépendant du sien, je retrouve au chiffre près :

| grandeur | rapport | ma mesure |
|---|---|---|
| brut annuel M3 | 6,67 % | 6,672 % |
| coût annuel M3 | 1,57 % | 1,569 % |
| part du brut prise par le coût | 23,5 % | 23,54 % |
| financement annuel M3 | 0,71 % | 0,710 % |
| net en excess annuel M3 | 4,39 % | 4,392 % |
| Sharpe net excess M3 | +0,403 | +0,40291 |
| Sharpe net excess épinglée | +0,272 | +0,27187 |
| écart K3 | +0,131 | +0,13105 |
| rotation M3 / épinglée | 58,92 / 15,36 | 58,921 / 15,358 |

Écart maximal entre ma recomposition et `charge_by_instrument` + `funding_charge` :
**0,000e+00**. Le coût est bien imputé **par instrument** sur `|Δw_i|` au tarif de
classe, et le différentiel M3/épinglée est correct : M3 paie 0,490 % par unité de brut
moyen contre 0,413 % pour l'épinglée, soit **+18,6 %** de coût par unité d'exposition —
le chemin de levier qui trade pour son propre compte. Rien à redire sur la mécanique.

`available_at` est bien utilisé. Les deux colonnes diffèrent réellement : sur les
9 177 lignes de `rate_cash_3m.parquet`, `available_at − period` vaut **+1 jour partout,
0 ligne identique**. Prendre `period` déplacerait le Sharpe de **−0,00005**. La règle
est respectée, et elle est sans conséquence ici.

Les trois colonnes et `ALL_CASH` sont reportées pour les **huit** bras. Le signe ne
bouge jamais entre headline et conservative (M3 +0,403 → +0,259 ; épinglée +0,272 →
+0,172). Les paires comparées sont sur le même échantillon : K3 5 785/5 785, K4
5 535/5 535 avec M3 remesurée à ces dates à +0,4042, ce que je retrouve.

Enfin, un point **en faveur** de l'étude, mesuré : la convention `|Δw| × bps` avec des
bps déclarés round-trip fait payer deux fois un aller-retour réel — `strategies/costs.py`,
la source que §5 nomme, l'écrit noir sur blanc (« a book gated from one to zero and
back pays two crossings »). Lire §6 en round-trip strict divise le coût par deux et
porte M3 à **+0,4751** : toujours un KILL sur K1. La mort sur K1 n'est pas un artefact
de sur-facturation.

---

## 1. Réfutation principale — TLT, IEF et SHY encaissent le taux cash comme du rendement

`scripts/fetch_trend_universe.py` télécharge avec **`auto_adjust=True`**. Les neuf
colonnes ETF du panneau sont donc des séries de **rendement total**, coupons réinvestis.
Dérives annualisées mesurées sur l'échantillon, contre un taux cash moyen de 1,77 %/an :

```
TLT 4,06%  IEF 3,26%  SHY 1,87%   <- financés : NON,  classe de coût fixed_income, 1,0 bp
AGG 3,04%  TIP 3,41%  LQD 4,13%   <- financés : OUI,  cash_vehicle, 7,5 bp
HYG 5,18%  EMB 4,88%  BWX 0,92%
```

SHY est un ETF Treasury 1-3 ans : une série prix-seul dériverait autour de 0 %/an.
Elle dérive à 1,87 %, c'est-à-dire le taux cash.

`NO_FUTURES_VEHICLE` retient huit noms, et `cost_class` renvoie TLT, IEF et SHY sur
`fixed_income` par la branche par défaut. Conséquence : **ces trois-là ne paient jamais
le taux 3 mois de §7**, et leur rendement total est comptabilisé comme s'il était un
rendement en excess.

L'amendement « cost class read » du 2026-09-21 justifie la liste des huit par une
propriété **du marché** : une exposition IEF se traite en ZN, donc au tarif future.
C'est défendable pour §6. Mais il applique ensuite la même liste à §7, et là le
raisonnement se retourne contre lui : l'excess return d'un ZN **est** le rendement
total d'IEF **moins le cash**. C'est exactement l'algèbre que §7 applique aux six
autres ETF obligataires. La liste des huit confond la classe de coût (ce qu'on paie
pour trader) et la convention de rendement (ce que la série contient déjà). Elle prix
ces trois-là en future et lit leur rendement en ETF.

Mesuré :

```
M3      exposition signée moyenne TLT+IEF+SHY   +0,2560   (13,4 % du brut du livre)
        longue nette sur                         82,4 % des séances
        charge de financement omise              +0,453 %/an
          SHY +0,319   IEF +0,103   TLT +0,031
```

Effet sur les chiffres publiés :

| | publié | les trois financés |
|---|---|---|
| **M3, construction commitée** | **+0,4029** | **+0,3614**  (−0,0415) |
| net annuel | 4,392 % | 3,940 % |
| t HAC(6) | +1,725 | +1,548 |
| épinglée | +0,2719 | +0,2411 |
| écart K3 | +0,1310 | +0,1204 |
| écart K4 (5 535 séances) | +0,0138 | +0,0143 |

### Et cela ferme la réserve que l'étude laisse ouverte

Le rapport ouvre sa liste NON ETABLI par : « Que le livre soit AU-DESSOUS de 0,50 »,
parce que la construction fidèle au §3 lit **+0,5048** et rate le seuil de 0,0048.
Cette réserve fait 0,0048 de large. L'omission de financement en fait **0,0414**,
huit fois plus, et dans l'autre sens :

```
§3-fidèle, 6 039 séances, 2003-07-17
  publiée (8 financés)          +0,5048   -> rate 0,50 de +0,0048
  avec TLT/IEF/SHY financés     +0,4634   -> rate 0,50 de -0,0366
```

L'étude s'interdit, à juste titre, de déplacer son titre vers le chiffre plus favorable
après l'avoir vu. Mais la réserve qu'elle maintient là-dessus ne tient pas : corrigée
du financement, la construction fidèle au §3 passe elle aussi sous 0,50. Le point est
à retirer de NON ETABLI.

Le rapport, la sortie `evaluation.txt` et le script ne mentionnent **nulle part**
`auto_adjust`, « total return », dividende, coupon, ni TLT/IEF/SHY. La question n'est
pas tranchée à mon désavantage, elle n'est pas posée.

---

## 2. `funding=gross` ne fait pas ce que DECLARED dit qu'il fait

DECLARED, lignes 68-71 : « The literal alternative — every unit of gross must be
financed, D1's 0.145 — is reported alongside as `funding=gross`, never instead. »

`vehicle.funding_charge(mode="gross")` calcule `weights[cash].abs().sum(axis=1)` où
`cash` est la liste des **huit**. C'est le brut de huit instruments, jamais le brut du
livre :

```
M3       |exposition| des 8   0,898     |exposition| du livre   3,202
         funding=gross publié        +0,3288
         brut du livre réellement financé  -0,0690
épinglée funding=gross publié        +0,2071
         brut du livre réellement financé  -0,1111
```

La colonne présentée comme la borne conservatrice de D1 en est à 0,40 de Sharpe. La
vraie borne est **négative**, et le 0,145 de D1 n'est reproduit par aucune colonne.

---

## 3. `ALL_CASH` n'est littéral qu'à moitié

`ALL_CASH` applique la lecture littérale de §6 — les 46 à 7,5 bp — mais laisse §7
inchangé : 38 instruments restent « excess par construction », donc futures. Une
lecture littérale cohérente des deux paragraphes finance les 46 :

```
                  ALL_CASH publié   ALL_CASH avec les 46 financés
M3                    +0,1412              +0,0075
épinglée              +0,0932              -0,0021
headline avec les 46 financés : M3 +0,2689, épinglée +0,1766
```

Le rapport appelle `ALL_CASH` « le barème le plus conservateur disponible ». Il ne
l'est pas : le barème le plus conservateur met M3 à zéro et l'épinglée en négatif.

---

## 4. Le compartiment change ne porte aucun différentiel de taux

Dix séries `=X`, **25,9 % du brut de M3 et 32,9 % de sa rotation**. L'excess return
d'un future de change est la variation spot **plus les points de terme**, c'est-à-dire
le différentiel de taux entre les deux devises. Le panneau ne contient que du spot :
ce terme est absent pour les dix. Ce n'est pas un bruit centré — le signal de tendance
est corrélé au carry, les carry trades tendancent.

Symétriquement, NOK=X et SEK=X sont dans la liste des huit et se voient facturer le
taux **USD** 3 mois sur une série spot qui ne l'a jamais encaissé (exposition signée
moyenne +0,0019, soit −0,028 %/an : petit, mais faux de nature).

Non quantifiable dans ce dépôt : il n'y a pas de taux courts étrangers dans
`data/raw/macro/`, et §14 interdit de re-télécharger. C'est la plus grosse zone de
convention non modélisée du livre, et elle est laissée sans mention.

---

## 5. Les indices actions sont des indices de prix

Treize séries `^`, 21,1 % du brut de M3, exposition signée moyenne +0,4118. L'excess
return d'un future indiciel ajoute (q − r). Mesuré sur le cache du dépôt lui-même
(`shu_sp500_tr.parquet` contre `shu_sp500.parquet`, 5 580 séances) : rendement du
dividende **+1,89 %/an** contre 1,77 %/an de cash.

Ce n'est pas une compensation. Pondéré par l'exposition du livre et par le chemin des
taux, appliquer ce rendement au compartiment actions donne **−0,169 %/an** pour M3 —
le même sens que §1, pas le sens inverse. Les rendements par indice ne sont pas dans
le dépôt ; le chiffre exact reste non vérifié.

---

## 6. La première séance de chaque bras monte sa position gratuitement

`charge_by_instrument` fait `weights.diff().abs().fillna(0.0)` : la première ligne est
mise à zéro. Sur M3 cela tombe sur **2004-07-07**, la séance dont le brut vaut 43,77 —
0,6697 % de coût d'entrée non facturé, soit +0,029 %/an sur l'échantillon. Cosmétique
en niveau, mais cela redouble l'artefact que l'étude signale déjà : cette séance n'est
pas seulement anormalement levée, elle est aussi gratuite.

---

## 7. Où tombe réellement le coût

```
M3, 58,92 de rotation, 1,569 %/an, tarif moyen implicite 2,66 bp
                 rotation   coût %/an   part du coût   part de la rotation
cash_vehicle      14,399      1,0799        68,8 %            24,4 %
currency          18,537      0,1854        11,8 %            31,5 %
commodity          8,847      0,1327         8,5 %            15,0 %
equity_index      11,299      0,1130         7,2 %            19,2 %
fixed_income       5,839      0,0584         3,7 %             9,9 %
```

Huit instruments sur 46 portent **69 % du coût**. Les six premiers postes sont TIP,
AGG, LQD, BWX, NOK=X, SEK=X — tous à 7,5 bp. Le verdict de coût de cette étude est
donc décidé par la liste des huit, la même liste dont §1 montre qu'elle est
mal construite côté §7.

---

## Verdict

La mécanique de coût est juste et se reproduit au chiffre près, `available_at` est
respecté, les trois colonnes et `ALL_CASH` sont là, les échantillons appariés sont
appariés, et la convention de coût est si elle penche trop sévère. Mais le rendement
de décision n'est **pas** en excess pour trois instruments sur 46 : le titre +0,403
contient 0,453 %/an de taux cash encaissé comme du rendement, et vaut **+0,361** une
fois corrigé. La réserve que l'étude porte en tête de ses NON ETABLI tombe avec la
même correction. Deux colonnes présentées comme conservatrices (`funding=gross`,
`ALL_CASH`) ne le sont pas, et l'une contredit explicitement ce que DECLARED écrit
d'elle. Le compartiment change, un quart du livre, ne porte aucun différentiel de taux.

La conclusion de l'étude — mort sur K1, porte RESEARCH_PASS manquée deux fois, K3 et
K4 sous le MDE — survit à chacune de ces corrections et en sort plus ferme. Ce qui ne
survit pas, c'est le chiffre du titre et la liste des réserves.
