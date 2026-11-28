# Contre-expertise — angle FUITE

Verdict sur l'angle qui m'a ete confie : **aucune fuite trouvee**. La causalite de la
construction M3 et du bras regime est etablie au bit, pas par lecture. Trois defauts
reels subsistent ; un seul deplace un chiffre publie, et dans le sens qui durcit la
refutation.

Tout ce qui suit sort d'une commande executee. Scripts :
`leak_controls.py`, `placebo_form.py`, `residual_checks.py` (sorties `.txt` / `.json`
a cote). Le depot n'a rien recu : `git status --porcelain` vide, `data/trials.parquet`
toujours date du 10 septembre.

## 0. Reproduction

`run_m3_evaluation.py` reexecute sur le venv du depot : sortie **identique octet pour
octet** a `evaluation.txt`. Sharpe titre +0,403, IC95 [-0,015 ; +0,779], K1 KILL,
K3/K4 UNDERPOWERED, K5/K6 PASS, RESEARCH_PASS False. 33 s.

---

## 1. Les controles de fuite — ce qui passe

**F1. Perturbation a partir de T.** Panneau de prix multiplie par `1 + N(0, 0,08)`
a partir de T, livre reconstruit, comparaison stricte avant T. Sur T = 2009-01-05 /
2015-06-15 / 2021-03-01 / 2026-06-01, et sur les deux bras :

| grandeur | ecart max avant T |
|---|---|
| poids bruts | 0,000e+00 |
| multiplicateur M3 | 0,000e+00 |
| rendement net M3 | 0,000e+00 |
| multiplicateur regime | 0,000e+00 |
| rendement net regime | 0,000e+00 |

Controle de sensibilite du test lui-meme : le choc deplace bien le rendement **en T**
de 1,3e-02 a 4,6e-02 selon la date. Le test mord.

**F1b.** Choc sur **une seule** seance (2026-09-09, prix x1,5). Les 5 783 seances
anterieures : 0,000e+00 sur M3, sur le livre epingle et sur le multiplicateur de
regime. Aucune statistique plein-echantillon ne se cache dans la chaine.

**F2. Le multiplicateur est-il decale d'une seance derriere son estimateur ?** Oui,
exactement.

- contre une reconstruction a la main **sans** decalage : max|ecart| 7,450e-01
- contre la meme **decalee d'une seance** : **0,000e+00**
- corr(mult_t, |r_t|) −0,0850 ; corr(mult_t, |r_{t-1}|) −0,1224 ;
  corr(mult_{t+1}, |r_t|) −0,1224

Le multiplicateur qui a vu r_t (celui de t+1) colle a |r_t| a −0,1224 ; celui applique
en t n'y colle qu'a −0,0850. L'ordre est celui d'une chaine causale.

**F3. Signal en T-1, trade en T, une fois et pas deux.** Poids bruts contre
`sign(P[t-21]/P[t-252]) x clip(0,10/sigma_63)` : ecart 6,0 sans decalage,
**0,000e+00 a un decalage**, 6,0 a deux. Echelle de decalage du chemin d'exposition :

| chemin | Sharpe net en excess |
|---|---|
| deux seances d'avance (INTERDIT) | +0,630 |
| une seance d'avance (INTERDIT) | +0,574 |
| tel que construit, decale de 1 | **+0,403** |
| une seance de retard | +0,345 |
| deux seances de retard | +0,311 |

Monotone. **Une seance de look-ahead vaudrait +0,171 de Sharpe** : c'est l'etalon
contre lequel tout le reste se mesure.

**F5. Le sigma conditionnel a l'etat est-il estime sur le passe seul ?** Le ratio du
bras K4 reconstruit par une boucle explicite strictement arriere (a t, u[0..t] et
s[0..t], puis un decalage) : max|ecart| **3,3e-15**, bruit machine sur des sigmas
d'ordre 1,5. L'`expanding()` de pandas ne regarde pas devant.

**F10. Le temoin de K3 est-il le livre publie ?** `extensions.trend.book` contre
`pinned_weights` : 8,3e-17 sur les poids, 6,9e-18 sur les rendements, +0,2719 contre
+0,2719 en net excess. K3 compare bien M3 au livre publie et non a une variante.

**F11. Le taux de financement.** `available_at − period` vaut **+1 jour sur les
9 177 lignes**, jamais 0, jamais negatif. Retarder le taux d'une ou cinq seances de
plus : +0,40287 et +0,40272 contre +0,40291. Aucun canal.

**F13.** Arithmetique des charges reproduite : brut 6,667 %/an, cout 1,569 %/an
(23,54 % du brut), financement 0,705 %/an, net en excess 4,392 %/an, volatilite
realisee 10,901 %, maxDD −29,52 %.

---

## 2. Ce qui casse

### R1 — Le placebo du regime ne fait pas tourner le multiplicateur du bras. Le ratio y est a l'envers.

Le multiplicateur du bras K4 est `clip(V / (sigma_63 x rho), 3)`. Mesure : il est
**exactement** egal a `clip(V/sigma_63, 3) / rho` — max|ecart| **0,0000** — parce que
le plafond ne mord sur **0,00 %** des seances du bras regime (verifie, K6 n'avait ete
mesure que sur le multiplicateur de M3).

`rotation_placebo` construit, lui, `roll(rho) x clip(V/sigma_63, 3)`. Le ratio y
**multiplie** le levier la ou le bras le **divise**. Sur les **11,9 %** de seances ou
rho > 1 (seau turbulent plus volatil que le seau poole), le bras reel coupe le levier
et chaque tirage du placebo l'augmente.

Consequence mesuree : le meme bras passe dans le pipeline du placebo a rotation nulle
donne **+0,38081** contre **+0,41803** a l'evaluation, soit un decalage de **−0,037**,
environ **2,7 fois l'effet teste** (+0,014). Le pipeline de M3, lui, est propre :
decalage −0,002.

Placebo reconstruit dans la forme fonctionnelle du bras (rotation de rho *a
l'interieur* de `V/(sigma x rho)`) :

| | moyenne | ecart-type | p95 | reel | percentile |
|---|---|---|---|---|---|
| rapporte (`rho x clip(V/sigma)`) | +0,399 | 0,020 | +0,430 | +0,418 | **81,8 %** |
| corrige (forme du bras) | +0,403 | 0,017 | +0,432 | +0,418 | **80,2 %** |

Le controle de non-biaisitude du §11 se lit d'ailleurs mieux corrige : la moyenne
corrigee +0,403 atterrit sur M3 aux memes dates (+0,404, ecart −0,001), contre −0,005
pour la version rapportee.

**Gravite : le chiffre 81,8 % est faux, il vaut 80,2 %.** Aucun des deux n'atteint le
95e percentile, K4 reste une refutation. Le placebo de M3 est intact : reconstruit
via le `net_excess` de l'evaluation il donne moyenne +0,265, ecart-type 0,122,
88,5e percentile — identique au rapport.

**Erreur que j'ai commise et que je retracte.** Ma premiere correction (F7) comparait
la valeur a rotation nulle *du mauvais pipeline* aux tirages de ce meme mauvais
pipeline et sortait « 19,8e percentile ». C'est la comparaison d'un dispositif inverse
avec lui-meme, pas du bras sous test. Elle est retiree. Le bon chiffre est 80,2 %.

### R2 — Le bras K4 tourne sur la serie d'etats qui fuit. C'est declare, et l'enonce de ma mission avait le sens inverse.

`regime_lab/models/base.py` ecrit `offline = model.predict_offline(context)` sous le
commentaire « The same block assigned with hindsight, used only to price latency ».
**`states_offline` est la version AVEC RECUL ; `states` est le filtre en ligne.** La
consigne qui m'a ete donnee (« states_offline (avec latence) ... utiliser la version
sans latence serait une fuite ») inverse les deux. L'evaluation, elle, l'ecrit
correctement dans `DECLARED` et argumente a fortiori.

Mesure du recul :

- les deux series different sur **37 seances sur 6 377 (0,58 %)**, 10 plages,
  mediane 4 seances, la plus longue 6
- le recul vaut **+0,0061 de Sharpe** : +0,4180 avec recul contre +0,4120 en ligne
- l'ecart sur M3 aux memes dates tombe de +0,0138 a +0,0078

L'argument a fortiori tient : la fuite **aide** H-b et H-b echoue quand meme, a 0,18x
puis 0,3x la resolution propre de la paire. Le commentaire du script annonce en
revanche un horizon de recul « jusqu'au prochain reajustement » (jusqu'a ~126
seances) ; **mesure, il ne depasse pas 6 seances**. Je m'attendais a la longueur du
bloc et j'avais tort ; c'est la mesure qui corrige.

### R3 — M1 n'achete pas de Sharpe, et les cinq series inferees en coutent.

Panneau titre contre `realign_fx(stored, "all")` : **0,000e+00**. Les 38 colonnes non
visees contre le panneau stocke : **0,000e+00**. Huit colonnes deplacees, les huit
attendues. Rien en aval ne relit les prix non repares.

Echelle de fraicheur sur ces huit colonnes, a echantillon constant (5 785 seances) :

| decalage des 8 colonnes FX | Sharpe net en excess |
|---|---|
| stocke, non repare (0) | +0,4114 |
| M1 tel que commite (−1) | **+0,4029** |
| M1 plus une seance (−2) | +0,4481 |
| M1 plus deux (−3) | +0,4064 |

Non monotone, amplitude 0,045 — contre **+0,171** pour une vraie avance d'une seance
du chemin d'exposition (F3). Si la direction de M1 etait fausse, une seance de plus
continuerait d'acheter du Sharpe ; elle en rend au coup suivant. Et le panneau de
sensibilite, ou seules les trois colonnes verifiees contre un future CME sont
deplacees, lit **+0,431** — au-dessus du titre : **les cinq inferees (CHF, JPY, NOK,
NZD, SEK) coutent 0,028 de Sharpe au lieu d'en acheter**. Le canal que M1 ouvre est
etroit et court contre le titre.

Effet de bord mesure : `shift(-1)` laisse un NaN en queue sur chacune des huit
colonnes. La derniere seance de l'echantillon porte 46 instruments mais **38**
contribuent un rendement. Une seance sur 5 785, dans le sens qui retire de
l'exposition.

---

## 3. Observations secondaires — aucune ne deplace un verdict

- **K5.** N = 87 mais V[SR] est estimee sur 61 Sharpe : **26 des 83 configurations
  stockees n'ont pas de `m_sharpe`** et entrent dans le compte sans entrer dans la
  variance. Les 57 qui en ont sont tres resserrees (ecart-type 0,046, etendue
  [0,281 ; 0,566]) — plutot des variantes d'un meme dispositif qu'un eventail
  d'essais independants, ce qui sous-estime V[SR] donc SR0. Sensibilite mesuree :
  l'exces deflate reste positif a V[SR] x3 (+0,199, p 0,828) ; K5 ne bascule que vers
  x4. Non porteur, K1 tue deja H.
- **L'audit (h)** annonce « volatilite du livre 163,9 % en etat turbulent contre
  151,6 % ». C'est la volatilite du livre **NON MIS A L'ECHELLE** (brut ~3,2, avant
  multiplicateur), pas celle du livre traite qui tourne a 10,90 %. Le ratio 1,081 est
  la bonne grandeur et il est juste ; l'etiquette induit en erreur.
- **P3** est, comme l'evaluation l'ecrit elle-meme, arithmetiquement l'ecart de K3.
  L'invariance d'echelle mesuree (1,11e-16) rend le controle a exposition appariee
  vide d'information propre. C'est exact, et cela veut dire que le §11 fournit un
  placebo et demi, pas deux.
- **F8, controle destructif rate — a mon debit.** J'ai construit un multiplicateur
  sur la volatilite des **63 seances suivantes** pour calibrer ce qu'une fuite de
  cette forme vaut. Resultat : **+0,377 contre +0,403**, la fuite *coute* du Sharpe.
  Le controle ne calibre donc rien et je le retire comme etalon. L'etalon utilisable
  est celui de F3 : +0,171 pour une seance d'avance sur le chemin d'exposition.

---

## 4. Conclusion

Sur l'angle qui m'a ete confie, le travail **tient**. La cible de volatilite lit bien
la volatilite du livre en t-1 et jamais en t, sur les deux bras, verifie au bit sur
cinq perturbations independantes. M1 est une correction de calendrier dont le canal
est mesure a moins d'un quart de ce qu'un vrai look-ahead d'une seance rapporterait,
et qui court dans le mauvais sens pour le titre.

Le seul chiffre publie a corriger est le **percentile du placebo de regime : 80,2 %
et non 81,8 %**, parce que le placebo applique le ratio de regime en multiplicateur la
ou le bras l'applique en diviseur. Correction qui ne deplace aucun verdict, et qui va
dans le sens de la refutation.

La conclusion de l'etude — K1 KILL a +0,403, RESEARCH_PASS manquee deux fois (niveau
0,403 contre 0,70 **et** perte maximale −29,5 % contre −25 %), H-a non etablie, H-b
refutee pour la sixieme fois — n'est pas entamee par ce que j'ai trouve.
