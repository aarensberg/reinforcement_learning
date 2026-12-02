# Étape 4 — Découpage en diapositives (une diapositive = une idée forte)

Budget : 10 min maximum → cible 9 min de parole (≈ 1 150-1 250 mots à ~130 mots/min), soit une
marge d'une minute pour les transitions et les imprévus. Répartition visée selon la grille :
implémentation ≈ 1 min 30 (diapositives 2-3), optimisation ≈ 6 min (4-13), sens et méthode ≈ 1 min
(14). L'optimisation porte la moitié de la note : elle occupe les deux tiers du temps, échecs compris.

## Décisions de découpage

| # | Idée forte (titre-assertion) | Idées (01) | Visuel | Animation (justification) | Durée |
|---|---|---|---|---|---|
| 1 | Apprendre le marché, ou apprendre le régime ? | — | aucun | aucune | 10 s |
| 2 | Un an pour apprendre, un mois imposé pour juger | 1, 2, 4, 5 | cours BTC 2025-08 → 2026-09, zones train / validation / test (test masqué) | aucune | 35 s |
| 3 | DQN, codé à la main | 6, 7, 8, 9, 10 | schéma de la boucle DQN | 1 étape : boucle d'action, puis boucle d'apprentissage (replay + cible) → expliquer le mécanisme en deux temps | 50 s |
| 4 | Le signal était noyé dans l'échelle | 14, 15, 18 | Q ≈ 0.1 vs r ≈ ±0.005 ; barres phase 1 | aucune | 45 s |
| 5 | Cinq variantes, aucune ne sort du bruit | 19 | points par seed (phase 2) | aucune | 25 s |
| 6 | L'agent apprend son année par cœur | 20, 22 | ×114 vs marché −44 % ; trois verdicts | 3 étapes : un verdict à la fois, au moment où il est commenté | 50 s |
| 7 | Pénaliser la rotation : effet dose-réponse | 24, 25, 26 | tail et trades selon la pénalité | aucune | 35 s |
| 8 | Test : −9.85 % quand le marché fait +21.12 % | 27, 28, 31 | même graphique que la diapositive 2, test révélé | 1 étape : la période de test apparaît au moment du verdict (rappel de la diapositive 2) | 35 s |
| 9 | La validation récompensait le régime | 29, 33, 34 | nuage validation / test des 105 runs, r = −0.20 | aucune | 40 s |
| 10 | v2 : dix régimes, règles écrites avant | 36, 37, 38, 40, 42 | frise walk-forward 2020-2026 | 2 étapes : folds de sélection → folds vierges → test unique (le protocole se comprend en le construisant) | 50 s |
| 11 | Symétrie : le biais directionnel disparaît | 41, 43, 44, 47, 48 | dépendance au régime (10 folds × 10 seeds) | 1 étape : références d'abord, puis w6 (comparaison au moment où elle est dite) | 45 s |
| 12 | …mais aucune capacité de timing | 46, 49, 50 | test de symétrie (expo. réelle vs miroir) | aucune | 45 s |
| 13 | Sur données vierges : le risque baisse, le rendement non | 52, 53, 55, 56, 57, 58 | tableau ✓/✗ folds secondaires / test | aucune | 45 s |
| 14 | L'expérimentateur est le second agent | 65 | deux boucles imbriquées | 2 étapes : boucle de l'agent, boucle de l'expérimentateur, phrase finale (construction de l'idée) | 40 s |

Total estimé : 550 s ≈ 9 min 10.

## Fusions, coupes et suppressions

- **Fusionnés** : diagnostic de la baseline et phase 1 (4) — le diagnostic n'a de sens qu'avec le
  remède ; diagnostic de mémorisation et phase 3 (6) ; mécanismes symétriques et résultat à
  10 seeds (11) — l'ablation du criblage (miroir seul +0.37, positions seules +0.07, les deux +0.04)
  passe à l'oral ; folds secondaires et test v2 (13) — ils disent la même chose sur deux contrôles.
- **Passés à l'oral seulement** : pièges de gym-trading-env (9) sauf la copie du replay (dans le
  schéma) ; audit de normalisation (11) ; règle de sélection écrite avant la phase 3 (21) ; w7
  placebo (46) ; ensemble et dispersion (51) ; position initiale « collante » (59).
- **Supprimés** (réservés aux questions) : versions épinglées et Python 3.12 (3), erreurs de cache
  et SSL (13), parallélisme (12), relectures indépendantes (45, 61), heures de pannes comblées (39),
  rotation instable en secondaire (54), 670 runs (60), liste détaillée des limites (62), hausse du
  19-21 août (32), ce qui « marchait » sur le test (30).
- **Conclusion** : les conclusions 63 et 64 sont déjà portées par les diapositives 12-13 ; les
  répéter ferait un récapitulatif. La 65 en découle (le −0.20 de la diapositive 9 et les remèdes de
  la 10 sont un surapprentissage et une régularisation au niveau de l'expérimentateur) sans les
  répéter : c'est une idée nouvelle qui donne son sens au projet.

## Code couleur (identique sur toutes les figures)

- gris : baseline (référence, désaccentuée) ;
- orange : finale v1 `p4_turn10` ;
- bleu : finale v2 `w6_expcost` ;
- noir pointillé : marché / buy & hold.
