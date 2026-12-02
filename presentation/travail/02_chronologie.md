# Étape 3 — Idées ordonnées dans l'ordre réel du projet

Ordre reconstitué à partir des dates de `LOG.md` et de l'historique git
(`15ad0af` 29/11 23:53 → `12b5961` 30/11 03:51). Numéros = idées de `01_idees.md`.

| # | Moment (LOG / commit) | Idées | Ce qui se passe |
|---|---|---|---|
| 1 | E01-E02 | 1, 2, 3, 7 | Lecture des consignes, environnement uv, Python 3.12 imposé, choix de ne pas utiliser SB3 |
| 2 | E03 | 9 | Lecture du code de gym-trading-env : trois pièges (warnings, `np.random` global, vue) |
| 3 | E04 | 4, 6, 8, 12, 17 | Choix de DQN, découpage train/val/test, protocole 5 seeds, métrique `val_tail_return` |
| 4 | E05 | 14, 15, 16 | Baseline : Q noyées dans le biais d'initialisation, entrées mal conditionnées, rotation |
| 5 | E06 | 18 | Phase 1 : normalisation × échelle de récompense → interaction positive |
| 6 | E07 | 19, 13 | Phase 2 : 5 variantes, aucune au-delà du bruit (cache corrigé) |
| 7 | E08 | 20 | Diagnostic : mémorisation (×114, ×1 425) et sur-rotation |
| 8 | E09-E10 | 10, 21 | Tests, lint ; règle de sélection écrite avant la phase 3 |
| 9 | E11 | 22, 23, 5 | Phase 3 : rotation ✓, 3 ans ✗ (biais long), L2 ~ ; premier signal de biais short |
| 10 | E12-E13 | 24, 25, 26 | Phases 4-5 : dose-réponse, plateau, confirmation sur 5 seeds de plus, finale p4_turn10 |
| 11 | E14 (commit 15ad0af) | 27, 35 | Test v1 évalué une fois : −9.85 %, marché +21.12 % ; soumission non modifiée |
| 12 | E15 | 28, 29, 30 | Autopsie : retournement haussier, corrélation validation/test −0.20 |
| 13 | E17 (53ca467) | 31, 32, 33, 34, 11 | Robustesse : short 80 %, +1 374 % sur l'entraînement, non validé ; audit de normalisation |
| 14 | E18 (82677b6) | 36-42, 39 | Pré-enregistrement du walk-forward, score, mécanismes symétriques, ensemble |
| 15 | E19 (278092c) | 43, 44 | Criblage 3 seeds : biais long sur folds haussiers ; ablation miroir / positions |
| 16 | E20-E21 (adf9495, 8c78556) | 45, 46 | Relecture n°1 : placebo w7, cash > tout, règles complémentaires figées |
| 17 | E22 (05620c1) | 47-51 | 10 seeds, décision figée : w6, e* = 15 ; biais réduit, pas de rendement, symétrie +0.95 |
| 18 | E23 (18125a6) | 52, 53, 54 | Folds secondaires : H1 ✓, H2-H5 ✗ ; ensemble −9.7 %/mois |
| 19 | E24 (9123043) | 55-59 | Test v2 unique : +1.985 % ; non validé vs baseline ; DD 7.5 % vs 28.1 % |
| 20 | E25-E27 | 60, 61, 62 | Documentation, relectures n°2 et n°3, limites |
| 21 | — (synthèse) | 63, 64, 65 | Ce que le projet enseigne |

Remarque : l'ordre chronologique coïncide avec l'ordre logique du récit (hypothèse → expérience →
résultat → nouvelle hypothèse), ce qui permet de garder la chronologie réelle pour le deck sans
retour en arrière : le basculement v1 → v2 est précisément le moment où le test v1 change la question.
