# Étape 2 — Inventaire des idées à présenter (volontairement trop large)

Chaque idée renvoie à sa source dans le dépôt. Les idées marquées ★ sont celles qui portent
directement un critère de notation (I = implémentation 25 %, O = optimisation 50 %, P = présentation 25 %).

## A. Cadre et consignes

1. Tâche : agent DRL sur Gym Trading Env, BTC/USDT 1 h Binance ; test imposé
   2026-08-17 → 2026-09-17 (exclusif), 744 h (`PROJECT_INSTRUCTIONS.md`, `config.py`).
2. Paramètres imposés : frais 0.01 %, intérêt d'emprunt 0.0003 %/h ; libres : positions et
   récompense d'apprentissage (`config.py`).
3. Le notebook impose Python 3.12 et des versions épinglées (E01-E02).
4. Découpage v1 : train 2025-08-17 → 2026-06-17 (7 296 h), validation 2 mois (1 464 h), test
   744 h ; 9 672 bougies validées (E04).
5. Régime des périodes : train −44 % (−45 % en clôtures), validation −4.3 %, test +21.12 %
   (E11, E15, `results/benchmarks_with_test.csv`).

## B. Algorithme et implémentation (I)

6. ★ Choix de DQN : actions discrètes (indices de positions) → méthode fondée sur la valeur ;
   off-policy + replay = efficacité en données sur un historique unique ; récompense dense (E04).
7. Alternatives écartées : REINFORCE (variance sur 7 300 pas), A2C/PPO (on-policy, moins
   économes), Stable-Baselines3 (rejeté : on implémente soi-même) (E02, E04).
8. ★ DQN du TD3 : MLP 64×64, replay 50k sans remise, réseau cible toutes les 250 mises à jour,
   Adam 1e-4, γ 0.99, ε ×0.85 par épisode (0.99 laisserait 74 % d'exploration après 30
   épisodes) ; option Double DQN (`agent.py`, E04).
9. ★ Pièges de gym-trading-env découverts en lisant sa source : warnings transformés en erreurs,
   `np.random` global pour la position initiale, observation = **vue** réécrite → le replay
   buffer doit copier (E03, test dédié).
10. Reproductibilité bit à bit testée ; 58 tests sur données synthétiques ; `evaluate_agent`
    copie conforme vérifiée par test (E09, E26).
11. Absence de fuite : features causales (≤ 168 h), scaler ajusté sur le train seul ; audits :
    prix du test ×1.5 → scaler inchangé, 744 h recalculées avec le seul passé → écart 0 (E17, E24).
12. Parallélisme : processus `spawn`, 1 thread torch par run, ~70 s/run ; CPU plus rapide que MPS
    pour ce petit MLP (E04).
13. Erreurs rencontrées et corrigées : cache pickle réécrit pendant les lectures (EOFError),
    timeout SSL, `np.int64` non sérialisable (E04, E07, E08).

## C. v1 — baseline et diagnostic (O)

14. ★ Baseline (10 seeds) : validation fin d'entraînement −7.2 % ± 4.0 ; 217 trades (E13).
15. ★ Diagnostic : Q moyen ≈ 0.19 → 0.08 alors que les récompenses sont ±0.005 → l'écart entre
    actions est noyé dans le biais d'initialisation ; entrées mal conditionnées (open/high/low ≈
    1.000 ± 0.003, close ~1e-3, positions −1 à 2) (E05).
16. Politique instable, 300-500 trades / 1 464 h ; meilleurs checkpoints précoces = bruit (E05).
17. Choix de la métrique `val_tail_return` (moyenne des 10 derniers épisodes) contre le biais de
    sélection du meilleur checkpoint (E04, E10).

## D. v1 — optimisation en 5 phases (O)

18. ★ Phase 1 : norm seule −11.8 %, rscale seule −1.2 %, les deux +4.3 % ± 9.9 → interaction (E06).
19. ★ Phase 2 : DDQN, Huber, features étendues, γ 0.9, sans levier : rien au-delà du bruit
    inter-seeds (erreur standard 4-5 points) ; features étendues doublent la variance ; sans levier
    divise le drawdown par ~2 (E07).
20. ★ Diagnostic mémorisation : rendement d'entraînement ×114 (norm_rscale), ×1 425 (extended)
    quand le marché fait −44 % ; ~600 trades ; l'agent aléatoire perd 14 points en frais (E08).
21. Règle de sélection écrite avant la phase 3 (E10).
22. ★ Phase 3 : pénalité de rotation = succès (trades ÷3.5, Sharpe +1.45) ; 3 ans d'historique =
    échec expliqué (biais long appris sur 2 ans haussiers, 45 % du temps à levier 2) ; réseau
    réduit + L2 = demi-succès (mémorisation ×19 au lieu de ×114, validation inchangée) (E11).
23. ★ Constat de biais déjà visible : p3_turnover 80 % du temps à −1 en validation (E11).
24. ★ Phase 4-5 : dose-réponse de la pénalité 0.02 / 0.05 / 0.10 / 0.20 % → tail +0.4 / +4.8 /
    +10.0 / +11.3 % ; trades 322 / 179 / 68 / 22 ; plateau à 0.20 % (E12-E13).
25. Confirmation sur seeds 5-9 : p4_turn10 +13.5 % (vs +10.0 sur 0-4) (E13).
26. ★ Finale v1 = p4_turn10 (+11.7 % ± 4.8 vs baseline −7.2 % ± 4.0) ; départage avec
    p5_turn10_ddqn par la règle (écart < erreur standard) (E13).

## E. v1 — le test et l'autopsie (O)

27. ★ Test v1 : −9.85 % (CSV), marché +21.12 % ; excès −30.97 % (E14).
28. ★ Le test est un retournement haussier (+21 %) après une année à −44 % ; hausse de 64 488 à
    78 338 USDT du 19 au 21 août (E15).
29. ★ Corrélation validation / test sur 105 runs : −0.20 (−0.33 pour le tail) (E15).
30. Ce qui « marchait » sur le test (norm, L2, DDQN) = politiques moins vendeuses (E15).
31. ★ Robustesse E17 : p4_turn10 short 80 % du temps sur le test ; contribution short −15.5 % ;
    rejouée sur son entraînement, la politique fait +1 374 % (marché −44 %) → mémorisation.
32. Hausse 19-21 août : 67 % de la perte totale ; l'agent se retourne trop tard.
33. ★ Finale v1 − baseline sur le test : −4.0 points, IC [−13.5 ; +5.2] → non validée (E17).
34. ★ Leçon : une validation mono-régime de même sens que l'entraînement récompense le biais du
    régime ; elle mesure la cohérence avec l'entraînement, pas la généralisation (E17).
35. Pas de modification de la soumission après lecture du test (E14).

## F. v2 — protocole pré-enregistré (O)

36. ★ Honnêteté : le test a influencé le sujet de la v2 ; influence bornée par mécanismes
    symétriques, règles écrites avant, décision figée, folds secondaires vierges, test unique (E18).
37. ★ Walk-forward : 10 folds de sélection (2023-07 … 2026-07, tous les 4 mois, 12 mois
    d'entraînement), 2 haussiers / 3 baissiers / 5 neutres ; tendances d'entraînement −62 % à +96 %.
38. ★ 4 folds secondaires 2021-03 … 2022-03, strictement antérieurs, jamais utilisés pour décider.
39. Historique étendu : 25 heures de pannes Binance comblées (bougies plates, liste versionnée).
40. ★ Score pré-enregistré S = R̄ − 0.5 σ_folds − 0.25 σ_seeds − 0.5 DD − 0.05 |expo|, ≤ 150
    trades/mois ; e* choisi par le score.
41. ★ Mécanismes symétriques : miroir P0²/P, positions [−1, −0.5, 0, 0.5, 1] (le jeu imposé a 3
    positions longues pour 1 courte), coût d'exposition 0.001 %/h, plancher ε 0.05, DDQN.
42. Agent soumis = ensemble des 10 seeds (moyenne des Q) : plus de sélection de seed/checkpoint.

## G. v2 — résultats (O)

43. ★ Criblage 3 seeds : baseline et p4_turn10 apprennent un biais **long** (+0.79, +0.53) sur des
    folds majoritairement haussiers → le biais suit le régime d'entraînement (pour p4_turn10,
    corr. +0.91 ; nuance : baseline r = 0.27, asymétrie des positions) (E19-E20).
44. ★ Ablation des mécanismes : miroir seul +0.37, positions symétriques seules +0.07, les deux
    +0.04 (exposition nette) (E19).
45. Relecture indépendante n°1 : 2 bloquants, 9 majeurs ; rectifications publiques (E20-E21).
46. ★ w7 vs w4 = placebo (identiques avant l'épisode 20) → mesure le plancher de bruit (E20).
47. ★ Décision figée 10 seeds : w6_expcost, e* = 15 ; P(1er) = 0.66 ; e* non identifiable
    (courbe plate à ±0.02) (E22).
48. ★ Biais réduit : exposition +0.04 vs +0.70 ; pente / marché 0.15 vs 0.71 (baseline) et 1.17
    (p4_turn10) ; corr. expo / tendance d'entraînement 0.14 vs 0.93 ; DD 9.5 % vs 16.7 % (E22).
49. ★ Pas de gain de rendement : R +0.3 %/mois [−1.3 ; +2.1] ; le cash (S = 0) bat toutes les
    configurations (E20, E22).
50. ★ Test de symétrie : rejoué sur le mois miroir, chaque modèle garde son exposition (corr.
    +0.95 au lieu de −1) → biais aléatoires et centrés, aucun timing (E22).
51. Ensemble : dispersion entre folds 4.6 % vs 8.2 % pour un modèle seul (E22, E26).

## H. Validation secondaire et test v2 (O)

52. ★ H1 (biais plus faible) confirmée +0.62 [+0.16 ; +1.03] ; H2-H5 non confirmées (E23).
53. ★ Ensemble soumis sur les folds secondaires : −9.7 %/mois (vs +1.3 % en sélection) (E23, E26).
54. Rotation instable : 144 trades/mois en secondaire contre 78 en sélection (E23).
55. ★ CSV v2 : +1.985 % (−1.90 % à +4.39 % selon la position initiale), marché +21.12 % (E24).
56. ★ Non validé : seeds w6 +6.3 % vs baseline +12.2 % (écart −5.9, IC [−19.8 ; +7.1]) (E24).
57. ★ Gain v1 → v2 sur le test déclaré non probant **avant** l'évaluation (E20, règle 6).
58. ★ Risque : DD ensemble w6 7.5 % vs ensemble baseline 28.1 % (B&H 7.7 %) (E24).
59. Politique « collante » : 6 points d'écart selon la position initiale tirée (E24).
60. 670 runs v2, ~2 h 30 (README).

## I. Méthode, limites, sens (P)

61. Trois relectures indépendantes, corrections tracées (E20, E26, E27).
62. Limites : bruit inter-seeds 7-12 points > écarts entre configurations ; folds qui se
    chevauchent (IC optimistes) ; aucun fold ne reproduit la transition du test ; asymétries
    résiduelles (intérêt d'emprunt côté short) ; exécution sans slippage (README).
63. Conclusion possible n°1 : le seul effet robuste est la réduction du biais et du risque ;
    aucun timing démontré par un DQN sur ces features horaires.
64. Conclusion possible n°2 : la méthode (walk-forward, pré-enregistrement, test unique) compte plus
    que l'algorithme.
65. **Conclusion retenue (idée nouvelle)** : l'agent n'est pas le seul à apprendre. En v1, nos
    choix (18 configurations sur une même fenêtre) ont joué le rôle d'un apprentissage de second
    niveau, et il a surappris exactement comme l'agent (corr. −0.20). Les remèdes de la v2 sont,
    pour l'expérimentateur, l'équivalent de ce que l'on applique au réseau : diversité des données
    (walk-forward), engagement avant les résultats, données jamais vues.
