# Script oral — DQN sur BTC/USDT horaire

Durée cible : 9 min 05 s (limite 10 min). Chaque diapositive : l'idée principale, puis les points à
mentionner absolument, dans l'ordre. « → » = appuyer sur la flèche droite (animation). Les sources
entre crochets servent aux questions et ne se disent pas. Les diapositives sont en anglais ; le script reste
en français.

Deux orateurs, un seul relais, entre les slides 7 et 8 :

- **Orateur A, slides 1 à 7 (4 min 05 s)** : le cadre, l'agent et l'optimisation v1, jusqu'au choix figé.
- **Orateur B, slides 8 à 14 (5 min 00 s)** : le verdict du test, son diagnostic, la v2, le bilan et la conclusion.

Remplacer A et B par vos prénoms.

## 1 · Apprendre le marché, ou apprendre le régime ? — 15 s

**Orateur A**

**Idée principale :** la question qui structure tout le projet.

1. Se présenter, présenter B. Nous avons entraîné un agent DQN à trader le bitcoin heure par heure.
2. La vraie question s'est révélée être : apprend-il le marché, ou seulement le régime dans lequel on l'a entraîné ?

## 2 · Un an pour apprendre, un mois imposé pour juger — 35 s

**Orateur A**

**Idée principale :** le cadre imposé, et une année d'entraînement baissière.

1. Gym Trading Env, BTC/USDT horaire ; frais 0.01 % et intérêts imposés. [config.py]
2. Libres : les positions, de −1 à 2, donc vente à découvert et levier, et la récompense d'apprentissage.
3. Test imposé : du 17 août au 17 septembre 2026, évalué une seule fois, à la fin.
4. Avant : 10 mois d'entraînement, 2 mois de validation.
5. Retenez une chose : sur l'année d'entraînement, le marché perd 44 %. [−43.99 %, results/summary.csv : train_market_return]

## 3 · DQN, codé à la main — 45 s

**Orateur A**

**Idée principale :** DQN est adapté au problème, et nous l'avons implémenté nous-mêmes, sans bibliothèque de RL.

1. Pourquoi DQN : cinq positions, donc des actions discrètes ; off-policy avec replay, donc économe sur un historique unique ; une récompense à chaque heure.
2. REINFORCE serait trop variant ; A2C et PPO, on-policy, réutilisent moins les données.
3. Boucle d'action : l'état, 5 features et la position ; un MLP 64×64, une valeur Q par position ; ε-greedy. [config.py, features.py]
4. → Boucle d'apprentissage : replay buffer de 50 000 transitions, réseau cible synchronisé toutes les 250 mises à jour ; option Double DQN.
5. 58 tests, reproductibilité bit à bit, fonction d'évaluation du sujet recopiée à l'identique. [tests/]

## 4 · Le signal était noyé dans l'échelle — 40 s

**Orateur A**

**Idée principale :** premier diagnostic, premier succès : mettre à l'échelle entrées et cibles.

1. Baseline, 10 seeds : −7.2 % en validation, moyenne des 10 derniers épisodes, plus honnête que le meilleur checkpoint. [results/runs.csv : val_tail_return]
2. Diagnostic : Q vaut environ 0.1, les récompenses varient de 0.005 ; l'écart entre actions, seul utile, est noyé ; et les entrées sont mal conditionnées. [LOG E05]
3. Chaque correctif seul ne suffit pas : z-score −11.8 %, récompense ×100 −1.2 %.
4. Les deux ensemble : +4.3 %, la nouvelle référence, mais un grand écart-type.

## 5 · Cinq variantes, aucune ne sort du bruit — 25 s

**Orateur A**

**Idée principale :** échec instructif : à 5 seeds, le bruit domine les écarts entre configurations.

1. Double DQN, perte de Huber, 17 features, γ = 0.9, sans levier : un changement à la fois. [LOG E07]
2. Regardez les points : la dispersion entre seeds dépasse les écarts entre configurations.
3. Aucune n'est retenue.

## 6 · L'agent apprend son année par cœur — 50 s

**Orateur A**

**Idée principale :** le vrai problème est la mémorisation ; trois remèdes, trois verdicts.

1. En fin d'entraînement, sur sa propre année, l'agent fait plus de 11 000 %, très dispersé selon les seeds ; le marché perd 44 %. Trente passages sur les mêmes 7 296 heures : il mémorise. [results/summary.csv, norm_rscale, épisode 30 ; seeds de +1 952 % à +22 221 %]
2. Et il trade 636 fois en deux mois de validation.
3. → Pénalité de rotation, sur la récompense d'apprentissage seulement : trades divisés par 3.5. Succès.
4. → Trois ans d'historique : échec. Deux de ces années sont haussières ; l'agent apprend à acheter à levier. [p3_hist3y]
5. → Réseau réduit et L2 : la mémorisation chute, la validation ne bouge pas. Le signal horaire est faible. [p3_small_l2]

## 7 · Pénaliser la rotation : moins de trades, pic à 0.10 % — 35 s

**Orateur A**

**Idée principale :** la pénalité réduit les trades à chaque palier, et définit la finale v1.

1. On fait varier l'intensité, par unité de position échangée.
2. Les trades fondent : de 636 à 22. La validation reste dans le bruit à 0.02 %, monte jusqu'à 0.10 % ; à 0.20 %, l'agent devient inerte. [results/summary.csv]
3. Retenue : 0.10 %, confirmée sur 10 seeds ; +11.7 % en validation, contre −7.2 % pour la baseline.
4. La règle de choix était écrite avant ces résultats. [LOG E10, E13]
5. Relais : « Il ne restait plus qu'à passer le test. » B prend la parole.

## 8 · Le verdict du test — 35 s

**Orateur B** (relais)

**Idée principale :** sur le test, l'amélioration s'effondre.

1. Le choix est figé ; on évalue une seule fois, avec la fonction du sujet.
2. → Le mois de test est un retournement : +21.12 %, après une année à −44 %.
3. Notre agent : −9.85 %. Il est à découvert 83 % du temps. [eval/v1/evaluation_results.csv ; eval/v1/robustness_analysis.md]
4. Il a appris la tendance de son année, pas le marché. La soumission v1 n'a pas été modifiée après coup.

## 9 · La validation récompensait le régime — 40 s

**Orateur B**

**Idée principale :** la validation unique mesurait la cohérence avec le régime d'entraînement, pas la généralisation.

1. Chaque point est un run : 105 au total, 18 configurations, au checkpoint retenu. [results/runs_with_test.csv]
2. La validation ne prédisait pas le test : corrélation −0.20, et −0.33 avec la moyenne des 10 derniers épisodes.
3. Pourquoi : la validation, à −4.3 %, baissait comme l'entraînement ; elle récompensait le biais vendeur.
4. Sur 10 seeds, la finale v1 fait même moins bien que la baseline sur le test. [−10.7 % contre −6.8 %]

## 10 · v2 : juger sur dix régimes, avec des règles écrites avant — 45 s

**Orateur B**

**Idée principale :** changer de protocole plutôt que de configuration.

1. Honnêteté : c'est le test v1 qui a révélé le problème ; il a donc influencé la v2.
2. Dix folds de sélection, de 2023 à 2026 : 12 mois d'entraînement, un mois de validation, des marchés haussiers, baissiers et neutres.
3. → Quatre folds de 2021-2022, jamais utilisés pour décider : un contrôle vierge.
4. → Le test, toujours évalué une seule fois, par un ensemble des 10 seeds.
5. Le score, écrit avant tout résultat, pénalise l'instabilité, le drawdown et le biais. Décision figée dans un fichier versionné. [S = R̄ − 0.5 σ_folds − 0.25 σ_seeds − 0.5 DD − 0.05 |expo| ; results/walkforward/final_decision.json]

## 11 · Symétriser : le biais systématique disparaît — 45 s

**Orateur B**

**Idée principale :** des mécanismes symétriques suppriment le biais directionnel systématique ; c'est le succès de la v2.

1. Constat du criblage : l'exposition de la finale v1 suit la tendance de son entraînement, corrélation 0.93. La baseline, elle, est longue presque partout : ses positions sont asymétriques, trois longues pour une courte. [selection_exposure_vs_training_trend.csv ; LOG E20]
2. D'où trois mécanismes symétriques. Au criblage, le miroir seul ne suffit pas ; avec les positions symétriques, oui. [3 seeds, LOG E19]
3. Chaque point est un mois de validation : la finale v1 amplifie le marché, pente 1.17 ; la baseline le suit, 0.71.
4. → La finale v2, pente 0.15 ; exposition nette +0.04 contre +0.70. [selection_selection.csv]

## 12 · …mais aucune capacité de timing — 40 s

**Orateur B**

**Idée principale :** échec central, démontré : l'agent v2 n'anticipe pas la direction.

1. Test de symétrie : on rejoue chaque modèle sur le même mois retourné en miroir ; un agent qui lit la direction inverserait sa position.
2. Observé : corrélation +0.945. Chaque modèle garde son exposition : un biais propre, centré, pas un signal. [selection_symmetry.csv]
3. Rendement : +0.3 % par mois, intervalle de confiance qui contient zéro ; autant que le buy & hold. [selection_summary.csv]
4. Et rester en cash a un meilleur score que toutes nos configurations.

## 13 · Sur données jamais vues : le risque baisse, le rendement non — 50 s

**Orateur B**

**Idée principale :** les deux contrôles vierges confirment le bilan : biais et risque oui, rendement non.

1. Tout est mesuré sur l'ensemble des 10 seeds, l'objet soumis.
2. Folds vierges : exposition réduite, hypothèse pré-enregistrée confirmée ; drawdown 14.9 % contre 24.2 %. [secondary_hypotheses.csv ; secondary_ensemble.csv]
3. Attention : le risque baisse parce que l'exposition baisse. C'est voulu, pas une compétence.
4. Rendement : −9.7 % par mois, contre +7.4 % pour la baseline.
5. Test : +1.985 % à l'évaluation officielle, quand le marché fait +21.12 % ; par seed, moins bien que la baseline. [eval/evaluation_results.csv ; eval/robustness_analysis.md]
6. Le gain sur la v1 était déclaré non probant d'avance : neutraliser l'exposition aide mécaniquement quand le marché monte.

## 14 · Deux boucles d'apprentissage — 45 s

**Orateur B**

**Idée principale :** l'agent n'est pas le seul à surapprendre : nous aussi, et cela se corrige de la même façon.

1. Première boucle : l'agent ajuste ses poids et apprend le régime de son année.
2. → Seconde boucle : nous, qui ajustions nos configurations sur une seule fenêtre. Dix-huit essais, et la validation ne prédit plus le test : nous avons appris le régime de notre validation.
3. Même en v2 : +1.3 % par mois sur les folds qui ont servi à choisir, −9.7 % sur les autres. Et le test v1, une fois vu, nous a entraînés. [selection_ensemble.csv ; secondary_ensemble.csv]
4. Les remèdes de la v2 régularisent cette seconde boucle : données diverses, engagement préalable, données jamais vues.
5. → Regarder la validation, c'est déjà s'entraîner dessus. Merci.

# Questions probables (hors diaporama)

- **La baisse du drawdown n'est-elle pas mécanique ?** Oui : rapporté à l'exposition brute, le drawdown est le même que celui de la baseline (sélection : 0.095 / 0.643 ≈ 0.15 contre 0.167 / 1.176 ≈ 0.14). [selection_summary.csv]
- **Pourquoi ×100 si Adam est invariant à l'échelle du gradient ?** C'est l'échelle des cibles face à la sortie initiale du réseau qui compte : avec Q ≈ 0.1 et des écarts de 0.005, le biais d'initialisation domine. [LOG E05]
- **r = −0.20 est-il significatif ?** Non, les runs ne sont pas indépendants ; le point est que la validation ne prédisait pas le test, pas qu'elle le prédisait à l'envers.
- **Pourquoi l'ensemble fait-il pire que ses seeds sur les folds vierges (−9.7 % contre −0.7 %) ?** Mauvais timing à l'intérieur du mois 2021-07. [LOG E23]
- **Le piège de l'environnement ?** L'observation renvoyée par gym-trading-env est une vue réécrite au pas suivant : sans copie, le replay buffer se corrompt. [LOG E03]
- **Le placebo w7, e\* et les IC ?** w7 ne diffère de w4 qu'à partir de l'épisode 20 : c'est un placebo qui mesure le plancher de bruit, et w6 et w7 sont indiscernables. e\* n'est pas identifiable (score plat à ±0.02). Les fenêtres d'entraînement des folds se chevauchent (8 mois sur 12) : IC optimistes. [LOG E20, E22 ; README]
- **Sensibilité à la position initiale ?** L'évaluation officielle tire la position initiale au hasard : de −1.90 % à +4.39 % selon le tirage, moyenne +1.985 %. [eval/evaluation_results.csv ; LOG E24]
