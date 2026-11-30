# Support de présentation (≤ 10 min)

Tous les chiffres proviennent des fichiers de résultats cités ; détails et chronologie dans `LOG.md`.

## 1. Problème et algorithme (1 min)
- Gym Trading Env, BTC/USDT 1h Binance, frais 0.01 %, récompense log-rendement ; test imposé
  2026-08-17 → 2026-09-17.
- DQN (TD3) + Double DQN en option : actions discrètes, off-policy + replay = économe en données sur
  un historique unique, récompense dense. REINFORCE trop variant, A2C/PPO on-policy moins économes.

## 2. v1 : baseline, diagnostic, optimisation (3 min) — `results/figures/learning_curves.png`
- Baseline (10 seeds) : validation −7.2 % ; Q dominées par le biais d'initialisation, entrées mal
  conditionnées, ~600 trades / 2 mois.
- Succès en validation : z-score + récompense ×100 (+4.3 %), pénalité de rotation (0.10 % : +11.7 %
  ± 4.8, 85 trades). Échecs : features étendues, Huber, γ 0.9, 3 ans d'historique, L2, pénalité 0.20 %.
- Test v1 : −9.85 % (marché +21.12 %) ; agent short 80 % du temps (biais appris sur une année à
  −45 %), mémorisation ×14.7, corrélation validation/test −0.20 (`eval/v1/robustness_analysis.md`).

## 3. v2 : généraliser sans toucher au test (2.5 min) — `results/walkforward/figures/`
- Protocole écrit avant les résultats : 10 folds mensuels multi-régimes + 4 folds secondaires
  vierges ; score pénalisant instabilité, drawdown, rotation, biais persistant ; décision figée.
- Mécanismes symétriques : séries miroir, positions symétriques, coût d'exposition, exploration.
- Résultat (10 × 10) : biais +0.04 contre +0.70 (baseline), pente sur le marché 0.16 contre 0.71-1.17,
  drawdown 9.5 % contre 17 % ; rendement ≈ 0 (IC [−1.3 ; +2.1] %) ; cash S = 0 > toutes les configs.
- Test de symétrie négatif : les modèles ne retournent pas leur exposition sur le marché miroir →
  biais aléatoires et centrés, pas de timing. w6 vs w7 = placebo (plancher de bruit).

## 4. Validation secondaire puis test (2 min) — `test_equity_v2.png`
- Secondaire 2021-2022 : H1 (biais réduit) confirmée ; H2-H5 (pente, score, R > 0, R > buy & hold)
  non confirmées ; drawdown 14 % contre 25-27 %.
- Test (une seule évaluation) : CSV +1.985 % (marché +21.12 %), DD 7.5 % ≈ buy & hold 7.7 %.
- **Non validé sur le test** : moyenne des seeds +6.3 % contre +12.2 % pour la baseline v2 (IC de
  l'écart [−19.8 ; +7.1]) ; gain v1 → v2 non probant (neutralisation dans un mois haussier).

## 5. Conclusions (1.5 min)
- Ce qui marche : conditionnement des entrées/cibles et pénalité de rotation (v1, validation) ;
  suppression du biais directionnel et du risque par des mécanismes symétriques (v2, confirmé hors
  sélection).
- Ce qui ne marche pas : aucun gain de rendement démontré ; DQN + features horaires = pas de timing.
- Méthode : une validation mono-régime récompense le biais du régime ; walk-forward, règles
  pré-enregistrées et contrôle vierge sont indispensables pour ne pas se tromper soi-même.
