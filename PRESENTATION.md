---
marp: true
paginate: true
title: DQN BTC/USDT — généraliser sans regarder le test
---

<!-- Ancien brouillon, remplacé par presentation/presentation.html (LOG E28). Rectifications :
     année d'entraînement −44 % (−43.99 %), pas −45 %. -->

<!-- Diapositives au format Marp (https://marp.app) : `npx @marp-team/marp-cli PRESENTATION.md --pdf`
     ou extension VS Code « Marp ». Durée cible : 10 min. Tous les chiffres proviennent des fichiers
     cités ; chronologie et preuves dans LOG.md. -->

# DQN pour le trading BTC/USDT horaire

- Gym Trading Env, Binance 1h, frais 0.01 %, récompense log-rendement
- Test imposé : 2026-08-17 → 2026-09-17 (exclusif), jamais utilisé pour décider
- Deux protocoles : **v1** (validation unique) puis **v2** (walk-forward pré-enregistré)

---

# Pourquoi DQN (1 min)

- Actions discrètes = indices de positions → méthode fondée sur la valeur
- Off-policy + replay : économe en données sur un historique unique ; récompense dense
- REINFORCE : variance trop forte sur 7 000+ pas ; A2C/PPO on-policy moins économes
- Implémentation du TD3 (replay, réseau cible) + option Double DQN ; 58 tests

---

# v1 : baseline et diagnostic (1 min)

![w:900](results/figures/learning_curves.png)

- Baseline (10 seeds) : validation −7.2 % ; Q dominées par l'initialisation ; entrées mal
  conditionnées ; ~600 trades / 2 mois ; mémorisation de l'entraînement

---

# v1 : optimisation sur une validation unique (1.5 min)

| Changement | Validation (fin d'entraînement) | Trades |
|---|---|---|
| baseline | −7.2 % ± 4.0 | 217 |
| z-score + récompense ×100 | +4.3 % ± 9.9 | 636 |
| + pénalité de rotation 0.10 % | **+11.7 % ± 4.8** | 85 |

- Échecs : features étendues, Huber, γ 0.9, 3 ans d'historique, L2, pénalité 0.20 %
- **Test v1 : −9.85 %** (marché +21.12 %) : agent short 80 % du temps, biais appris sur une
  année à −45 % ; corrélation validation/test −0.20 (`eval/v1/robustness_analysis.md`)

---

# v2 : protocole écrit avant les résultats (1 min)

- 10 folds mensuels de sélection (2023-07 … 2026-07 ; 2 haussiers, 3 baissiers, 5 neutres) +
  4 folds secondaires vierges (2021-03 … 2022-03)
- Score : R̄ − 0.5 σ_folds − 0.25 σ_seeds − 0.5 DD − 0.05 |expo. nette|, rotation ≤ 150/mois
- Mécanismes **symétriques** : séries miroir, positions symétriques, coût d'exposition,
  exploration, Double DQN ; décision figée (`final_decision.json`), soumission v2 quel que soit le test

---

# v2 : le biais directionnel disparaît (1 min)

![w:620](results/walkforward/figures/selection_regime_dependence.png)

- Exposition nette +0.04 (w6) contre +0.70 (baseline) ; pente sur le marché 0.15 contre 0.71-1.17
- Corrélation exposition / tendance d'entraînement : 0.14 (w6) contre 0.93 (p4_turn10) ;
  secondaire : −0.02 contre 0.98

---

# v2 : mais aucun gain de rendement (1 min)

![w:760](results/walkforward/figures/selection_scores.png)

- w6 : R +0.3 %/mois [−1.3 ; +2.1] ; **cash (S = 0) bat toutes les configurations**
- Test de symétrie négatif (corr. réel/miroir +0.95) : biais centrés, pas de timing
- w6 vs w7 = placebo (plancher de bruit) ; e* non identifiable

---

# Validation secondaire (1 min)

- H1 biais plus faible que la baseline : **confirmée** (+0.62 [+0.16 ; +1.03])
- H2 pente, H3 score, H4 R > 0, H5 R > buy & hold : **non confirmées**
- Seeds w6 : −0.7 %/mois, DD 14 % (références 25-27 %), buy & hold +5.3 %
- **Ensemble soumis : −9.7 %/mois** (+1.3 % sur les folds de sélection, optimiste) :
  dispersion réduite, rendement instable

---

# Test : évalué une seule fois (1 min)

![w:900](results/walkforward/figures/test_equity_v2.png)

- CSV : **+1.985 %** (marché +21.12 %) ; rejeu de l'ensemble (position initiale 0) : +2.3 %, DD 7.5 % (buy & hold 7.7 %)
- **Non validé** : seeds w6 +6.3 % contre +12.2 % pour la baseline v2 (écart IC [−19.8 ; +7.1])
- Gain v1 → v2 non probant (déclaré avant) : neutralisation dans un mois haussier

---

# Conclusions (1 min)

- **Marche** : conditionnement entrées/cibles, pénalité de rotation (validation v1) ;
  suppression du biais directionnel et du risque (v2, confirmé hors sélection)
- **Ne marche pas** : aucun gain de rendement démontré ; DQN + features horaires = pas de timing
- **Méthode** : une validation mono-régime récompense le biais du régime ; walk-forward,
  règles pré-enregistrées, contrôle vierge et évaluation unique du test
