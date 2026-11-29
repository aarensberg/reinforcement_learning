# Support de présentation (≤ 10 min)

Chiffres issus de `results/summary.csv`, `results/summary_with_test.csv`, `eval/` ; détails dans `LOG.md`.

## 1. Problème et environnement (1 min)
- Gym Trading Env, BTC/USDT 1h Binance, positions `[-1, 0, 0.5, 1, 2]`, frais 0.01 %, récompense log-rendement.
- Train 2025-08-17 → 2026-06-17, validation 2026-06-17 → 2026-08-17, test imposé 2026-08-17 → 2026-09-17.

## 2. Choix de l'algorithme (1 min)
- DQN (TD3) + option Double DQN : actions discrètes, off-policy + replay = efficace sur un historique unique,
  récompense dense. REINFORCE trop variant sur 7 300 pas ; A2C/PPO on-policy moins économes en données.

## 3. Baseline et diagnostic (2 min) — figure `results/figures/learning_curves.png`
- Validation (10 seeds) : tail −7.2 %, Sharpe 1.58 ; aléatoire −18 % (frais), buy & hold −4.3 %.
- Q dominées par le biais d'initialisation (récompenses ±0.005) ; entrées open/high/low ≈ 1.000 ;
  politique instable (±10 % d'un épisode à l'autre).

## 4. Optimisation fondée sur les mesures (3 min) — figure `results/figures/comparison.png`
- Phase 1 : z-score + récompense ×100 → tail +4.3 %, Sharpe 3.1 (chacun seul ne suffit pas).
- Phase 2 : DDQN, Huber, features étendues, γ 0.9, sans levier → dans le bruit ; features étendues = plus de mémorisation.
- Diagnostic : rendement d'entraînement ×114 vs ~0 en validation (mémorisation) ; ~600 trades / 2 mois.
- Phase 3 : pénalité de rotation (succès : trades ÷3.5, Sharpe 4.6) ; 3 ans d'historique (échec : appris sur 2 ans
  haussiers → levier 2) ; réseau réduit + L2 (mémorisation ÷6 mais pas de gain).
- Phases 4-5 : pénalité 0.10 % = meilleur compromis (tail +11.7 % ± 4.8 sur 10 seeds), 0.20 % trop inerte ;
  DDQN à moins d'une erreur standard → règle pré-enregistrée : `p4_turn10`.

## 5. Résultat sur le test (1.5 min) — figure `results/figures/equity_test.png`
- `evaluation_results.csv` : −9.85 % (marché +21.12 %, excès −30.97 %).
- **Amélioration non validée sur le test** : moyenne 10 seeds −10.7 % ± 7.3 (final) vs −6.8 % ± 14.3 (baseline),
  écart −4.0 points, IC 95 % [−13.5 ; +5.2]. Le −9.4 % vs −15.3 % (seed 7 vs seed 5) n'est qu'un tirage.
- Robustesse (`eval/robustness_analysis.md`) : agent final short 80 % du temps ; contribution des shorts −15.5 % log ;
  jours haussiers −19.8 % vs marché +32.6 % ; train ×14.7 (mémorisation) ; normalisation auditée sans fuite.
- Retournement haussier (+21.5 % du 19 au 21 août) ; agent vendeur 80 % du temps, biais appris sur une année à −45 %.

## 6. Conclusions (1.5 min)
- Ce qui a marché **en validation uniquement** (confirmé sur 10 seeds, non confirmé sur le test) : conditionnement des
  entrées/cibles, pénalité de rotation. Quatre causes distinctes : non-généralisation, biais positionnel, sensibilité au
  régime, validation mono-régime.
- Ce qui n'a pas marché : plus de features, plus d'historique d'un autre régime, Huber, γ plus court.
- Leçon principale : validation dans le même régime que l'entraînement → corrélation validation/test négative (−0.20).
  Pistes : walk-forward multi-régimes, séries inversées, récompense en excès du marché, ré-entraînement train+val.
