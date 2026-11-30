# Analyse de robustesse (a posteriori, sans sélection)

Générée par `uv run reinforcement-learning robustness` (`src/reinforcement_learning/robustness.py`).
Aucun modèle n'a été modifié ni choisi à partir du test : on rejoue les checkpoints `best.pt` déjà
sélectionnés sur la validation. Données brutes : `eval/v1/robustness_metrics.csv`,
`eval/v1/robustness_regimes.csv`, `eval/v1/robustness_rally.csv`, `eval/v1/robustness_normalization_audit.json`.

## Définitions

- **Baseline** = configuration `baseline` du registre : DQN du TD3 (MLP 64×64, ReLU, MSE, Adam
  lr 1e-4, γ 0.99, batch 64, buffer 50 000, réseau cible synchronisé toutes les 250 mises à jour,
  ε 1 → 0.01 avec décroissance ×0.85 par épisode, 1 000 transitions avant apprentissage), 5 features
  brutes du notebook (non normalisées) + 2 features dynamiques, positions [−1, 0, 0.5, 1, 2],
  récompense = log-rendement de l'environnement (sans mise à l'échelle ni pénalité), 30 épisodes
  complets sur 2025-08-17 → 2026-06-17. Pour chaque seed (0-9), checkpoint au meilleur rendement de
  validation. Baseline « de référence » (même règle que l'agent soumis) : seed 5.
- **Agent final** = configuration `p4_turn10` (baseline + z-score des features ajusté sur le train +
  récompense ×100 + pénalité de rotation 0.10 % × |Δposition|), 10 seeds ; **agent soumis** = seed
  7 (`models/v1_final/`).
- **Buy & hold** = position 1 constante (déterministe : pas d'écart-type).
- Rejeu glouton avec position initiale 0 (le CSV officiel tire la position initiale au hasard :
  écart ≤ 1.2 point). Écarts-types = entre seeds ; IC 95 % = bootstrap percentile de la moyenne
  (10 000 tirages, seed 0) — avec n = 10, ces IC sont indicatifs.
- Contributions long/short : somme des log-rendements horaires du portefeuille pendant les heures
  où la position tenue est > 0 / < 0 (décomposition additive exacte du log-rendement total).
- PnL/trade = PnL total en $ (capital initial 1 000 $) / nombre de changements de position.

## 1. Test (2026-08-17 → 2026-09-17) — synthèse

Format : moyenne ± écart-type [IC 95 %] sur 10 seeds.

| Métrique | Baseline (10 seeds) | Agent final `p4_turn10` (10 seeds) | Agent soumis (seed 7) | Buy & hold |
|---|---|---|---|---|
| Rendement | -6.8 ± 14.3 % [-14.7 ; +2.1] | -10.7 ± 7.3 % [-14.8 ; -6.2] | -9.4 % | +21.1 % |
| Sharpe | -1.6 ± 4.2 [-3.9 ; 1.0] | -3.0 ± 2.2 [-4.3 ; -1.7] | -2.48 | 5.41 |
| Drawdown max | -17.7 ± 9.3 % [-22.8 ; -12.0] | -18.0 ± 6.2 % [-21.4 ; -14.2] | -16.1 % | -7.7 % |
| Exposition nette | -0.4 ± 0.6 [-0.7 ; -0.1] | -0.7 ± 0.1 [-0.7 ; -0.6] | -0.69 | 1.00 |
| Exposition brute | 0.9 ± 0.3 [0.7 ; 1.1] | 0.9 ± 0.1 [0.9 ; 1.0] | 0.96 | 1.00 |
| % long | +24.5 ± 32.7 % [+7.4 ; +45.6] | +10.2 ± 4.8 % [+7.5 ; +13.1] | +7.4 % | +100.0 % |
| % short | +65.5 ± 39.2 % [+41.2 ; +86.9] | +80.2 ± 9.4 % [+74.3 ; +85.2] | +82.5 % | +0.0 % |
| % flat | +9.9 ± 29.0 % [+0.3 ; +28.5] | +9.7 ± 8.7 % [+5.2 ; +15.2] | +10.1 % | +0.0 % |
| Trades | 101.8 ± 225.4 [23.7 ; 247.0] | 61.4 ± 20.4 [50.2 ; 74.1] | 61.00 | 0.00 |
| PnL/trade ($) | -2.3 ± 8.4 [-6.8 ; 3.1] | -2.2 ± 1.7 [-3.1 ; -1.2] | -1.54 | n/a |
| Contrib. long (log) | +5.8 ± 6.3 % [+2.3 ; +9.7] | +4.0 ± 4.0 % [+1.7 ; +6.4] | +7.4 % | +19.2 % |
| Contrib. short (log) | -13.8 ± 8.6 % [-18.5 ; -8.5] | -15.5 ± 4.7 % [-18.2 ; -12.6] | -17.1 % | +0.0 % |

**Écart agent final − baseline (rendement test moyen)** : -4.0 % (IC 95 % bootstrap [-13.5 % ; +5.2 %], t de Welch = -0.78).

> **L'amélioration n'est pas validée sur le test** : la configuration finale sous-performe la
> baseline en moyenne sur les seeds (-10.7 % contre -6.8 %). Le gain mesuré en validation ne se transfère pas.
> La comparaison agent soumis (seed 7, -9.4 %) vs baseline de référence
> (seed 5, -15.3 %) est favorable mais repose sur un seul tirage par
> configuration et ne doit pas être présentée comme une validation.

## 2. Résultats par seed (test)

### Baseline

| seed | Rendement | Sharpe | Drawdown max | Exposition nette | Exposition brute | % long | % short | % flat | Trades | PnL/trade ($) | Contrib. long (log) | Contrib. short (log) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | -22.7 % | -6.73 | -27.9 % | -0.96 | 1.00 | +1.6 % | +98.0 % | +0.4 % | 17.00 | -13.33 | -1.3 % | -24.3 % |
| 1 | +3.8 % | 1.00 | -10.3 % | -0.07 | 1.01 | +45.8 % | +54.2 % | +0.0 % | 49.00 | 0.78 | +12.1 % | -8.4 % |
| 2 | -14.8 % | -4.27 | -21.1 % | -0.97 | 1.00 | +1.6 % | +98.3 % | +0.1 % | 21.00 | -7.05 | +2.7 % | -18.7 % |
| 3 | -1.1 % | -0.31 | -17.7 % | 0.00 | 1.00 | +50.2 % | +49.8 % | +0.0 % | 742.00 | -0.01 | +9.4 % | -10.5 % |
| 4 | -14.9 % | -3.29 | -24.0 % | -0.93 | 0.95 | +1.6 % | +94.3 % | +4.0 % | 55.00 | -2.70 | +2.5 % | -18.4 % |
| 5 | -15.3 % | -3.67 | -25.7 % | -0.86 | 1.03 | +4.7 % | +94.5 % | +0.8 % | 35.00 | -4.36 | +2.8 % | -19.3 % |
| 6 | +18.9 % | 5.79 | -3.5 % | 0.51 | 0.51 | +100.0 % | +0.0 % | +0.0 % | 11.00 | 17.15 | +17.3 % | +0.0 % |
| 7 | -14.6 % | -3.05 | -22.0 % | -0.07 | 1.29 | +30.7 % | +68.0 % | +1.3 % | 21.00 | -6.95 | +1.9 % | -17.6 % |
| 8 | +12.3 % | 4.42 | -1.9 % | 0.11 | 0.11 | +7.5 % | +0.0 % | +92.5 % | 46.00 | 2.67 | +11.7 % | +0.0 % |
| 9 | -19.2 % | -5.78 | -22.7 % | -0.96 | 1.00 | +1.7 % | +98.0 % | +0.3 % | 21.00 | -9.16 | -1.0 % | -20.3 % |

### Agent final `p4_turn10`

| seed | Rendement | Sharpe | Drawdown max | Exposition nette | Exposition brute | % long | % short | % flat | Trades | PnL/trade ($) | Contrib. long (log) | Contrib. short (log) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | -12.3 % | -3.49 | -19.4 % | -0.76 | 1.00 | +9.7 % | +88.0 % | +2.3 % | 37.00 | -3.33 | +2.1 % | -15.3 % |
| 1 | -12.6 % | -3.41 | -20.4 % | -0.62 | 1.01 | +13.2 % | +81.6 % | +5.2 % | 60.00 | -2.10 | +2.4 % | -15.8 % |
| 2 | +3.8 % | 1.03 | -5.9 % | -0.61 | 0.92 | +10.5 % | +76.4 % | +13.1 % | 85.00 | 0.44 | +11.5 % | -7.6 % |
| 3 | -20.7 % | -6.65 | -23.6 % | -0.80 | 0.99 | +6.1 % | +89.5 % | +4.4 % | 45.00 | -4.61 | -2.0 % | -21.1 % |
| 4 | -19.2 % | -5.55 | -25.4 % | -0.82 | 0.91 | +3.4 % | +86.4 % | +10.2 % | 43.00 | -4.45 | +0.6 % | -21.8 % |
| 5 | -3.3 % | -0.96 | -13.7 % | -0.49 | 0.85 | +16.4 % | +67.3 % | +16.3 % | 102.00 | -0.33 | +6.1 % | -9.3 % |
| 6 | -15.5 % | -4.34 | -23.1 % | -0.77 | 1.00 | +7.5 % | +88.7 % | +3.8 % | 70.00 | -2.21 | +0.5 % | -17.2 % |
| 7 | -9.4 % | -2.48 | -16.1 % | -0.69 | 0.96 | +7.4 % | +82.5 % | +10.1 % | 61.00 | -1.54 | +7.4 % | -17.1 % |
| 8 | -6.4 % | -1.72 | -11.0 % | -0.46 | 0.77 | +8.6 % | +61.4 % | +30.0 % | 65.00 | -0.99 | +5.5 % | -11.9 % |
| 9 | -11.5 % | -2.92 | -21.5 % | -0.53 | 1.06 | +19.0 % | +79.8 % | +1.2 % | 46.00 | -2.51 | +5.5 % | -17.8 % |

## 3. Sensibilité au régime

### 3.1 Par période (régime de marché global)

| Période | Marché | Baseline | Agent final | Buy & hold | % short baseline | % short final |
|---|---|---|---|---|---|---|
| train | -44.0 % | +7.3 ± 49.6 % [-22.4 ; +35.8] | +1374.2 ± 1916.1 % [+565.3 ; +2624.7] | -44.0 % | +64 % | +79 % |
| val | -4.3 % | +10.1 ± 6.8 % [+6.2 ; +14.0] | +34.7 ± 8.6 % [+29.9 ; +39.9] | -4.3 % | +63 % | +87 % |
| test | +21.1 % | -6.8 ± 14.3 % [-14.7 ; +2.1] | -10.7 ± 7.3 % [-14.8 ; -6.2] | +21.1 % | +66 % | +80 % |

Le rendement « train » est obtenu en rejouant la politique gloutonne sur la période
d'entraînement elle-même (mesure de mémorisation, pas de généralisation).

### 3.2 Par régime journalier sur le test

Jour « up » / « down » si le log-rendement du marché du jour UTC dépasse ±1 %, « range » sinon.
Log-rendements cumulés sur les heures du régime (moyenne ± écart-type entre seeds).

| Régime | Jours | Marché (log) | Baseline (log) | Final (log) | B&H (log) | Expo. nette baseline | Expo. nette final | Contrib. short baseline | Contrib. short final |
|---|---|---|---|---|---|---|---|---|---|
| up | 9 | +32.6 % | -13.9 ± 21.7 % [-26.0 ; -0.8] | -19.8 ± 9.3 % [-25.1 ; -14.2] | +32.6 % | -0.43 | -0.47 | -23.1 % | -25.9 % |
| range | 15 | +1.8 % | +0.2 ± 5.2 % [-2.7 ; +3.5] | -1.0 ± 2.8 % [-2.6 ; +0.6] | +1.8 % | -0.41 | -0.75 | -1.0 % | -1.3 % |
| down | 7 | -15.2 % | +5.6 ± 10.2 % [-0.3 ; +11.6] | +9.2 ± 3.6 % [+7.2 ; +11.4] | -15.2 % | -0.43 | -0.70 | +10.3 % | +11.7 % |

## 4. Contribution des positions courtes

### 4.1 Sur tout le test

- Agent final : log-rendement total -11.6 ± 8.1 % [-16.2 ; -6.7], dont short -15.5 ± 4.7 % [-18.2 ; -12.6],
  long +4.0 ± 4.0 % [+1.7 ; +6.4] (flat = 0 par construction, hors frais d'entrée).
- Baseline : total -8.0 ± 14.8 % [-16.2 ; +1.1], dont short -13.8 ± 8.6 % [-18.5 ; -8.5],
  long +5.8 ± 6.3 % [+2.3 ; +9.7].
- Agent soumis (seed 7) : total -9.9 %, short -17.1 %, long +7.4 %, +83 % du temps à découvert.

### 4.2 Hausse du 2026-08-19 au 2026-08-21 inclus (72 h)

| Agent | Marché (log) | Agent (log) | Contrib. short | Contrib. long | % short | Expo. nette | Trades |
|---|---|---|---|---|---|---|---|
| Baseline (10 seeds) | +19.1 % | -6.4 ± 14.1 % [-14.5 ; +2.0] | -13.0 ± 8.8 % [-18.0 ; -7.6] | +6.6 ± 5.8 % [+3.2 ; +10.0] | +62 % | -0.32 | 13.8 |
| Agent final (10 seeds) | +19.1 % | -7.8 ± 8.5 % [-12.6 ; -2.7] | -13.4 ± 5.3 % [-16.3 ; -10.2] | +5.6 ± 3.8 % [+3.3 ; +7.8] | +54 % | -0.03 | 16.1 |
| Agent soumis (seed 7) | +19.1 % | -8.0 % | -15.5 % | +7.6 % | +60 % | -0.19 | 10 |
| Buy & hold | +19.1 % | +19.1 % | — | +19.1 % | 0 % | +1.00 | 0 |

Part de la perte totale de l'agent final concentrée sur ces 3 jours : 67% (rapport des moyennes de log-rendements).

## 5. Audit de la normalisation (aucune information future)

- Configuration finale : features `baseline`, normalisation = True.
- Statistiques du scaler estimées sur 7296 heures, période 2025-08-17 00:00 -> 2026-06-17 00:00 (exclusive) UTC.
- Scaler sauvegardé vs ré-estimé sur le split train : écart max 0.00e+00.
- Scaler sauvegardé vs scaler estimé **sans aucune donnée postérieure au 2026-06-17** : écart max 0.00e+00.
- Test perturbé (+50 % sur OHLCV) : écart du scaler 0.00e+00, écart des features
  antérieures au test 0.00e+00.
- Causalité heure par heure : pour les 744 heures du test, les features normalisées
  recalculées avec les seules données disponibles jusqu'à cette heure sont identiques à celles utilisées
  pendant l'évaluation (écart max 0.00e+00).
- Conclusion : la normalisation du test n'utilise que des statistiques du train et des fenêtres
  causales ; aucune information future n'entre dans les observations.
