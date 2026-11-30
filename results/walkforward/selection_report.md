# Walk-forward — folds de selection

## Classement (score pré-enregistré, e* = argmax sur la grille d'épisodes)

| experiment | episode | eligible | n_seeds | score | mean_logret | fold_std | seed_std | mean_max_dd | net_exposure | trades_per_month |
|---|---|---|---|---|---|---|---|---|---|---|
| w6_expcost | 15 | True | 10 | -0.079 | +0.003 | +0.028 | +0.074 | +0.095 | +0.043 | +77.890 |
| w7_explore | 20 | True | 10 | -0.084 | -0.001 | +0.022 | +0.085 | +0.099 | +0.013 | +81.660 |
| p4_turn10 | 25 | True | 10 | -0.191 | +0.013 | +0.105 | +0.116 | +0.176 | +0.681 | +96.840 |
| baseline | 10 | True | 10 | -0.225 | -0.033 | +0.092 | +0.107 | +0.167 | +0.704 | +147.280 |

Référence : la stratégie cash a S = 0 (aucun rendement, aucun risque).

## Sensibilité du rang aux poids (information, ne modifie pas le choix)

| experiment | pré-enregistré | sans pénalité | pénalités x2 | sans biais | biais x4 |
|---|---|---|---|---|---|
| baseline | 4 | 4 | 4 | 4 | 4 |
| p4_turn10 | 3 | 1 | 3 | 3 | 3 |
| w6_expcost | 1 | 3 | 1 | 1 | 1 |
| w7_explore | 2 | 2 | 2 | 2 | 2 |

## Synthèse à e* (moyenne des seeds par fold, puis moyenne des folds ; IC 95 % bootstrap sur les folds)

| experiment | mean_R | ci_lo | ci_hi | slope_on_market | corr_with_market | net_exposure | gross_exposure | time_long | time_short | time_flat | max_dd | trades | R_up | ne_up | R_range | ne_range | R_down | ne_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w6_expcost | +0.003 | -0.013 | +0.021 | +0.155 | +0.483 | +0.043 | +0.643 | +0.427 | +0.364 | +0.210 | -0.095 | +77.890 | +0.017 | +0.015 | +0.007 | +0.072 | -0.014 | +0.014 |
| w7_explore | -0.001 | -0.013 | +0.012 | +0.067 | +0.262 | +0.013 | +0.647 | +0.416 | +0.371 | +0.213 | -0.099 | +81.660 | +0.008 | +0.037 | -0.002 | -0.016 | -0.006 | +0.044 |
| p4_turn10 | +0.013 | -0.046 | +0.079 | +1.174 | +0.970 | +0.681 | +1.276 | +0.567 | +0.298 | +0.135 | -0.176 | +96.840 | +0.189 | +1.239 | +0.000 | +0.406 | -0.082 | +0.766 |
| baseline | -0.033 | -0.088 | +0.023 | +0.712 | +0.674 | +0.704 | +1.176 | +0.656 | +0.236 | +0.108 | -0.167 | +147.280 | +0.077 | +0.657 | -0.040 | +0.759 | -0.094 | +0.645 |
| buy & hold | +0.003 | -0.045 | +0.057 | +nan | +nan | +nan | +nan | +nan | +nan | +nan | -0.122 | +nan | +0.153 | +nan | -0.008 | +nan | -0.079 | +nan |
| short | -0.010 | -0.071 | +0.041 | +nan | +nan | +nan | +nan | +nan | +nan | +nan | -0.129 | +nan | -0.181 | +nan | +0.008 | +nan | +0.073 | +nan |
| cash | +0.000 | +0.000 | +0.000 | +nan | +nan | +nan | +nan | +nan | +nan | +nan | +0.000 | +nan | +0.000 | +nan | +0.000 | +nan | +0.000 | +nan |

## Incertitude du score (bootstrap apparié folds × seeds, 1000 tirages)

| experiment | score | ci_lo | ci_hi | p_first |
|---|---|---|---|---|
| w6_expcost | -0.079 | -0.120 | -0.051 | +0.658 |
| w7_explore | -0.084 | -0.119 | -0.060 | +0.342 |
| p4_turn10 | -0.191 | -0.273 | -0.107 | +0.000 |
| baseline | -0.225 | -0.321 | -0.130 | +0.000 |

## Exposition nette vs tendance de la fenêtre d'entraînement (par fold)

| experiment | corr_ne_train_trend | slope_ne_per_train_logret |
|---|---|---|
| baseline | +0.474 | +0.422 |
| p4_turn10 | +0.925 | +1.092 |
| w6_expcost | +0.139 | +0.040 |
| w7_explore | +0.324 | +0.065 |

## Test de symétrie (checkpoint rejoué sur le mois de validation miroir)

Politique symétrique (réagit à la direction des prix) : corrélation exposition réelle / miroir
≈ −1 et somme ≈ 0. Corrélation ≈ +1 : exposition propre au modèle, insensible à la direction.

| experiment | corr_ne_real_mirror | mean_ne_real | mean_ne_mirror | mean_abs_ne_sum |
|---|---|---|---|---|
| baseline | +0.992 | +0.704 | +0.715 | +2.082 |
| p4_turn10 | +0.962 | +0.681 | +0.768 | +1.884 |
| w6_expcost | +0.945 | +0.043 | +0.096 | +0.805 |
| w7_explore | +0.892 | +0.013 | +0.082 | +0.712 |

## Ensemble des seeds (moyenne des Q) à e*

| experiment | mean_R | std_R | max_dd | net_exposure | trades | n_members |
|---|---|---|---|---|---|---|
| baseline | +0.006 | +0.143 | -0.187 | +0.778 | +129.500 | 10 |
| p4_turn10 | +0.029 | +0.105 | -0.157 | +0.517 | +45.700 | 10 |
| w6_expcost | +0.013 | +0.046 | -0.067 | +0.098 | +38.300 | 10 |
| w7_explore | +0.025 | +0.052 | -0.067 | +0.036 | +30.500 | 10 |
