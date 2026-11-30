# Walk-forward — folds de secondary

## Hypothèses pré-enregistrées (E20), bootstrap folds × seeds, IC 95 %

| hypothesis | estimate | ci_lo | ci_hi | n_valid_draws | n_draws | verdict |
|---|---|---|---|---|---|---|
| H1 |expo. nette| finale < baseline | +0.620 | +0.162 | +1.034 | 2000 | 2000 | confirmée |
| H2 |pente marché| finale < baseline | +0.668 | -0.073 | +1.085 | 1978 | 2000 | non confirmée |
| H3 S(finale) > S(baseline) | +0.173 | -0.050 | +0.322 | 2000 | 2000 | non confirmée |
| H4 R(finale) > 0 (cash) | -0.007 | -0.079 | +0.055 | 2000 | 2000 | non confirmée |
| H5 R(finale) > buy & hold | -0.060 | -0.286 | +0.104 | 2000 | 2000 | non confirmée |

## Synthèse à e* (moyenne des seeds par fold, puis moyenne des folds ; IC 95 % bootstrap sur les folds)

| experiment | mean_R | ci_lo | ci_hi | slope_on_market | corr_with_market | net_exposure | gross_exposure | time_long | time_short | time_flat | max_dd | trades | R_up | ne_up | R_range | ne_range | R_down | ne_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w6_expcost | -0.007 | -0.055 | +0.040 | +0.076 | +0.315 | +0.152 | +0.684 | +0.483 | +0.311 | +0.206 | -0.144 | +143.575 | +0.016 | +0.192 | +0.020 | +0.008 | -0.080 | +0.215 |
| p4_turn10 | -0.084 | -0.212 | +0.001 | +0.374 | +0.700 | +0.846 | +1.375 | +0.635 | +0.264 | +0.100 | -0.270 | +127.175 | -0.038 | +1.135 | +0.018 | +0.031 | -0.277 | +1.085 |
| baseline | -0.025 | -0.186 | +0.118 | +0.744 | +0.974 | +0.772 | +1.290 | +0.677 | +0.259 | +0.064 | -0.245 | +147.175 | +0.117 | +0.715 | -0.068 | +0.929 | -0.265 | +0.729 |
| buy & hold | +0.053 | -0.149 | +0.275 | +nan | +nan | +nan | +nan | +nan | +nan | +nan | -0.167 | +nan | +0.227 | +nan | -0.016 | +nan | -0.226 | +nan |
| short | -0.122 | -0.446 | +0.116 | +nan | +nan | +nan | +nan | +nan | +nan | +nan | -0.256 | +nan | -0.344 | +nan | +0.015 | +nan | +0.184 | +nan |
| cash | +0.000 | +0.000 | +0.000 | +nan | +nan | +nan | +nan | +nan | +nan | +nan | +0.000 | +nan | +0.000 | +nan | +0.000 | +nan | +0.000 | +nan |

## Incertitude du score (bootstrap apparié folds × seeds, 1000 tirages)

| experiment | score | ci_lo | ci_hi | p_first |
|---|---|---|---|---|
| w6_expcost | -0.151 | -0.261 | -0.049 | +0.938 |
| baseline | -0.324 | -0.508 | -0.105 | +0.062 |
| p4_turn10 | -0.383 | -0.571 | -0.169 | +0.000 |

## Exposition nette vs tendance de la fenêtre d'entraînement (par fold)

| experiment | corr_ne_train_trend | slope_ne_per_train_logret |
|---|---|---|
| baseline | -0.208 | -0.032 |
| p4_turn10 | +0.981 | +0.534 |
| w6_expcost | -0.017 | -0.003 |

## Test de symétrie (checkpoint rejoué sur le mois de validation miroir)

Politique symétrique (réagit à la direction des prix) : corrélation exposition réelle / miroir
≈ −1 et somme ≈ 0. Corrélation ≈ +1 : exposition propre au modèle, insensible à la direction.

| experiment | corr_ne_real_mirror | mean_ne_real | mean_ne_mirror | mean_abs_ne_sum |
|---|---|---|---|---|
| baseline | +0.931 | +0.772 | +0.870 | +2.255 |
| p4_turn10 | +0.940 | +0.846 | +0.864 | +1.870 |
| w6_expcost | +0.946 | +0.152 | +0.204 | +0.829 |

## Ensemble des seeds (moyenne des Q) à e*

| experiment | mean_R | std_R | max_dd | net_exposure | trades | n_members |
|---|---|---|---|---|---|---|
| baseline | +0.074 | +0.266 | -0.242 | +0.899 | +120.250 | 10 |
| p4_turn10 | +0.090 | +0.236 | -0.233 | +0.844 | +66.250 | 10 |
| w6_expcost | -0.097 | +0.082 | -0.149 | +0.190 | +81.000 | 10 |
