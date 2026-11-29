# DQN pour le trading BTC/USDT horaire (Gym Trading Env)

Projet de Deep Reinforcement Learning : implémentation de **DQN** (Session 2 du cours, TD3, avec
la variante Double DQN), entraînement d'un agent baseline sur Gym Trading Env (BTC/USDT 1h,
Binance), analyse des résultats, optimisation fondée sur des mesures et évaluation sur la période
imposée **2026-08-17 00:00 UTC → 2026-09-17 00:00 UTC (exclusif)**.

- Consignes : `PROJECT_INSTRUCTIONS.md`, `Project_Instruction.ipynb`.
- Journal chronologique des décisions, expériences, erreurs et résultats : [`LOG.md`](LOG.md).
- Livrable d'évaluation : [`eval/evaluation_results.csv`](eval/evaluation_results.csv) (produit par
  la fonction `evaluate_agent` fournie, recopiée à l'identique et vérifiée par un test).

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/). Python 3.12 (imposé par le notebook) est installé
automatiquement par uv.

```bash
uv sync                      # crée .venv avec les versions épinglées du notebook + torch
uv run pytest                # 40 tests (données synthétiques, aucun accès réseau)
uv run ruff check .
```

## Commandes

Toutes les commandes passent par `uv run reinforcement-learning <commande>` :

| Commande | Rôle |
|---|---|
| `data [--history-years 3]` | Télécharge (API publique Binance), valide chaque bougie horaire et met en cache dans `data/` |
| `list` | Liste les expériences du registre (`src/reinforcement_learning/experiments.py`) |
| `train <exp...> [--seeds 0 1 2 3 4] [--jobs 5] [--episodes N]` | Entraîne chaque expérience sur chaque seed (processus parallèles) |
| `report [<exp...>] [--with-test]` | Rejoue les checkpoints retenus, écrit les CSV de synthèse et les figures |
| `robustness` | Analyse de robustesse a posteriori (aucune sélection) → `eval/robustness_analysis.md` |
| `final <exp> [--episodes 10] [--no-render]` | Choisit le seed (meilleure validation), copie le modèle dans `models/final/`, produit `eval/evaluation_results.csv` |

Reproduire l'intégralité des résultats (~25 min sur un M2 Pro 10 cœurs : 105 runs de 70 à 110 s, 10 en parallèle) :

```bash
uv run reinforcement-learning data
uv run reinforcement-learning data --history-years 3
uv run reinforcement-learning train baseline norm rscale norm_rscale \
  p2_ddqn p2_huber p2_extended p2_gamma90 p2_nolev \
  p3_hist3y p3_turnover p3_small_l2 p4_turn02 p4_turn10 p4_turn_nolev p4_turn_ddqn \
  p5_turn20 p5_turn10_ddqn --jobs 10
uv run reinforcement-learning train baseline p4_turn10 p5_turn10_ddqn --seeds 5 6 7 8 9 --jobs 10
uv run reinforcement-learning report                 # validation uniquement (sélection)
uv run reinforcement-learning final p4_turn10        # livrable eval/evaluation_results.csv
uv run reinforcement-learning report --with-test     # analyse a posteriori
uv run reinforcement-learning robustness             # eval/robustness_analysis.md
```

Visualiser les épisodes d'évaluation (après `final`, logs dans `eval/render_logs/`) :

```python
from gym_trading_env.renderer import Renderer
Renderer(render_logs_dir="eval/render_logs").run()
```

Utiliser l'agent final dans le notebook de consignes : `DQNAgent.load(Path("models/final/best.pt"))`
expose `choose_action_eval(state)` ; les observations doivent être construites avec
`add_features(..., "baseline")` puis `FeatureScaler.load(Path("models/final/scaler.json")).transform(...)`
et les positions de `models/final/config.json` (voir `report.final_evaluation`).

## Structure

```
src/reinforcement_learning/
  config.py       constantes imposées (dates, frais, positions) + dataclasses de configuration
  data.py         téléchargement Binance, validation horaire, cache atomique, découpage train/val/test
  features.py     features causales (notebook / étendues) + FeatureScaler ajusté sur le train
  env.py          création de TradingEnv avec les paramètres du notebook
  agent.py        QNetwork, ReplayBuffer, DQNAgent (DQN / Double DQN, choose_action_eval)
  train.py        boucle d'entraînement, validation par épisode, checkpoints, parallélisation
  evaluation.py   evaluate_agent (copie conforme), métriques (Sharpe, drawdown, trades), références
  experiments.py  registre des 18 configurations (ablation un changement à la fois)
  report.py       synthèse multi-seeds, figures, évaluation finale officielle
  robustness.py   analyse de robustesse a posteriori (expositions, régimes, audit de normalisation)
  cli.py          interface en ligne de commande
tests/            40 tests pytest
results/<exp>/seed_<n>/   config.json, history.csv, summary.json, scaler.json (*.pt non versionnés)
results/*.csv, results/figures/   synthèses et figures
models/final/     modèle soumis (poids 23 Ko, config, scaler, historique)
eval/             evaluation_results.csv (livrable), final_summary.json, robustness_analysis.md (+ CSV/JSON)
LOG.md            journal de bord
```

## Méthode

**Algorithme.** DQN avec replay buffer (50k, échantillonnage sans remise) et réseau cible
(synchronisé toutes les 250 mises à jour), MLP 64×64, Adam 1e-4, γ = 0.99, ε-greedy décroissant
par épisode, exactement comme au TD3 ; option Double DQN (bonus du TD3). Choix justifié par
l'espace d'actions discret (indices de positions), l'efficacité en échantillons de l'off-policy
avec replay sur un historique unique, et la récompense dense. REINFORCE serait trop variant sur
des épisodes de 7 300 pas ; A2C/PPO, on-policy, sont moins économes en données.

**Environnement.** `TradingEnv` avec frais 0.01 %, intérêts d'emprunt 0.0003 %/h, positions
`[-1, 0, 0.5, 1, 2]`, récompense par défaut `log(V_t / V_{t-1})`. Observation = features statiques
+ 2 features dynamiques (dernière position, position réelle).

**Données et absence de fuite.** Train 2025-08-17 → 2026-06-17 (7 296 h), validation
2026-06-17 → 2026-08-17 (1 464 h), test imposé (744 h). Features calculées avec des fenêtres
causales (≤ 168 h, 7 jours de warm-up téléchargés) ; normalisation ajustée sur le train seul. La
validation sert à choisir les checkpoints et les configurations ; **le test n'a été évalué qu'après
le choix final** (règle de sélection écrite dans le LOG avant de voir les résultats).

**Protocole expérimental.** Chaque configuration est entraînée sur 5 seeds (10 pour les finalistes
et la baseline), 30 épisodes complets (~219k transitions). Deux métriques de validation : le
rendement du meilleur checkpoint (biaisé par la sélection) et le *tail* = rendement moyen des
10 derniers épisodes (stabilité). Seeds fixés (Python, NumPy global utilisé par TradingEnv,
torch) : un entraînement est reproductible bit à bit (test dédié).

## Résultats

### Optimisation (validation uniquement, moyenne ± écart-type sur les seeds)

| Étape | Changement | Checkpoint | Tail | Sharpe | Trades |
|---|---|---|---|---|---|
| baseline (10 seeds) | DQN du TD3, features brutes du notebook | +10.1 % ± 6.8 | −7.2 % ± 4.0 | 1.58 | 217 |
| norm_rscale | z-score des features + récompense ×100 | +26.6 % ± 11.7 | +4.3 % ± 9.9 | 3.14 | 636 |
| p3_turnover | + pénalité de rotation 0.05 % | +37.7 % ± 7.8 | +4.8 % ± 13.2 | 4.59 | 179 |
| **p4_turn10** (10 seeds, **final**) | pénalité 0.10 % | +34.7 % ± 8.6 | **+11.7 % ± 4.8** | 4.67 | 85 |
| p5_turn10_ddqn (10 seeds) | + Double DQN | +36.1 % ± 8.1 | +13.3 % ± 7.3 | 4.66 | 76 |

Références validation : buy & hold −4.3 %, short constant +4.3 %, aléatoire −18.2 %.
Essais **sans succès** (détails et explications dans `LOG.md`) : normalisation seule (plus de
trades, tail −11.8 %), Huber, features étendues (variance doublée, mémorisation ×1 425), γ = 0.9,
3 ans d'historique (tail −16.9 % : entraîné sur deux années haussières, l'agent se met en levier
2), réseau réduit + L2 (moins de mémorisation mais pas de gain), pénalité 0.20 % (trop inerte).

Diagnostics clés qui ont guidé les changements :
1. baseline : Q dominées par le biais d'initialisation (récompenses ~±0.005), entrées mal
   conditionnées (open/high/low ≈ 1.000) → normalisation + mise à l'échelle de la récompense ;
2. surapprentissage massif (rendement d'entraînement ×114 contre ~0 en validation) et rotation
   excessive (~600 trades en 2 mois, l'agent aléatoire perd 14 points en frais) → pénalité de rotation.

![Courbes d'apprentissage](results/figures/learning_curves.png)

### Évaluation sur la période imposée (2026-08-17 → 2026-09-17)

`eval/evaluation_results.csv` (agent `p4_turn10`, seed 7) : rendement moyen **−9.85 %** sur
10 épisodes, marché **+21.12 %**, excès **−30.97 %**.

**L'amélioration obtenue en validation n'est pas validée sur le test.** En moyenne sur 10 seeds
(checkpoints choisis en validation), la configuration finale fait **−10.7 % ± 7.3** contre
**−6.8 % ± 14.3** pour la baseline (écart −4.0 points, IC 95 % bootstrap [−13.5 ; +5.2]). La
comparaison agent soumis (−9.4 %) vs baseline retenue par la même règle (seed 5, −15.3 %) repose
sur un seul tirage par configuration et ne vaut pas validation. Détails :
[`eval/robustness_analysis.md`](eval/robustness_analysis.md) — définition exacte de la baseline,
métriques par seed, exposition et temps long/short/flat, PnL par trade, performance par régime
journalier, contribution des shorts (−15.5 % log pour l'agent final, plus que sa perte totale),
hausse du 19 au 21 août (67 % de la perte), audit de normalisation (aucune information future).

![Capital sur le test](results/figures/equity_test.png)

Analyse a posteriori (`results/summary_with_test.csv`, aucune décision n'en dépend) : le test est
un retournement haussier (+21.5 % entre le 19 et le 21 août) après une année d'entraînement
baissière (−45 %). Les politiques optimisées en validation (même régime baissier) sont vendeuses
80-90 % du temps ; la corrélation entre rendement de validation et de test sur les 105 runs est
négative (−0.20). Aucune configuration ne bat le buy & hold sur ce mois.

![Comparaison validation / test](results/figures/comparison_with_test.png)

## Hypothèses, limites et pistes

- **Non-stationnarité** : l'agent apprend surtout la tendance du régime d'entraînement ; une seule
  fenêtre de validation du même régime ne permet pas de le détecter. Pistes : validation
  walk-forward multi-régimes, augmentation par séries inversées, récompense en excès du marché ou
  pénalité d'exposition nette, ré-entraînement sur train + validation.
- **Bruit statistique** : écarts-types inter-seeds de 5-13 points ; 18 configurations comparées sur
  la même validation (comparaisons multiples) → seuls les écarts confirmés sur 10 seeds sont retenus.
- **Exécution** : ordres exécutés au prix de clôture sans slippage (modèle de TradingEnv).
- **Budget** : 30 épisodes par run suffisent à observer la convergence et la mémorisation ; un
  budget plus long aggrave la mémorisation (courbe du rendement d'entraînement).
- La position initiale aléatoire de l'environnement d'évaluation explique les petites différences
  entre les 10 épisodes du CSV (politique gloutonne déterministe).
- Support de présentation : [`PRESENTATION.md`](PRESENTATION.md).
