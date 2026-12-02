# DQN pour le trading BTC/USDT horaire (Gym Trading Env)

Projet de Deep Reinforcement Learning : implémentation de **DQN** (Session 2 du cours, TD3, avec
la variante Double DQN), entraînement d'un agent baseline sur Gym Trading Env (BTC/USDT 1h,
Binance), analyse des résultats, optimisation fondée sur des mesures et évaluation sur la période
imposée **2026-08-17 00:00 UTC → 2026-09-17 00:00 UTC (exclusif)**.

Le projet comporte deux protocoles successifs, tous deux documentés et reproductibles :

- **v1** (journal E01-E17) : une fenêtre de validation unique de 2 mois ; optimisation en 5 phases ;
  l'agent final (`p4_turn10`) a appris le biais vendeur de son année d'entraînement et a perdu sur
  le mois de test haussier. Livrables archivés dans `eval/v1/` et `models/v1_final/`.
- **v2** (E18-E24, **livrable actuel**) : validation walk-forward multi-régimes pré-enregistrée,
  mécanismes symétriques contre le biais directionnel, sélection par un score agrégé figé avant les
  résultats, validation temporelle secondaire, agent soumis = ensemble de 10 seeds. Le test n'a servi
  à aucune décision et a été évalué une seule fois.

Liens : consignes `PROJECT_INSTRUCTIONS.md` et `Project_Instruction.ipynb` · journal
[`LOG.md`](LOG.md) · livrable [`eval/evaluation_results.csv`](eval/evaluation_results.csv) (fonction
`evaluate_agent` fournie, recopiée à l'identique et vérifiée par un test) · présentation orale
[`presentation/presentation.html`](presentation/presentation.html) (deck autonome hors ligne, diapositives en
anglais : ← → naviguer, N script, F plein écran ; script oral en français `presentation/script.md`) · ancien brouillon Marp
[`PRESENTATION.md`](PRESENTATION.md).

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/). Python 3.12 (imposé par le notebook) est installé
automatiquement par uv.

```bash
uv sync                      # .venv avec les versions épinglées du notebook + torch
uv run pytest                # 58 tests (données synthétiques, aucun accès réseau)
uv run ruff check .
```

## Commandes

Toutes les commandes passent par `uv run reinforcement-learning <commande>` :

| Commande | Rôle |
|---|---|
| `data [--history-years N]` | Télécharge (API publique Binance), valide chaque bougie horaire, met en cache dans `data/` |
| `list` | Liste les 24 configurations du registre (`experiments.py`) |
| `train <exp...> [--seeds ...] [--jobs N]` | v1 : entraînement train/validation unique |
| `report [<exp...>] [--with-test]` | v1 : synthèse, figures `results/figures/` |
| `final <exp>` / `robustness` | v1 : livrable et analyse archivés (`eval/v1/`, `models/v1_final/`) |
| `wf-train <exp...> --role selection\|secondary\|deploy [--seeds ...]` | v2 : entraînement par fold walk-forward |
| `wf-report <exp...> --role selection\|secondary [--require-seeds 10] [--freeze] [--diagnostics] [--ensemble ...]` | v2 : score pré-enregistré, décision figée, bootstrap, symétrie, hypothèses |
| `wf-final [--compare baseline p4_turn10] [--robustness-only]` | v2 : déploiement 10 seeds, `eval/evaluation_results.csv`, `eval/robustness_analysis.md` |

### Reproduire la v2 (livrable actuel, ~2 h 30 sur un M2 Pro 10 cœurs, 670 runs)

```bash
uv run reinforcement-learning data                        # données du notebook (1 an + test)
# historique étendu 2020-03 → 2026-09 téléchargé automatiquement au premier wf-train
uv run reinforcement-learning wf-train baseline p4_turn10 w2_mirror w3_sympos w4_mirror_sympos \
  w5_ddqn w6_expcost w7_explore --role selection --seeds 0 1 2 --jobs 10      # criblage (240 runs)
uv run reinforcement-learning wf-train w6_expcost w7_explore baseline p4_turn10 \
  --role selection --seeds 3 4 5 6 7 8 9 --jobs 10                            # 10 seeds (280 runs)
uv run reinforcement-learning wf-report w6_expcost w7_explore baseline p4_turn10 --role selection \
  --require-seeds 10 --freeze --diagnostics --ensemble w6_expcost w7_explore baseline p4_turn10
uv run reinforcement-learning wf-train w6_expcost baseline p4_turn10 --role secondary \
  --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 10                                       # 120 runs
uv run reinforcement-learning wf-report w6_expcost baseline p4_turn10 --role secondary \
  --diagnostics --ensemble w6_expcost baseline p4_turn10
uv run reinforcement-learning wf-final --compare baseline p4_turn10           # 30 runs + test
```

`--freeze` refuse d'écraser une décision existante (`results/walkforward/final_decision.json`) ;
pour une reproduction complète, partir d'un dossier `results/walkforward/` vide. La v1 se reproduit
avec les commandes consignées dans [`LOG.md`](LOG.md) (E05-E17) : `train … --jobs 10`, `report`,
`final p4_turn10`, `report --with-test`, `robustness`.

### Utiliser l'agent soumis dans le notebook de consignes

Les features du notebook sont identiques au jeu `baseline` ; il suffit d'appliquer le scaler du
déploiement et les positions symétriques avant `gym.make` (procédure vérifiée : elle redonne
exactement le rendement moyen du CSV, +1.985 %) :

```python
from pathlib import Path
from reinforcement_learning.agent import EnsembleAgent
from reinforcement_learning.config import ExperimentConfig
from reinforcement_learning.features import FeatureScaler

cfg = ExperimentConfig.load(Path("models/final/config.json"))
agent = EnsembleAgent.load(sorted(Path("models/final").glob("seed_*.pt")))   # expose choose_action_eval
df_eval_scaled = FeatureScaler.load(Path("models/final/scaler.json")).transform(df_eval)
POSITIONS = list(cfg.positions)                                               # [-1, -0.5, 0, 0.5, 1]
env_eval = gym.make("TradingEnv", name="BTCUSD", df=prepare_env_data(df_eval_scaled),
                    positions=POSITIONS, trading_fees=0.01/100, borrow_interest_rate=0.0003/100)
```

Rendu des épisodes d'évaluation : `Renderer(render_logs_dir="eval/render_logs").run()`.

## Structure

```
src/reinforcement_learning/
  config.py       constantes imposées (dates, frais, positions) + dataclasses de configuration
  data.py         Binance : téléchargement, validation horaire, cache atomique, historique étendu
  features.py     features causales (notebook / étendues), série miroir, FeatureScaler (fit train)
  env.py          TradingEnv avec les paramètres du notebook
  agent.py        QNetwork, ReplayBuffer, DQNAgent (DQN / Double DQN), EnsembleAgent
  train.py        boucle commune fit_agent (alternance réel/miroir, pénalités, checkpoints), v1
  evaluation.py   evaluate_agent (copie conforme), métriques, agents de référence
  experiments.py  registre des 24 configurations (une modification à la fois)
  report.py, robustness.py               v1 : synthèse, figures, robustesse a posteriori
  walkforward.py, wf_report.py, wf_stats.py, wf_final.py
                  v2 : folds, score pré-enregistré, décision figée, bootstrap, symétrie,
                  hypothèses secondaires, déploiement, évaluation officielle, robustesse test
tests/            58 tests pytest
results/<exp>/seed_<n>/        v1 : config, historique, résumé (poids non versionnés)
results/walkforward/            v2 : runs par fold, rapports *.md/*.csv, final_decision.json,
                                 screening_3seeds/, figures/, heures comblées de l'historique
models/final/                   v2 : ensemble soumis (10 × 23 Ko), config, scaler, selection.json
models/v1_final/, eval/v1/      v1 archivée
eval/                           evaluation_results.csv (livrable v2), robustness_analysis.md (+ CSV/JSON)
presentation/                   deck oral : deck.html + figures/ (make_figures.py) → presentation.html
                                 (build_deck.py), script.md, travail/ (idées, découpage, relecture)
LOG.md, PRESENTATION.md          journal ; ancien brouillon de diapositives (Marp)
```

## Méthode

**Algorithme.** DQN du TD3 : replay buffer (50k, échantillonnage sans remise), réseau cible
synchronisé toutes les 250 mises à jour, MLP 64×64, Adam 1e-4, γ = 0.99, ε-greedy décroissant par
épisode ; option Double DQN. Choix : actions discrètes (indices de positions), efficacité en données
de l'off-policy avec replay sur un historique unique, récompense dense. REINFORCE serait trop
variant sur des épisodes de 7 000+ pas ; A2C/PPO, on-policy, sont moins économes en données.

**Environnement.** `TradingEnv` avec frais 0.01 %, intérêts 0.0003 %/h, récompense log-rendement ;
observation = features + dernière position + position réelle.

**Absence de fuite.** Features à fenêtres causales (≤ 168 h, 7 jours de warm-up) ; normalisation
ajustée sur la seule fenêtre d'entraînement (par fold en v2, sur 2025-08-17 → 2026-08-17 pour le
déploiement) ; audits automatiques : prix du test ×1.5 → scaler inchangé, 744 heures du test
recalculées avec les seules données passées → écart 0 (`eval/robustness_normalization_audit.json`).
Seeds fixés (Python, NumPy global utilisé par TradingEnv, torch) : reproductibilité bit à bit testée.

**Protocole v2.** 10 folds de sélection (mois de validation 2023-07 … 2026-07, tous les 4 mois,
12 mois d'entraînement chacun ; 2 mois haussiers, 3 baissiers, 5 neutres) ; 4 folds secondaires
(2021-03 … 2022-03), strictement antérieurs à toutes les données de sélection, jamais utilisés pour
décider. Score pré-enregistré (E18) : `S = R̄ − 0.5 σ_folds − 0.25 σ_seeds − 0.5 DD − 0.05 |expo. nette moyenne|`,
inéligible au-delà de 150 trades/mois ; e* (nombre d'épisodes) et configuration = argmax de S.
Mécanismes testés (tous symétriques) : augmentation miroir (série P0²/P), positions symétriques
[−1, −0.5, 0, 0.5, 1], coût d'exposition 0.001 %/h, exploration plancher, Double DQN.

## Résultats

### v1 — optimisation sur une fenêtre de validation unique (moyenne sur les seeds)

| Étape | Changement | Validation, fin d'entraînement | Trades |
|---|---|---|---|
| baseline (10 seeds) | DQN du TD3, features brutes | −7.2 % ± 4.0 | 217 |
| norm_rscale | z-score + récompense ×100 | +4.3 % ± 9.9 | 636 |
| p3_turnover | + pénalité de rotation 0.05 % | +4.8 % ± 13.2 | 179 |
| p4_turn10 (10 seeds, finale v1) | pénalité 0.10 % | +11.7 % ± 4.8 | 85 |

Échecs documentés : features étendues, Huber, γ = 0.9, 3 ans d'historique (biais long appris sur
2 ans haussiers), réseau réduit + L2, pénalité 0.20 %. **Test v1** : −9.85 % (marché +21.12 %) ;
analyse dans `eval/v1/robustness_analysis.md` : agent short 80 % du temps, mémorisation (rendement
d'entraînement ×14.7), corrélation validation/test négative (−0.20).

### v2 — walk-forward (10 folds × 10 seeds, à e* ; `results/walkforward/selection_report.md`)

| Config | S [IC 95 %] | R moyen/mois [IC] | Expo. nette | Pente / marché | DD max | Trades/mois |
|---|---|---|---|---|---|---|
| **w6_expcost** (finale, 15 épisodes) | −0.079 [−0.120 ; −0.051] | +0.3 % [−1.3 ; +2.1] | +0.04 | +0.15 | 9.5 % | 78 |
| w7_explore | −0.084 [−0.119 ; −0.060] | −0.1 % [−1.3 ; +1.2] | +0.01 | +0.07 | 9.9 % | 82 |
| p4_turn10 (finale v1) | −0.191 [−0.273 ; −0.107] | +1.3 % [−4.6 ; +7.9] | +0.68 | +1.17 | 17.6 % | 97 |
| baseline | −0.225 [−0.321 ; −0.130] | −3.3 % [−8.8 ; +2.3] | +0.70 | +0.71 | 16.7 % | 147 |
| cash / buy & hold | 0 / −0.152 | 0 / +0.3 % | 0 / +1 | 0 / 1 | 0 / 12.2 % | 0 |

- **Ce qui fonctionne** : le biais directionnel persistant disparaît (+0.04 contre +0.70) et ne suit
  plus la tendance de la fenêtre d'entraînement (corrélation +0.14 contre +0.93 pour `p4_turn10`) ;
  le drawdown est presque divisé par deux.
- **Ce qui ne fonctionne pas** : aucun gain de rendement significatif ; aucune configuration
  n'atteint le score du cash ; test de symétrie négatif (rejoué sur le mois miroir, un modèle garde
  son exposition : corrélation +0.95) → les biais deviennent aléatoires et centrés, sans timing.
  `w6` et `w7` sont indiscernables (w7 ne diffère qu'à partir de l'épisode 20 : placebo).

**Objet soumis (ensemble des 10 seeds, moyenne des Q)** : +1.3 %/mois sur les folds de sélection
(estimation optimiste : mêmes folds que le choix) mais **−9.7 %/mois sur les folds secondaires**
(σ 8.2 %, DD 14.9 %), pire que la moyenne de ses seeds (−0.7 %), que le cash et que le buy & hold
(+5.3 %). L'ensemble réduit la dispersion entre folds par rapport à un modèle seul (4.6 % contre
8.2 % en sélection, 8.2 % contre 13.7 % en secondaire) mais son rendement n'est pas stable d'une
période à l'autre (`results/walkforward/*_ensemble.csv`).

**Validation secondaire** (4 folds 2021-2022, jamais utilisés pour choisir ;
`results/walkforward/secondary_report.md`) : H1 « exposition nette plus faible que la baseline »
**confirmée** (+0.62, IC [+0.16 ; +1.03]) ; H2 pente, H3 score, H4 R > 0, H5 R > buy & hold **non
confirmées** (w6 −0.7 %/mois contre +5.3 % pour le buy & hold ; drawdown 14 % contre 25-27 % pour
les références).

![Dépendance au régime](results/walkforward/figures/selection_regime_dependence.png)

### Test (évalué une seule fois, après décision figée)

`eval/evaluation_results.csv` (ensemble `w6_expcost`) : rendement moyen **+1.985 %** sur 10 épisodes
(−1.90 % à +4.39 % selon la position initiale tirée), marché **+21.12 %**, excès −19.135 %.

| Sur le test (rejeu, position initiale 0) | baseline | w6_expcost (finale) | buy & hold |
|---|---|---|---|
| Moyenne des 10 seeds | +12.2 % ± 19.8 | +6.3 % ± 11.8 | +21.1 % |
| Ensemble des 10 seeds | −18.3 % (DD 28.1 %) | +2.3 % (DD 7.5 %) | — (DD 7.7 %) |

**L'amélioration n'est pas validée sur le test** : la finale sous-performe la baseline en moyenne
sur les seeds (écart −5.9 points, IC [−19.8 ; +7.1]). Le gain par rapport à la v1 (+1.985 % contre
−9.85 %) est **non probant** (déclaré tel avant l'évaluation, E20) : la v2 neutralise l'exposition
alors que la v1 était short dans un mois haussier. Détails par seed, par régime journalier, sur la
hausse du 19-21 août et contributions long/short : [`eval/robustness_analysis.md`](eval/robustness_analysis.md).

![Capital sur le test (v2)](results/walkforward/figures/test_equity_v2.png)

## Hypothèses, limites et honnêteté méthodologique

- **Le test a influencé le sujet de la v2** (biais directionnel découvert après le test v1). Cette
  influence est bornée par : mécanismes symétriques, règles écrites avant les résultats (E18, E20),
  décision figée versionnée, folds secondaires vierges, évaluation unique du test, soumission v2
  quel que soit son résultat. Le rendement test v2 n'est pas un estimateur vierge.
- **Bruit** : dispersion entre seeds de 7-12 points de log-rendement mensuel, supérieure aux écarts
  entre configurations ; e* n'est pas identifiable (score plat à ±0.02) ; IC bootstrap sur des folds
  dont les fenêtres d'entraînement se chevauchent (8 mois sur 12) : intervalles optimistes.
- **Pas de signal de timing démontré** par un DQN sur ces features horaires ; le seul effet robuste
  est la réduction du biais directionnel et du risque.
- **Rotation instable** : 78 trades/mois en sélection, 144 sur les folds secondaires.
- **Couverture des régimes** : un seul fold de sélection (2026-07, −62 % sur l'entraînement) a une
  fenêtre d'entraînement comparable au déploiement ; aucun des 14 folds ne reproduit la transition
  « année baissière → mois à +19 % » du test.
- **IC des folds secondaires grossiers** : 4 folds seulement (35 multi-ensembles de folds distincts
  au bootstrap) ; pour H2, 22 tirages sur 2 000 ont une pente indéfinie et sont exclus (comptés dans
  `secondary_hypotheses.csv`). La figure des scores n'a pas de bande d'incertitude : les IC sont
  dans `selection_score_uncertainty.csv`.
- **Asymétries résiduelles** : l'alternance réel/miroir fait que les checkpoints e = 5, 15, 25
  suivent un épisode réel et e = 10, 20, 30 un épisode miroir ; seul le short paie l'intérêt
  d'emprunt avec les positions symétriques ; le réseau pourrait distinguer la série miroir (mèches,
  volume), ce qui affaiblirait l'augmentation.
- **Reproductibilité sans ré-entraînement partielle** : seuls les poids de l'ensemble soumis sont
  versionnés (`models/final/`) ; les diagnostics par fold (ensembles, symétrie) et la robustesse
  test des références exigent de ré-entraîner (~2 h 30, commandes ci-dessus).
- **Exécution** au prix de clôture sans slippage (modèle de TradingEnv) ; historique 2020-2023 :
  25 heures de pannes Binance comblées par des bougies plates (liste versionnée).
