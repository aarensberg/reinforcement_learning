# Journal de bord du projet

Entrées chronologiques. Chaque entrée : date, décision/constat, alternatives, justification,
fichiers, commandes, résultat observé.

---

## 2026-11-29 — E01 : Lecture des consignes et cadrage

- **Constat** : sources lues — `PROJECT_INSTRUCTIONS.md`, cellule 2 (index 1) et cellules de code de
  `Project_Instruction.ipynb`, `README.md` (vide), `pyproject.toml`, `.gitignore`, `.python-version`,
  arborescence `course_materials/` (Sessions 1-7 : Q-learning, DQN/DDQN, REINFORCE, A2C, PPO,
  Offline RL, RLHF).
- **Exigences extraites (à respecter strictement)** :
  1. Implémenter 1 ou 2 algorithmes DRL du cours, entraîner un agent baseline, justifier le choix.
  2. Analyser les résultats initiaux (comportement d'entraînement, performance).
  3. Optimiser à partir des observations (hyperparamètres, architecture, features, récompense,
     procédure) ; comparer à la baseline ; expliquer succès et échecs.
  4. Livrables : code (scripts/notebooks : algorithme, entraînement, expériences, évaluation) et
     `evaluation_results.csv` produit par la fonction `evaluate_agent` fournie ; présentation ≤ 10 min.
  5. Environnement : Gym Trading Env (`gym-trading-env==0.3.5`), BTC/USDT 1h Binance.
  6. Période d'évaluation fixe : 2026-08-17 00:00 UTC → 2026-09-17 00:00 UTC (exclusif).
     Entraînement uniquement sur données antérieures, sans chevauchement.
  7. L'agent expose `choose_action_eval(state)` appelé par `evaluate_agent`.
  8. Données : téléchargement via l'API publique Binance, 7 jours de warm-up avant l'entraînement,
     validation de chaque bougie horaire, cache daté ; features causales.
  9. Paramètres d'environnement : `trading_fees=0.01/100`, `borrow_interest_rate=0.0003/100`,
     `POSITIONS=[-1, 0, 0.5, 1, 2]` (modifiable), récompense par défaut log-rendement (modifiable).
- **Décision** : Python 3.12 (le notebook impose « Use Python 3.12 » et des versions épinglées,
  dont `numpy==2.2.6` qui n'a pas de roue pour 3.14). Les consignes priment sur `.python-version`
  (3.14) et `requires-python>=3.14` générés par `uv init` → passage à 3.12 sans réinitialiser.
- **Alternatives** : garder 3.14 et relâcher les versions épinglées (rejeté : écart aux consignes).
- **Commandes** : `uv --version` (0.13.7), `uv python list` (3.12.16 disponible),
  `curl https://data-api.binance.vision/api/v3/klines?...` (API accessible, données d'août 2026
  disponibles), CPU Apple M2 Pro, 10 cœurs.

## 2026-11-29 — E02 : Environnement uv et dépendances

- **Décision** : `.python-version` → 3.12, `requires-python = ">=3.12,<3.13"`, dépendances épinglées du
  notebook (`gym-trading-env==0.3.5`, `gymnasium==1.2.1`, `numpy==2.2.6`, `pandas==2.3.3`,
  `matplotlib==3.10.7`, `certifi==2025.10.5`, `pyecharts==2.0.9`) + `torch` (réseaux du cours, TD2-TD6
  en PyTorch). Dev : `pytest`, `ruff`.
- **Alternatives** : Stable-Baselines3 (rejeté : le projet note l'implémentation de l'algorithme ;
  on implémente DQN soi-même comme au TD3) ; TensorFlow (rejeté : cours en PyTorch).
- **Commandes** : `uv add "gym-trading-env==0.3.5" ... torch` ; `uv add --dev pytest ruff`.
- **Résultat** : installation OK (torch 2.15.0, CPU arm64).
- **Fichiers** : `pyproject.toml`, `uv.lock`, `.python-version`.

## 2026-11-29 — E03 : Lecture du code de gym-trading-env et pièges identifiés

- **Constats** (source `gym_trading_env/environments.py`) :
  1. `import gym_trading_env` exécute `warnings.filterwarnings("error")` : tout avertissement
     (pandas, torch) devient une exception dans le processus. → `env.py` restaure les filtres.
  2. `reset()` tire la position initiale (`initial_position='random'`) et le point de départ des
     épisodes courts avec le générateur **global** `np.random` → seeds via `np.random.seed`.
  3. L'observation renvoyée est une **vue** sur `self._obs_array`, dont les 2 features dynamiques
     (dernière position, position réelle) sont réécrites aux épisodes suivants. Stocker la référence
     dans le replay buffer (comme `deque.append(state)` dans le TD3) corromprait les transitions.
     → `ReplayBuffer` NumPy qui copie (test `test_replay_buffer_copies_observations`).
  4. L'action au pas t est exécutée au prix de clôture de la bougie t et récompensée par
     `log(V_{t+1}/V_t)` : les features de la bougie t (déjà close) sont causales.
  5. `gym.make("TradingEnv")` ne pose aucun wrapper (`disable_env_checker`, `order_enforce=False`) :
     `env.get_metrics()` de `evaluate_agent` fonctionne directement. ~11 µs/pas.
- **Commande** : test fumée `gym.make(...)` sur données synthétiques (2000 pas aléatoires).

## 2026-11-29 — E04 : Choix de l'algorithme et du protocole

- **Algorithme** : DQN (Session 2, TD3) avec replay buffer et réseau cible ; variante Double DQN
  (bonus du TD3) testée comme amélioration.
- **Justification** : espace d'actions **discret** (indices de positions) → méthode fondée sur la
  valeur naturelle ; off-policy + replay = efficacité en échantillons sur un historique fixe
  (~7 300 h d'entraînement rejouées) ; la récompense est dense (log-rendement horaire).
  Alternatives : REINFORCE (variance trop forte sur des épisodes de 7 300 pas, retour bruité),
  A2C/PPO (on-policy, moins efficaces en échantillons sur un historique unique ; possibles mais
  un seul algorithme bien analysé est préférable dans le budget).
- **Découpage temporel** (aucune fuite) :
  - entraînement 2025-08-17 → 2026-06-17 (7 296 h ; 1 an avant le test comme dans le notebook,
    moins la validation) ;
  - validation 2026-06-17 → 2026-08-17 (1 464 h) : sélection des checkpoints et des configurations ;
  - test 2026-08-17 → 2026-09-17 (744 h, imposé) : **utilisé uniquement à la fin**, après le choix
    de la configuration finale. Aucune décision ne s'appuie sur le test.
  - Features calculées sur la série complète (fenêtres causales ≤ 168 h, warm-up de 7 jours) ;
    normalisation éventuelle ajustée sur le train seul.
- **Protocole** : 5 seeds par configuration (0-4) ; validation gloutonne après chaque épisode avec
  position initiale 0 (déterministe) ; le checkpoint au meilleur rendement de validation est
  conservé (`best.pt`). Métriques : rendement du checkpoint retenu (biaisé à la hausse par la
  sélection) et `val_tail_return` = moyenne des rendements de validation des 10 derniers épisodes
  (stabilité de la politique, non biaisée par la sélection).
- **Budget** : 30 épisodes complets (~219k transitions, 1 mise à jour/transition) ; ~70 s par run
  sur 1 thread CPU, 5 à 10 runs en parallèle (processus `spawn`, `torch.set_num_threads(1)`).
- **Adaptation du cours** : décroissance d'epsilon multiplicative par épisode comme au TD3, mais
  0.85 au lieu de 0.99 car 30 épisodes très longs (0.99^30 = 0.74 laisserait 74 % d'exploration).
- **Fichiers** : `src/reinforcement_learning/{config,data,features,env,agent,train,evaluation,experiments,cli}.py`.
- **Commandes** : `uv run reinforcement-learning data` → 9 672 bougies validées ;
  train 7 296 / validation 1 464 / test 744, aucune heure manquante. Test fumée 2 épisodes OK.
- **Erreur corrigée** : `action_space.n` est un `np.int64` non sérialisable en JSON → cast `int`.

## 2026-11-29 — E05 : Baseline (DQN du TD3, features du notebook)

- **Commande** : `uv run reinforcement-learning train baseline` (5 seeds, ~70 s/run).
- **Résultats (validation, moyenne ± écart-type sur 5 seeds)** :
  checkpoint retenu +10.8 % ± 4.6 ; `val_tail_return` **−5.7 % ± 3.7** ; Sharpe 1.71 ;
  références validation : buy & hold −4.3 %, short constant +4.3 %, cash 0 %, aléatoire −18.2 %.
- **Analyse** :
  1. Perte ~1e-5 et Q moyen ≈ 0.19 → 0.08 alors que les récompenses sont de l'ordre de ±0.005 :
     les valeurs Q sont dominées par le biais d'initialisation, les écarts entre actions (seuls
     utiles) sont minuscules → apprentissage très lent du classement des actions.
  2. Entrées mal conditionnées : `feature_open/high/low` ≈ 1.000 ± 0.003, `feature_close` ~1e-3,
     tandis que les features de position valent −1 à 2 → le réseau voit surtout sa position.
  3. Politique instable : rendement de validation qui oscille de ±10 % d'un épisode à l'autre,
     répartition des positions qui change radicalement ; 300-500 trades sur 1 464 h.
  4. Les meilleurs checkpoints sont souvent précoces (épisodes 1, 4, 5) : la sélection capture du
     bruit, d'où l'intérêt de `val_tail_return`.
- **Hypothèses d'amélioration** : (a) normaliser les entrées (z-score train) ; (b) mettre la
  récompense à l'échelle (×100 = log-rendement en %) pour que le signal domine le biais des Q.

## 2026-11-29 — E06 : Phase 1 — échelle des entrées et des cibles

- **Expériences** (une modification à la fois, 5 seeds) : `norm`, `rscale`, `norm_rscale`.
- **Commande** : `uv run reinforcement-learning train norm rscale norm_rscale --jobs 10` puis
  `uv run reinforcement-learning report baseline norm rscale norm_rscale`.
- **Résultats validation** (checkpoint retenu / tail 10 derniers épisodes / trades) :

  | exp. | checkpoint | tail | Sharpe | trades |
  |---|---|---|---|---|
  | baseline | +10.8 % ± 4.6 | −5.7 % ± 3.7 | 1.71 | 392 |
  | norm | +19.2 % ± 8.7 | −11.8 % ± 6.0 | 2.25 | 695 |
  | rscale | +12.2 % ± 6.0 | −1.2 % ± 1.3 | 1.96 | 65 |
  | norm_rscale | **+26.6 % ± 11.7** | **+4.3 % ± 9.9** | 3.14 | 636 |

- **Interprétation** : la normalisation seule rend la politique plus réactive (plus de trades) mais
  pas meilleure en fin d'entraînement ; l'échelle de récompense seule stabilise (65 trades) ; les
  deux ensemble donnent la meilleure validation sur les deux critères → **retenu** comme nouvelle
  référence (`norm_rscale`). Écart-type élevé : différences à confirmer.

## 2026-11-29 — E07 : Phase 2 — variantes à partir de norm_rscale

- **Expériences** : `p2_ddqn` (Double DQN), `p2_huber` (perte de Huber), `p2_extended` (17 features :
  rendements 6/24/72/168 h, volatilité 24/168 h, écart aux moyennes mobiles, RSI 14, position dans
  le range 24 h, heure sin/cos), `p2_gamma90` (γ = 0.9), `p2_nolev` (positions [−1, 0, 1]).
- **Erreur rencontrée** : `EOFError: Ran out of input` dans 2 runs sur 25 — `load_market_data`
  réécrivait le cache pickle à chaque lecture pendant que d'autres processus le lisaient.
  **Correction** : lecture seule si le cache existe, écriture atomique (`os.replace`) après
  téléchargement. Runs manquants relancés (`--seeds 3` / `--seeds 2`).
- **Résultats validation** :

  | exp. | checkpoint | tail | Sharpe | max DD | trades |
  |---|---|---|---|---|---|
  | norm_rscale | +26.6 % ± 11.7 | +4.3 % ± 9.9 | 3.14 | −13.0 % | 636 |
  | p2_ddqn | +29.5 % ± 11.0 | −1.9 % ± 5.2 | 3.31 | −12.3 % | 609 |
  | p2_huber | +23.2 % ± 9.9 | −3.4 % ± 7.2 | 2.86 | −14.3 % | 673 |
  | p2_extended | +27.2 % ± 20.6 | +4.6 % ± 20.9 | 2.89 | −13.2 % | 628 |
  | p2_gamma90 | +29.1 % ± 8.3 | −0.9 % ± 9.9 | 3.30 | −11.9 % | 707 |
  | p2_nolev | +20.0 % ± 7.7 | +1.7 % ± 8.3 | 3.30 | **−7.6 %** | 582 |

- **Interprétation** : aucune variante ne se détache au-delà du bruit inter-seeds (erreur standard
  ≈ 4-5 points). DDQN et γ=0.9 améliorent légèrement le checkpoint retenu mais pas la stabilité ;
  Huber n'apporte rien (les rendements ×100 sont déjà d'ordre 1) ; les features étendues doublent la
  variance ; sans levier, le drawdown est presque divisé par deux pour un Sharpe identique.

## 2026-11-29 — E08 : Diagnostic du surapprentissage et de la rotation

- **Constat** (historiques d'entraînement, moyenne des seeds) : avec ε ≈ 0.01, le rendement
  d'entraînement atteint ×114 (`norm_rscale`, épisode 30), ×162 (`p2_ddqn`), ×1 425
  (`p2_extended`) alors que le marché fait −44 % sur la même période et que la validation reste
  proche de 0. L'agent **mémorise** la période d'entraînement (30 passages sur les mêmes 7 296 h) ;
  plus de features = plus de mémorisation. Les politiques tradent ~600 fois en 1 464 h ; l'agent
  aléatoire (1 174 trades) perd 14 points face au marché en frais → la rotation coûte cher.
- **Hypothèses (phase 3)** : (a) plus de données / de régimes de marché (3 ans d'historique) ;
  (b) pénalité de rotation dans la récompense d'apprentissage ; (c) capacité réduite + weight decay.
- **Erreur rencontrée** : timeout de lecture SSL lors du téléchargement de 3 ans de données →
  ajout de 5 tentatives avec backoff exponentiel (`_fetch_json`). Relance OK : 27 216 bougies
  validées (train 3 ans = 24 840 h).

## 2026-11-29 — E09 : Tests et lint

- **Fichiers** : `tests/conftest.py` (marché synthétique sur la plage exacte, sans réseau),
  `tests/test_data.py`, `test_features.py` (formules du notebook, causalité en modifiant le futur,
  scaler ajusté sur le train), `test_env.py` (paramètres imposés, dimensions obs/actions, durée des
  épisodes, filtres d'avertissements), `test_agent.py` (buffer, seeds, glouton, epsilon, cibles DQN
  vs Double DQN calculées à la main, synchronisation de la cible, sauvegarde), `test_train_eval.py`
  (reproductibilité bit à bit d'un entraînement, CSV de soumission, buy & hold = marché,
  `evaluate_agent` identique à la cellule du notebook).
- **Erreurs corrigées** : deux attentes de test fausses (17 features et non 16 ; comparaison
  flottante de `0.0003/100`) — corrigées dans les tests, pas dans le code.
- **Ruff** : 176 erreurs initiales dont la majorité dans `course_materials/` et le notebook de
  consignes (non modifiables) → `extend-exclude` ; `line-length = 120` ; `evaluate_agent` (copie
  conforme) exemptée de E501/RUF059 ; autres corrections dans le code.
- **Commandes** : `uv run pytest` → 35 passed ; `uv run ruff check .` → All checks passed.

## 2026-11-29 — E10 : Règle de sélection finale (fixée avant de voir la phase 3)

- **Décision** : la configuration finale est celle dont la moyenne sur 5 seeds de
  `val_tail_return` est la plus élevée ; à moins d'une erreur standard d'écart, on préfère la
  configuration au plus faible drawdown de validation puis la plus simple. L'agent soumis est le
  seed de cette configuration dont le checkpoint a le meilleur rendement de validation.
  Le test n'est évalué qu'**après** ce choix, pour toutes les configurations (rapport
  `--with-test`), uniquement à des fins de comparaison a posteriori avec la baseline.
- **Justification** : le rendement du meilleur checkpoint est un maximum sur 30 évaluations
  bruitées (biais de sélection) ; la moyenne de fin d'entraînement mesure si l'apprentissage
  converge vers de bonnes politiques de façon reproductible.

## 2026-11-29 — E11 : Phase 3 — généralisation et rotation

- **Expériences** (à partir de `norm_rscale`, 5 seeds) : `p3_hist3y` (3 ans d'historique,
  10 épisodes, ε-decay 0.6 → ~248k transitions, budget comparable), `p3_turnover` (pénalité
  0.05 % × |Δposition| retranchée à la récompense d'apprentissage uniquement), `p3_small_l2`
  (MLP 32×32 + AdamW weight decay 0.01).
- **Ajouts de code** : `TrainConfig.turnover_penalty` + `shaped_reward` (train.py),
  `AgentConfig.weight_decay` (AdamW).
- **Commande** : `uv run reinforcement-learning train p3_hist3y p3_turnover p3_small_l2 --jobs 10`.
- **Résultats validation** :

  | exp. | checkpoint | tail | Sharpe | max DD | trades | rendement train final |
  |---|---|---|---|---|---|---|
  | norm_rscale | +26.6 % ± 11.7 | +4.3 % ± 9.9 | 3.14 | −13.0 % | 636 | ×114 |
  | p3_hist3y | +3.4 % ± 13.8 | **−16.9 % ± 2.2** | 0.14 | −19.5 % | 555 | ×816 |
  | p3_turnover | **+37.7 % ± 7.8** | +4.8 % ± 13.2 | **4.59** | −10.2 % | **179** | ×68 |
  | p3_small_l2 | +20.3 % ± 7.8 | −1.1 % ± 5.1 | 2.57 | −9.7 % | 532 | ×19 |

- **Interprétation** :
  - **Pénalité de rotation : succès.** Trades ÷3.5, meilleur checkpoint +11 points, Sharpe
    +1.45, drawdown réduit ; le tail moyen est inchangé (variance toujours forte).
  - **3 ans d'historique : échec net, expliqué.** Rendements BTC : 2023-08→2024-08 +108 %,
    2024-08→2025-08 +98 %, 2025-08→2026-06 −45 %, validation −1.8 % (clôtures). Entraîné
    majoritairement sur un marché haussier, l'agent passe 45 % du temps à levier 2 en validation
    (contre 15 % pour `norm_rscale`) → pertes. Plus de données n'aide pas si le régime diffère :
    la non-stationnarité domine.
  - **Capacité réduite + L2 : demi-succès.** La mémorisation chute (×19 au lieu de ×114) et le
    drawdown baisse, mais la validation ne s'améliore pas → le surapprentissage n'est pas la seule
    limite : le signal prédictif des features horaires est faible.
- **Constat de biais** : les meilleures politiques sont surtout **courtes** en validation
  (`p3_turnover` : 80 % du temps à −1), biais appris sur une année d'entraînement baissière
  (−45 %). Une partie du gain de validation vient de ce biais directionnel (short constant :
  +4.3 %) ; c'est un risque si le régime change sur le test. Limite documentée, non corrigeable
  sans regarder le test.
- **Phase 4** : intensité de la pénalité (0.02 %, 0.10 %) et combinaisons avec positions sans levier
  (drawdown réduit en phase 2) et Double DQN.

## 2026-11-29 — E12 : Phase 4 — autour de la pénalité de rotation

- **Expériences** (5 seeds) : `p4_turn02` (0.02 %), `p4_turn10` (0.10 %), `p4_turn_nolev`
  (0.05 % + positions [−1, 0, 1]), `p4_turn_ddqn` (0.05 % + Double DQN).
- **Commande** : `uv run reinforcement-learning train p4_turn02 p4_turn10 p4_turn_nolev p4_turn_ddqn --jobs 10`.
- **Résultats validation** :

  | exp. | checkpoint | tail | Sharpe | max DD | trades | temps à −1 |
  |---|---|---|---|---|---|---|
  | p3_turnover (0.05 %) | +37.7 % ± 7.8 | +4.8 % ± 13.2 | 4.59 | −10.2 % | 179 | 80 % |
  | p4_turn02 (0.02 %) | +28.9 % ± 6.8 | +0.4 % ± 4.2 | 3.29 | −12.0 % | 322 | 51 % |
  | p4_turn10 (0.10 %) | +30.0 % ± 4.9 | **+10.0 % ± 3.5** | 4.19 | −9.0 % | 68 | 90 % |
  | p4_turn_nolev | +25.7 % ± 6.2 | +3.6 % ± 5.2 | 4.39 | −8.3 % | 127 | 67 % |
  | p4_turn_ddqn | +32.1 % ± 10.7 | +7.6 % ± 7.2 | 4.29 | **−7.7 %** | 221 | 75 % |

- **Interprétation** : relation monotone pénalité → tail (0.02 % : +0.4 ; 0.05 % : +4.8 ;
  0.10 % : +10.0) et pénalité → dispersion entre seeds réduite (σ 3.5 au lieu de 13.2). DDQN
  réduit le drawdown et améliore le tail par rapport à 0.05 % seul (+7.6 vs +4.8) : la
  surestimation des Q (maximisation sur des cibles bruitées) a un effet mesurable une fois la
  rotation maîtrisée. Supprimer le levier réduit le drawdown mais aussi le rendement.
- **Suite (phase 5)** : prolonger la tendance (0.20 %), combiner 0.10 % + DDQN, et **confirmer**
  le meilleur candidat (`p4_turn10`) et la baseline sur 5 seeds supplémentaires (5-9) pour
  limiter le risque de sélection sur bruit (comparaisons multiples sur la validation).

## 2026-11-29 — E13 : Phase 5, confirmation multi-seeds et choix final (avant tout accès au test)

- **Expériences** : `p5_turn20` (pénalité 0.20 %), `p5_turn10_ddqn` (0.10 % + Double DQN) ;
  seeds de confirmation 5-9 pour `baseline`, `p4_turn10` et `p5_turn10_ddqn`.
- **Commandes** : `uv run reinforcement-learning train p5_turn20 p5_turn10_ddqn --jobs 10` ;
  `uv run reinforcement-learning train p4_turn10 baseline --seeds 5 6 7 8 9 --jobs 10` ;
  `uv run reinforcement-learning train p5_turn10_ddqn --seeds 5 6 7 8 9 --jobs 5`.
- **Résultats validation** :

  | exp. | seeds | checkpoint | tail | Sharpe | max DD | trades |
  |---|---|---|---|---|---|---|
  | baseline | 10 | +10.1 % ± 6.8 | −7.2 % ± 4.0 | 1.58 | −10.0 % | 217 |
  | p4_turn10 | 10 | +34.7 % ± 8.6 | +11.7 % ± 4.8 | 4.67 | **−7.9 %** | 85 |
  | p5_turn10_ddqn | 10 | +36.1 % ± 8.1 | **+13.3 % ± 7.3** | 4.66 | −8.6 % | 76 |
  | p5_turn20 | 5 | +27.9 % ± 5.8 | +11.3 % ± 8.9 | 3.65 | −9.8 % | 22 |

- **Confirmation** : `p4_turn10` sur les seeds 5-9 seuls : tail +13.5 % (vs +10.0 % sur 0-4) → le
  gain n'était pas un artefact des 5 premiers seeds. Baseline seeds 5-9 : −8.6 % (vs −5.7 %).
- **Saturation** : 0.20 % ne fait pas mieux que 0.10 % (22 trades, l'agent devient trop inerte) ;
  la relation pénalité → validation atteint un plateau entre 0.10 % et 0.20 %.
- **Application de la règle E10** : meilleur tail = `p5_turn10_ddqn` (+13.3 %) mais l'écart avec
  `p4_turn10` (1.5 point) est inférieur à l'erreur standard du meneur (7.3/√10 = 2.3) → départage
  par le drawdown de validation (−7.9 % < −8.6 %) puis la simplicité → **configuration finale :
  `p4_turn10`** (DQN, features du notebook normalisées, récompense ×100, pénalité de rotation
  0.10 %, positions [−1, 0, 0.5, 1, 2]). Seed retenu = meilleur checkpoint de validation
  (seed 7, +47.5 % en validation, épisode 22).
- **Le test n'a encore été utilisé par aucune commande** (`report` sans `--with-test`).

## 2026-11-29 — E14 : Évaluation officielle sur le test (après le choix final)

- **Commande** : `uv run reinforcement-learning final p4_turn10` → `evaluate_agent` (fonction du
  notebook, 10 épisodes, `render=True`, position initiale aléatoire, `np.random.seed(0)`) sur
  l'environnement de test aux paramètres imposés. Modèle copié dans `models/final/`.
- **Résultat** (`eval/evaluation_results.csv`) : rendement du portefeuille −9.4 % à −10.6 % selon
  la position initiale tirée (moyenne **−9.85 %**), marché **+21.12 %**, excès moyen **−30.97 %**,
  743 pas par épisode. Courbe gloutonne (position initiale 0) : agent final −9.4 %, baseline
  retenue par le même protocole (seed 5) −15.3 %, buy & hold +21.1 % (`results/figures/equity_test.png`).
- **Pas de modification de la soumission après lecture du test** : choisir une autre
  configuration au vu du test serait une fuite d'information (sélection sur l'ensemble d'évaluation).

## 2026-11-29 — E15 : Analyse a posteriori (test sur toutes les configurations)

- **Commande** : `uv run reinforcement-learning report --with-test` → `results/summary_with_test.csv`,
  `results/runs_with_test.csv`, `results/benchmarks_with_test.csv`, `results/figures/comparison_with_test.png`.
- **Résultats test** (moyenne des seeds, checkpoint retenu en validation) : baseline −6.8 % ± 14.3
  (10 seeds) ; `norm_rscale` −2.3 % ; `p3_turnover` −15.5 % ; `p4_turn10` −10.7 % ± 7.3
  (10 seeds) ; `p5_turn10_ddqn` −15.1 % ; meilleures moyennes : `norm` +8.7 %, `p3_small_l2`
  +4.7 %, `p2_ddqn` +2.3 %. Références test : buy & hold +21.1 %, levier 2 constant +42.2 %,
  short constant −21.1 %, aléatoire +8.7 % (moyenne de 10).
- **Constats** :
  1. Le test est un **retournement haussier** (+21 % en un mois, la clôture passe de 64 488 à 78 338 USDT (+21.5 %) entre le 19 et le
     21 août 23h) après une année d'entraînement baissière (−45 %) et une validation légèrement
     baissière (−4.3 %). Les agents qui passent 80-90 % du temps à −1 perdent ce que gagne le marché.
  2. Corrélation entre runs (n = 105) du rendement de validation et du rendement de test : −0.20
     (−0.33 pour le tail de validation). Les « améliorations » de validation ont surtout renforcé
     un **biais directionnel** appris sur le régime d'entraînement, que la validation (même
     régime) récompensait et ne pouvait pas détecter.
  3. La pénalité de rotation reste efficace sur ce qu'elle cible : 61 trades sur le test pour
     `p4_turn10` contre 341 pour `norm_rscale` ; drawdown test comparable (−18 %).
  4. Ce qui a marché sur le test (normalisation seule, réseau réduit + L2, DDQN) correspond à des
     politiques moins engagées à la vente ; aucune configuration ne bat le buy & hold.
- **Ce qui aurait pu être détecté sans le test** : la répartition des positions (E11 l'avait signalé)
  et l'échec de `p3_hist3y` (biais inverse appris sur 2 ans haussiers) montraient déjà que l'agent
  apprend surtout la tendance du régime d'entraînement.
- **Améliorations proposées (non mises en œuvre, car leur sélection ne pourrait plus être faite sans
  biais maintenant que le test est connu)** : validation *walk-forward* sur plusieurs fenêtres de
  régimes différents (ex. une fenêtre haussière 2024 + la fenêtre récente) ; augmentation de
  données par symétrie (séries de prix inversées pour neutraliser la tendance) ; récompense en
  excès du marché ou pénalisée en exposition nette moyenne ; ré-entraînement sur train +
  validation avant le test.

## 2026-11-29 — E16 : Livrables, vérifications finales et commit

- **Livrables** : code (`src/reinforcement_learning/`, CLI `reinforcement-learning`), tests (`tests/`),
  `eval/evaluation_results.csv` + `eval/final_summary.json`, modèle final `models/final/`
  (poids 23 Ko, config, scaler, historique), synthèses `results/*.csv`, historiques et configs de
  chaque run `results/<exp>/seed_<n>/`, figures `results/figures/`, `README.md`,
  `PRESENTATION.md` (trame de la présentation de 10 min), ce journal.
- **Vérification de reproductibilité** : rechargement de `models/final/best.pt` + `scaler.json`
  selon la procédure du README → `evaluate_agent` redonne exactement −9.849 % de rendement moyen.
- **Commandes** : `uv run pytest` → 35 passed, code 0 ; `uv run ruff check .` → All checks passed,
  code 0.
- **Versionnement** : non versionnés (`.gitignore`) : `data/` (cache Binance re-téléchargeable),
  `results/**/*.pt` (210 checkpoints intermédiaires, ~5 Mo), `eval/render_logs/` (pickles de rendu,
  régénérés par `final`), `course_materials/` (23 Mo de supports de l'enseignant, non modifiés).
  Le `.gitignore` global de l'utilisateur exclut `/docs/` → support de présentation placé à la
  racine (`PRESENTATION.md`).
- **Limites connues** : voir E15 et la section « Hypothèses, limites et pistes » du README.

## 2026-11-30 — E17 : Analyse de robustesse a posteriori (aucune sélection, agent final inchangé)

- **Objectif** : quantifier sur le test, sans rien choisir ni modifier, le comportement de la
  baseline, de l'agent final et du buy & hold, et vérifier l'absence de fuite dans la normalisation.
- **Définition de la baseline** : configuration `baseline` (DQN du TD3 : MLP 64×64, MSE, Adam 1e-4,
  γ 0.99, batch 64, buffer 50k, cible toutes les 250 mises à jour, ε ×0.85/épisode jusqu'à 0.01 ;
  5 features brutes du notebook sans normalisation ; positions [−1, 0, 0.5, 1, 2] ; récompense
  log-rendement brute ; 30 épisodes), 10 seeds, checkpoint au meilleur rendement de validation.
  Baseline de référence pour la comparaison 1 contre 1 : seed 5 (même règle que l'agent soumis).
  Agent final : `p4_turn10` (10 seeds), agent soumis : seed 7.
- **Fichiers** : `src/reinforcement_learning/robustness.py` (nouveau), commande CLI `robustness`,
  `tests/test_robustness.py` (5 tests : décomposition additive long/short/flat, partition par
  régime, fenêtre buy & hold, IC bootstrap, causalité de la normalisation sur données synthétiques),
  sorties `eval/robustness_analysis.md`, `eval/robustness_metrics.csv`, `eval/robustness_regimes.csv`,
  `eval/robustness_rally.csv`, `eval/robustness_normalization_audit.json`.
- **Commandes** : `uv run reinforcement-learning robustness` (10 s) ; `uv run pytest` → 40 passed ;
  `uv run ruff check .` → All checks passed.
- **Erreurs corrigées dans l'analyse elle-même** : (1) le contrôle « scaler sauvegardé vs ré-estimé
  sur le train » ré-estimait sur des features déjà normalisées (écart artificiel de 1.01) → ré-estimation
  sur les features brutes, écart 0 ; (2) seeds affichés en flottants. 11 avertissements Ruff corrigés.
- **Résultats test (moyenne ± écart-type sur 10 seeds, [IC 95 % bootstrap])** :

  | | Baseline | Agent final p4_turn10 | Agent soumis (seed 7) | Buy & hold |
  |---|---|---|---|---|
  | Rendement | −6.8 ± 14.3 % [−14.7 ; +2.1] | −10.7 ± 7.3 % [−14.8 ; −6.2] | −9.4 % | +21.1 % |
  | Sharpe | −1.6 ± 4.2 | −3.0 ± 2.2 | −2.48 | 5.41 |
  | Drawdown max | −17.7 ± 9.3 % | −18.0 ± 6.2 % | −16.1 % | −7.7 % |
  | Exposition nette | −0.4 ± 0.6 | −0.7 ± 0.1 | −0.69 | +1.00 |
  | Temps long / short / flat | 25 / 66 / 10 % | 10 / 80 / 10 % | 7 / 83 / 10 % | 100 / 0 / 0 % |
  | Trades | 102 ± 225 | 61 ± 20 | 61 | 0 |
  | PnL/trade | −2.3 ± 8.4 $ | −2.2 ± 1.7 $ | −1.5 $ | n/a |
  | Contribution short (log) | −13.8 ± 8.6 % | −15.5 ± 4.7 % | −17.1 % | 0 |
  | Contribution long (log) | +5.8 ± 6.3 % | +4.0 ± 4.0 % | +7.4 % | +19.2 % |

  Écart final − baseline : **−4.0 points** (IC 95 % [−13.5 ; +5.2], t de Welch −0.78).
  **L'amélioration n'est pas validée sur le test** : la configuration finale sous-performe la
  baseline en moyenne sur les seeds. La comparaison favorable seed 7 (−9.4 %) vs seed 5 (−15.3 %)
  rapportée en E14 repose sur un tirage par configuration et ne constitue pas une validation.
- **Distinction des causes** :
  1. **Absence de généralisation** — rejouée sur sa propre période d'entraînement, la politique
     finale fait +1 374 % ± 1 916 % (marché −44 %), contre +34.7 % en validation et −10.7 % sur le
     test ; la baseline fait +7.3 % sur le train. L'agent final a mémorisé la période
     d'entraînement : l'écart train → validation → test est la signature d'un surapprentissage,
     indépendamment du sens du marché.
  2. **Biais positionnel** — les 10 seeds de l'agent final sont à découvert 61 à 90 % du temps
     sur le test (exposition nette −0.46 à −0.82) ; la baseline est bimodale (7 seeds à ≥ 54 %
     short, seeds 6 et 8 long/flat à +18.9 % et +12.3 %). La pénalité de rotation et la sélection
     sur validation ont **homogénéisé** le biais vendeur (écart-type d'exposition 0.1 contre 0.6) :
     la variance baisse mais le biais commun reste. La contribution des shorts (−15.5 % log) explique
     plus que la totalité de la perte (−11.6 % log) ; les longs rapportent +4.0 %.
  3. **Sensibilité au régime** — sur les 9 jours haussiers du test (marché +32.6 % log) : agent
     final −19.8 ± 9.3 %, baseline −13.9 ± 21.7 % ; sur les 7 jours baissiers (marché −15.2 %) :
     agent final +9.2 ± 3.6 %, baseline +5.6 ± 10.2 % ; jours de range : ≈ 0. L'agent capte les
     baisses et subit les hausses : sa performance est celle d'une exposition courte, pas d'une
     capacité de timing. Hausse du 19 au 21 août (72 h, marché +19.1 % log) : agent final
     −7.8 ± 8.5 %, dont −13.4 % dus aux shorts et +5.6 % aux longs (16 trades en moyenne : il se
     retourne mais trop tard) ; ces 3 jours concentrent 67 % de sa perte totale. Agent soumis :
     −8.0 % (shorts −15.5 %, longs +7.6 %).
  4. **Limites de la validation** — une seule fenêtre de 2 mois (−4.3 %), de même sens que
     l'entraînement (−44 %), récompense mécaniquement le biais vendeur (short constant +4.3 %) ;
     le checkpoint retenu est un maximum sur 30 évaluations (biais de sélection) ; 18 configurations
     comparées sur la même fenêtre ; corrélation validation/test négative sur 105 runs (−0.20).
     La validation mesurait la cohérence avec le régime d'entraînement, pas la généralisation.
- **Audit de la normalisation** (`eval/robustness_normalization_audit.json`) : scaler estimé sur
  7 296 h (2025-08-17 → 2026-06-17 exclus) ; écart 0 avec un scaler estimé sans aucune donnée
  postérieure au 2026-06-17 ; écart 0 du scaler et des features antérieures au test quand l'OHLCV du
  test est multiplié par 1.5 ; pour les 744 heures du test, features normalisées recalculées avec
  les seules données disponibles jusqu'à l'heure t identiques à celles de l'évaluation (écart 0).
  **Aucune information future n'entre dans la normalisation ni dans les features du test.**
- **Conséquence** : la soumission reste inchangée (pas de sélection sur le test). Le README et
  `PRESENTATION.md` sont corrigés pour présenter l'optimisation comme validée **en validation
  uniquement** et non confirmée sur le test.

## 2026-11-30 — E18 : Pré-enregistrement du protocole de généralisation (walk-forward), avant tout run

- **Point de départ (E17)** : mémorisation de l'entraînement, biais short systématique, validation
  unique de 2 mois baissière. **Mise en garde** : cette nouvelle étape est motivée par l'analyse
  a posteriori du test (E15/E17) ; le test a donc déjà influencé *le choix du sujet de travail*.
  Pour que cette influence ne se transforme pas en ajustement au test : (1) tous les mécanismes
  ajoutés sont **symétriques** (aucun ne favorise le long) ; (2) la sélection repose sur une règle
  écrite ici avant tout résultat, appliquée sans dérogation ; (3) le test n'est évalué qu'une fois,
  après le choix final ; (4) une validation temporelle secondaire, jamais utilisée pour décider,
  sert de contrôle. Le rendement test qui en résultera ne sera **pas** un estimateur vierge.
- **Données** : historique étendu 2020-03-10 → 2026-09-17 (`load_extended_history`). Binance a
  25 heures manquantes avant 2023-08 (pannes de bourse, max 4 h consécutives). Elles sont comblées
  par des bougies plates (prix précédent, volume 0) uniquement dans une copie distincte, avec la
  liste des heures comblées (`data/*-filled.gaps.json`) ; refus si un trou dépasse 6 h ou se
  situe après 2026-06-17. Téléchargement brut conservé tel quel (`*-raw.pkl`). Validation stricte
  inchangée pour la validation et le test du protocole principal.
- **Folds (règle fixe, non choisie sur les résultats)** : mois de validation d'un mois calendaire
  (≈ longueur du test), ancrés sur le dernier mois complet avant le test (2026-07-17) puis tous
  les 4 mois en arrière ; entraînement = les 12 mois précédant chaque mois de validation
  (comme le notebook : 1 an) ; features causales, normalisation ajustée sur la fenêtre
  d'entraînement du fold uniquement.
  - **Folds de sélection (10)** : 2023-07-17, 2023-11-17, 2024-03-17, 2024-07-17, 2024-11-17,
    2025-03-17, 2025-07-17, 2025-11-17, 2026-03-17, 2026-07-17. Log-rendement du marché sur ces
    mois : −5.0, +15.1, −2.2, −10.7, +15.5, +1.2, −1.3, −8.1, −0.2, −1.6 % ; sur les 12 mois
    d'entraînement : de −62 % à +96 % (régimes haussiers, baissiers et neutres couverts).
  - **Folds secondaires (4, jamais utilisés pour décider)** : 2021-03-17, 2021-07-17, 2021-11-17,
    2022-03-17 — mois de validation et fenêtres d'entraînement strictement antérieurs à toutes
    les données des folds de sélection (début 2022-07-10), évalués une seule fois après le choix.
- **Score pré-enregistré** (par configuration c et nombre d'épisodes e ∈ {5, 10, 15, 20, 25, 30}),
  sur les log-rendements mensuels R de validation des folds de sélection (politique gloutonne,
  position initiale 0), moyennés par fold sur les seeds :
  `S = moyenne_f(R) − 0.5·σ_f(R) − 0.25·moyenne_f(σ_seeds(R)) − 0.5·DDmax_moyen − 0.05·|exposition nette moyenne|`,
  configuration inéligible si plus de 150 trades par mois en moyenne. σ_f = instabilité entre
  régimes, σ_seeds = instabilité entre seeds, DDmax = drawdown maximal, |exposition nette moyenne|
  sur tous les folds = biais directionnel **persistant** (un agent long en hausse et short en
  baisse n'est pas pénalisé ; un agent toujours short l'est). Les poids sont un jugement a priori ;
  la stabilité du classement sous d'autres poids sera rapportée mais ne modifiera pas le choix.
- **Sélection** : e*(c) = argmax_e S(c, e) (nombre d'épisodes fixé par walk-forward, plus de choix
  de checkpoint sur une fenêtre unique) ; configuration finale = argmax_c S(c, e*(c)).
  Criblage sur 3 seeds ; les 2 meilleures configurations éligibles, la baseline et l'ancienne
  configuration finale (`p4_turn10`) sont ensuite portées à 10 seeds et la règle est réappliquée
  sur 10 seeds pour le choix définitif.
- **Agent final** : configuration retenue ré-entraînée e* épisodes sur les 12 mois précédant le
  test (2025-08-17 → 2026-08-17) pour 10 seeds ; l'agent soumis est l'**ensemble** des 10 seeds
  (moyenne des Q-valeurs) → plus aucune sélection de seed ni de checkpoint sur une fenêtre bruitée.
  Les performances de l'ensemble sont aussi estimées sur les folds avant le test.
- **Mécanismes candidats (tous symétriques, criblage)** :
  W0 `baseline` ; W1 `p4_turn10` (ancienne finale) ; W2 W1 + augmentation miroir (chaque épisode
  alterne la série réelle et la série inversée P' = P0²/P : rendements opposés, mêmes volumes ;
  l'agent ne peut plus apprendre une direction inconditionnelle) ; W3 W1 + positions symétriques
  [−1, −0.5, 0, 0.5, 1] (le jeu imposé par défaut a deux positions longues à levier pour une seule
  courte) ; W4 W1 + miroir + positions symétriques ; W5 W4 + Double DQN ; W6 W4 + coût
  d'exposition 0.001 %/h × |position| (rend l'action neutre attractive en l'absence de signal ;
  ≈ 0.7 %/mois pour une exposition pleine) ; W7 W4 + exploration plancher ε_min = 0.05.
- **Évaluation renforcée prévue** : ≥ 10 seeds pour les finalistes, IC bootstrap, buy & hold,
  short et cash constants par fold, exposition nette/brute, temps long/short/flat, trades, PnL par
  trade, drawdown, rendement conditionnel au régime du fold, dépendance au régime (pente du
  rendement de l'agent sur le rendement du marché, par fold), contributions long/short.

## 2026-11-30 — E19 : Criblage walk-forward (3 seeds × 10 folds de sélection × 8 configurations)

- **Commande** : `uv run reinforcement-learning wf-train baseline p4_turn10 w2_mirror w3_sympos w4_mirror_sympos w5_ddqn w6_expcost w7_explore --role selection --seeds 0 1 2 --jobs 10`
  (240 runs, ~70-100 s chacun, ~40 min) puis `uv run reinforcement-learning wf-report <mêmes configurations>`.
- **Vérification préalable** : la refactorisation de la boucle (`fit_agent`) reproduit à l'identique
  2 épisodes d'un run existant (`p4_turn10` seed 3, écart max 0.0 sur l'historique).
- **Résultats** (instantané conservé dans `results/walkforward/screening_3seeds/`, log-rendements
  mensuels moyens sur les 10 mois de validation, à e*) :

  | config | e* | S | R moyen | σ folds | σ seeds | DD max | expo. nette | pente / marché | trades/mois |
  |---|---|---|---|---|---|---|---|---|---|
  | w6_expcost | 25 | **−0.068** | +1.5 % | 3.5 % | 7.8 % | 8.6 % | −0.05 | +0.25 | 76 |
  | w7_explore | 20 | −0.079 | +0.8 % | 2.9 % | 8.8 % | 9.5 % | −0.07 | +0.05 | 75 |
  | w4_mirror_sympos | 30 | −0.080 | +0.6 % | 4.7 % | 5.7 % | 9.2 % | +0.04 | +0.26 | 86 |
  | w5_ddqn | 10 | −0.080 | +1.6 % | 5.0 % | 7.8 % | 9.8 % | +0.06 | −0.11 | 74 |
  | w3_sympos | 30 | −0.091 | +2.5 % | 7.9 % | 8.6 % | 10.2 % | +0.07 | +0.48 | 131 |
  | p4_turn10 | 30 | −0.159 | +3.7 % | 11.6 % | 11.2 % | 16.9 % | **+0.53** | **+1.07** | 111 |
  | w2_mirror | 25 | −0.162 | −0.5 % | 7.0 % | 11.6 % | 15.1 % | +0.37 | +0.60 | 54 |
  | baseline | 30 | −0.229 | −1.3 % | 12.3 % | 12.6 % | 16.6 % | **+0.79** | **+1.25** | 148 |

  Références sur les mêmes mois : buy & hold +0.3 % (DD 12.2 %), short −1.0 %, cash 0.
- **Constats** :
  1. Sur des fenêtres d'entraînement majoritairement haussières (7 sur 10), la baseline et
     `p4_turn10` apprennent un biais **long** (exposition nette +0.79 / +0.53, pente du rendement
     sur le marché 1.25 / 1.07 : ce sont des expositions directionnelles amplifiées). Le biais short
     de E17 n'était donc pas une propriété du DQN mais **le reflet du régime d'entraînement**,
     ce qui confirme la sensibilité au régime de manière indépendante du test.
  2. Le miroir seul (`w2`) réduit la pente (0.60) mais pas le biais (+0.37) ; les positions
     symétriques seules (`w3`) la réduisent à 0.48 avec 131 trades/mois. Leur combinaison (`w4`)
     ramène l'exposition nette à +0.04 et la pente à 0.26 ; le coût d'exposition (`w6`) augmente
     le temps à plat (25 %) et le rendement moyen ; l'exploration plancher (`w7`) donne la pente la
     plus faible (0.05). DDQN (`w5`) : pente −0.11, score équivalent à w4.
  3. Le rendement brut le plus élevé (`p4_turn10`, +3.7 %) est obtenu avec la plus forte
     dépendance au régime et le plus fort drawdown : sans pénalités, il serait premier
     (sensibilité « sans pénalité »). Avec le score pré-enregistré et 3 des 4 variantes de poids,
     `w6_expcost` est premier.
  4. L'instabilité entre seeds (σ seeds 6-13 %) domine l'instabilité entre régimes pour les
     variantes symétriques : l'effet des mécanismes est net sur l'exposition, faible sur le rendement
     (IC 95 % de R moyen pour w6 : [−0.6 % ; +3.5 %]).
- **Décision (règle E18)** : les deux meilleures éligibles, `w6_expcost` et `w7_explore`, ainsi que
  `baseline` et `p4_turn10`, passent à 10 seeds (seeds 3-9 ajoutés) ; la règle sera réappliquée.
- **Correctif de figures** : le graphe de dépendance au régime traçait les 4 premières
  configurations de la liste (et non les références + meilleures) et la légende du graphe des scores
  masquait les courbes → corrigés (`wf_report.py`) ; l'instantané de criblage garde les figures d'origine.

## 2026-11-30 — E20 : Relecture indépendante n°1 et compléments pré-enregistrés (avant lecture des résultats à 10 seeds)

- **Relecture** : agent indépendant (expert RL/trading, lecture seule). Verdict : aucune fuite ni
  défaut d'implémentation (DQN/DDQN, terminaison, buffer, scaler par fold, scaler de déploiement,
  folds secondaires antérieurs aux données de sélection vérifiés) ; 2 points bloquants, 9 majeurs,
  6 mineurs. Liste complète et suites données ci-dessous et dans E21.
- **Rectifications de E18/E19 (honnêteté)** :
  - Horodatage : le commit de pré-enregistrement (82677b6, 01:12:19) est postérieur d'une minute aux
    premiers checkpoints du criblage (01:11:07) mais antérieur au premier résultat de validation écrit
    (01:12:53). « Avant tout run » doit se lire « avant tout résultat ».
  - Constats de E19 trop forts : (a) « le biais short de E17 reflète le régime » vaut pour
    `p4_turn10` (corrélation exposition nette / tendance de la fenêtre d'entraînement r = +0.91) mais
    pas pour la baseline (r = +0.27) : longue dans 9 folds sur 10, même après une année à −62 % —
    l'asymétrie du jeu de positions (3 actions longues pour 1 courte) est une explication probable ;
    (b) « l'exploration plancher donne la pente la plus faible » : `w7` ne diffère de `w4` qu'à
    partir de l'épisode 20 (ε = 0.85^19 = 0.046 < 0.05) ; aux épisodes 5-15 les résultats sont
    identiques, et l'écart à l'épisode 20 (|ΔR| moyen 7.9 points) est du même ordre que la
    dispersion entre seeds : **w7 vs w4 est un placebo qui mesure le plancher de bruit** ;
    (c) l'effet du coût d'exposition sur le temps à plat est faible (+2-3 points à épisode égal).
  - La sélection ne distingue pas les configurations au-delà du bruit : en rééchantillonnant les
    folds, `w6` n'est premier que 42 % du temps ; les écarts appariés de R moyen (w6 − w4, w6 −
    baseline, w6 − buy & hold) ont des IC 95 % contenant 0 ; **la stratégie cash (S = 0) a un score
    supérieur à toutes les configurations** (meilleure −0.068). Le vrai résultat positif de la v2 est
    la réduction de l'exposition directionnelle, pas un gain de rendement.
  - Le candidat DDQN (`w5`) fait partie des mécanismes notés « ayant marché sur le test » en E15 ;
    il n'est pas finaliste, mais ce lien aurait dû être signalé en E18.
- **Compléments pré-enregistrés (règles fixées avant de lire les résultats à 10 seeds)** :
  1. **Re-sélection** limitée aux 4 configurations portées à 10 seeds (`w6_expcost`, `w7_explore`,
     `baseline`, `p4_turn10`) ; le code refuse de comparer des configurations n'ayant pas exactement
     10 seeds. La décision (configuration, e*, nombre de seeds, commit) est figée dans
     `results/walkforward/final_decision.json`, versionné ; l'agent final est lu dans ce fichier.
  2. **Configurations de référence** : si une configuration n'a aucun e éligible (> 150 trades/mois
     à tous les e), elle est exclue de la sélection ; pour les comparaisons, elle est déployée avec
     30 épisodes (protocole v1). Une erreur est levée au lieu de renvoyer silencieusement e = 5.
  3. **Folds secondaires** (2021-03 … 2022-03, jamais utilisés pour décider), évalués pour la
     configuration finale, la baseline et `p4_turn10` (10 seeds, à leur e figé) et pour l'ensemble
     final. Hypothèses (H) testées sur ces folds, résultat rapporté qu'il soit favorable ou non :
     H1 |exposition nette moyenne| finale < baseline ; H2 |pente du rendement sur le marché| finale
     < baseline ; H3 S(finale) > S(baseline) ; H4 R moyen de la finale > 0 (cash) ; H5 R moyen de la
     finale > buy & hold. Chaque H est déclarée « confirmée » si l'inégalité tient sur les moyennes
     **et** si l'IC 95 % bootstrap de l'écart (folds × seeds) exclut 0 ; sinon « non confirmée ».
  4. **Ensemble** : l'objet soumis (moyenne des Q des 10 seeds) est évalué sur les folds de
     sélection et secondaires avec les mêmes métriques avant toute évaluation sur le test.
  5. **Règle de soumission** : le CSV v2 (ensemble final) **remplace** le CSV v1 quel que soit le
     résultat sur le test ; la v1 est archivée (`eval/v1/`, `models/v1_final/`) et n'est pas
     re-soumise même si elle fait mieux sur le test.
  6. **Lecture du test** : toute comparaison v1 / v2 sur le test est déclarée **non probante** : les
     mécanismes v2 ramènent l'exposition vers 0 ; sachant que le test monte (+19 % log) et que la v1
     avait −0.7 d'exposition, une neutralisation « améliore » mécaniquement la v2 sans aucune
     capacité de timing. Les folds secondaires sont le seul contrôle vierge.
  7. **Diagnostics ajoutés (aucune décision)** : IC bootstrap du score S (folds × seeds) et
     probabilité d'être premier ; régression de l'exposition nette par fold sur la tendance de la
     fenêtre d'entraînement ; test de symétrie : rejouer chaque checkpoint sur le mois de validation
     **miroir** (sans ré-entraînement) — une politique symétrique devrait inverser son exposition.

## 2026-11-30 — E21 : Corrections issues de la relecture n°1 (code, archivage v1, tests)

- **Bloquant 1 (écrasement de la v1)** : livrables v1 déplacés avec `git mv` dans `eval/v1/`
  (CSV soumis v1, `final_summary.json`, analyse de robustesse v1 et ses CSV/JSON) et
  `models/v1_final/` ; les commandes v1 (`final`, `robustness`) écrivent désormais dans ces dossiers
  (`V1_EVAL_DIR`, `V1_MODEL_DIR`). Vérification : `uv run reinforcement-learning robustness`
  régénère `eval/v1/robustness_analysis.md` à l'identique, hormis les chemins cités (3 lignes).
  `models/final/` et `eval/` (racine) sont réservés à la v2.
- **Majeur 4 (re-sélection non sécurisée)** : `select(scores, required_seeds)` lève une erreur si
  une configuration n'a pas exactement le nombre de seeds requis ; `freeze_decision` écrit
  `results/walkforward/final_decision.json` (configuration finale, nombres d'épisodes, éligibilité,
  seeds, commit) et refuse de l'écraser ; `final_name` et `chosen_episodes` lisent ce fichier.
- **Majeur 5 (baseline au bord de l'inéligibilité)** : configuration sans e éligible exclue de la
  sélection et figée à 30 épisodes pour les comparaisons (plus de e = 5 silencieux).
- **Majeur 6 (ensemble non évalué)** : `ensemble_fold_metrics` n'utilise que les runs terminés
  (`summary.json`) ; l'ensemble sera évalué sur les folds de sélection et secondaires avant le test.
- **Diagnostics ajoutés** (`wf_stats.py`) : bootstrap apparié folds × seeds du score (IC 95 %,
  probabilité d'être premier), hypothèses H1-H5 des folds secondaires, corrélation exposition
  nette / tendance de la fenêtre d'entraînement, test de symétrie sur le mois de validation miroir.
- **Mineurs** : reprise d'un run refusée si la configuration enregistrée diffère ; hash git dans
  chaque `summary.json` walk-forward ; exactement 10 seeds exigés au déploiement ; plus de « 10
  seeds » ni de nom de baseline codés en dur dans le rapport final ; cache de l'historique étendu
  revalidé à chaque lecture ; liste des 25 heures comblées versionnée
  (`results/walkforward/extended_history_filled_hours.json`) ; imports privés supprimés
  (`history`, `features_for`, `fmt_ci`, `fmt_pct` publics).
- **Erreur introduite puis corrigée** : en renommant `_pct` en `pct`, la fonction était masquée par
  une variable booléenne locale `pct` (TypeError) → renommée `fmt_pct`.
- **Tests ajoutés (55 au total)** : alternance réel/miroir et pénalité d'exposition dans `fit_agent` ;
  la validation ne consomme aucun aléa (checkpoint e de la sélection identique, poids égaux, à un
  entraînement sans validation : base de l'équivalence sélection → déploiement) ; `select` avec
  configuration inéligible et nombre de seeds ; décision figée non écrasable ; `EnsembleAgent.load` ;
  reprise refusée si configuration différente ; scaler de déploiement = fenêtre 2025-08-17 → 2026-08-17.
- **Commandes** : `uv run pytest` → 55 passed ; `uv run ruff check .` → All checks passed.

## 2026-11-30 — E22 : Re-sélection à 10 seeds et décision figée (aucun accès au test)

- **Commandes** : `uv run reinforcement-learning wf-train w6_expcost w7_explore baseline p4_turn10 --role selection --seeds 3 4 5 6 7 8 9 --jobs 10`
  (280 runs) puis `uv run reinforcement-learning wf-report w6_expcost w7_explore baseline p4_turn10 --role selection --require-seeds 10 --freeze --diagnostics --ensemble w6_expcost w7_explore baseline p4_turn10`.
  Note : ces runs ont démarré avant le commit 8c78556 (pas de hash git dans leur `summary.json`) ;
  le code d'entraînement n'a pas changé entre-temps (refactorisations sans effet, vérifiées par tests).
- **Décision figée** (`results/walkforward/final_decision.json`, fichier commité dans 05620c1 ; le
  JSON enregistre le HEAD du moment, 8c78556) : **`w6_expcost` à
  15 épisodes** ; références : `w7_explore` 20, `p4_turn10` 25, `baseline` 10 (éligible à 147
  trades/mois). Avec 10 seeds, e* de w6 passe de 25 (criblage, 3 seeds) à 15 : la courbe S(e) est
  plate à ±0.02 près, e* n'est pas un paramètre identifiable (voir `figures/selection_scores.png`).
- **Résultats (10 folds de sélection × 10 seeds, à e*)** :

  | config | S [IC 95 %] | P(1er) | R moyen/mois [IC] | expo. nette | pente/marché | corr. expo./tendance train | DD max | trades |
  |---|---|---|---|---|---|---|---|---|
  | w6_expcost | −0.079 [−0.120 ; −0.051] | 0.66 | +0.3 % [−1.3 ; +2.1] | +0.04 | +0.15 | +0.14 | 9.5 % | 78 |
  | w7_explore | −0.084 [−0.119 ; −0.060] | 0.34 | −0.1 % [−1.3 ; +1.2] | +0.01 | +0.07 | +0.32 | 9.9 % | 82 |
  | p4_turn10 | −0.191 [−0.273 ; −0.107] | 0 | +1.3 % [−4.6 ; +7.9] | +0.68 | +1.17 | +0.93 | 17.6 % | 97 |
  | baseline | −0.225 [−0.321 ; −0.130] | 0 | −3.3 % [−8.8 ; +2.3] | +0.70 | +0.71 | +0.47 | 16.7 % | 147 |
  | cash | 0 | — | 0 | 0 | 0 | — | 0 | 0 |
  | buy & hold | −0.152 | — | +0.3 % [−4.5 ; +5.7] | +1 | 1 | — | 12.2 % | 0 |

  Ensemble (moyenne des Q des 10 seeds) sur les mêmes folds : w6 R +1.3 % (σ folds 4.6 %, DD 6.7 %,
  expo. +0.10, 38 trades) ; w7 +2.5 % ; p4_turn10 +2.9 % (σ 10.5 %, expo. +0.52) ; baseline +0.6 %
  (σ 14.3 %, expo. +0.78). Estimations optimistes : mêmes folds que la sélection.
- **Interprétation (sans test)** :
  1. **Biais directionnel persistant : réduit.** Exposition nette moyenne +0.04 contre +0.70
     (baseline) ; l'exposition ne suit plus la tendance de la fenêtre d'entraînement (corr. +0.14
     contre +0.93 pour p4_turn10) ; pente du rendement sur le marché 0.15 contre 0.71-1.17.
  2. **Pas de capacité de timing démontrée.** Test de symétrie : rejoué sur le mois miroir, un
     modèle garde à peu près la même exposition (corr. réel/miroir +0.95 pour w6, +0.99 baseline) :
     l'exposition de chaque modèle est un biais propre à ce modèle (seed, fold), insensible à la
     direction des prix. Les mécanismes symétriques rendent ces biais **aléatoires et centrés** au
     lieu de systématiques ; l'ensemble les moyenne (dispersion entre folds 4.6 % pour l'ensemble
     contre 8.2 % en moyenne pour un modèle seul ; rectifié en E26, la comparaison initiale « 7.4 %
     par seed » mélangeait deux dispersions différentes).
  3. **Aucun gain de rendement significatif** : R moyen de w6 ≈ 0, IC contenant 0 ; aucune
     configuration n'atteint le score du cash (S = 0). Le résultat positif de la v2 porte sur le
     risque (drawdown 9.5 % contre 16.7 %, dépendance au régime) et non sur la performance.
  4. w6 et w7 sont indiscernables (w7 = w4 + ε plancher, placebo E20) ; la règle désigne w6.
- **Suite pré-enregistrée** : folds secondaires (w6, baseline, p4_turn10 ; 10 seeds) et hypothèses
  H1-H5, puis déploiement et évaluation officielle unique sur le test.

## 2026-11-30 — E23 : Validation temporelle secondaire (4 folds 2021-03 … 2022-03, hors sélection)

- **Commandes** : `uv run reinforcement-learning wf-train w6_expcost baseline p4_turn10 --role secondary --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 10`
  (120 runs) puis `uv run reinforcement-learning wf-report w6_expcost baseline p4_turn10 --role secondary --diagnostics --ensemble w6_expcost baseline p4_turn10`.
  Nombres d'épisodes lus dans la décision figée (w6 15, baseline 10, p4_turn10 25) ; ces folds n'ont
  servi à aucun choix. Marché sur les mois de validation : +8.2, +37.2, −22.6, −1.6 % (log) ;
  entraînement 2020-2022 (marché haussier de 2020-2021).
- **Hypothèses pré-enregistrées (E20)**, bootstrap apparié folds × seeds (2 000 tirages) :

  | hypothèse | estimation | IC 95 % | verdict |
  |---|---|---|---|
  | H1 \|expo. nette\| finale < baseline | +0.62 | [+0.16 ; +1.03] | **confirmée** |
  | H2 \|pente/marché\| finale < baseline | +0.67 | [−0.07 ; +1.09] | non confirmée |
  | H3 S(finale) > S(baseline) | +0.17 | [−0.05 ; +0.32] | non confirmée |
  | H4 R(finale) > 0 (cash) | −0.7 % | [−7.9 ; +5.5] | non confirmée |
  | H5 R(finale) > buy & hold | −6.0 % | [−28.6 ; +10.4] | non confirmée |

- **Métriques (10 seeds, moyenne des folds)** : w6 R −0.7 %/mois [−5.5 ; +4.0], expo. nette +0.15,
  pente 0.08, DD 14.4 %, **144 trades/mois** (78 sur les folds de sélection : la rotation n'est pas
  stable d'une période à l'autre ; elle dépasserait le seuil d'éligibilité de 150 sur 3 folds sur
  4) ; baseline −2.5 %, expo. +0.77, pente 0.74, DD 24.5 % ; p4_turn10 −8.4 %, expo. +0.85, DD
  27.0 % ; buy & hold +5.3 %, cash 0. Corrélation exposition / tendance d'entraînement : w6 −0.02,
  baseline −0.21, p4_turn10 +0.98. Symétrie : corrélation réel/miroir +0.95 (w6), comme en sélection.
- **Ensemble** : w6 −9.7 %/mois (σ 8.2 %, DD 14.9 %), plus mauvais que la moyenne de ses seeds ;
  sur le mois 2021-07 (+37 %), l'ensemble a +0.51 d'exposition nette mais perd 14.8 % (mauvais
  timing intra-mois). Ensembles baseline +7.4 % et p4_turn10 +9.0 % (expositions longues +0.90 /
  +0.84 dans un marché 2021 haussier) avec σ 24-27 %. L'ensemble réduit la dispersion entre folds
  par rapport à un modèle seul (8.2 % contre 13.7 %) mais ne crée pas de signal, et son rendement
  moyen est incohérent entre folds de sélection (+1.3 %) et secondaires (−9.7 %) (nuance E26).
- **Conclusion avant test** : sur données jamais utilisées pour choisir, la v2 tient sa promesse
  **sur le biais** (H1) et le risque (drawdown 14 % contre 25-27 %), pas sur la performance (H3-H5
  non confirmées ; rendement ≈ 0). Aucun signal de timing exploitable n'est démontré par un DQN
  sur ces features horaires. Le CSV v2 sera produit quel que soit le résultat du test (E20, règle 5).

## 2026-11-30 — E24 : Déploiement, évaluation officielle unique et robustesse sur le test (v2)

- **Commande** : `uv run reinforcement-learning wf-final --compare baseline p4_turn10` (une seule
  exécution) : ré-entraînement sur 2025-08-17 → 2026-08-17 de `w6_expcost` (15 épisodes),
  `baseline` (10) et `p4_turn10` (25), 10 seeds chacun (nombres lus dans la décision figée) ;
  ensemble final copié dans `models/final/` (10 poids, config, scaler, `selection.json`) ;
  `evaluate_agent` du notebook (10 épisodes, `render=True`, position initiale aléatoire,
  `np.random.seed(0)`) → `eval/evaluation_results.csv` ; analyse `eval/robustness_analysis.md`.
  Puis `wf-final --robustness-only` pour ajouter la figure `results/walkforward/figures/test_equity_v2.png`
  (même rejeu déterministe, chiffres inchangés).
- **Livrable v2** (`eval/evaluation_results.csv`) : rendement moyen **+1.985 %** (de −1.90 % à
  +4.39 % selon la position initiale tirée), marché +21.12 %, excès moyen −19.135 %. La dépendance à
  la position initiale (6 points d'écart) montre que la politique est très « collante » : la
  position courante (feature dynamique) pèse lourd dans la décision.
- **Robustesse test** (rejeu glouton, position initiale 0 ; moyenne ± écart-type sur 10 seeds) :
  baseline +12.2 ± 19.8 % (expo. nette +0.6, DD 17.1 %, 279 trades) ; p4_turn10 −13.1 ± 12.5 %
  (expo. −0.5) ; **w6_expcost +6.3 ± 11.8 %** (expo. +0.2, DD 8.6 %, 54 trades) ; ensembles :
  baseline −18.3 %, p4_turn10 −3.6 %, **w6 +2.3 %** (DD 7.5 %, expo. +0.09, 24 trades) ;
  buy & hold +21.1 % (DD 7.7 %). Écart w6 − baseline (seeds) : −5.9 points, IC 95 % [−19.8 ; +7.1].
- **Lecture (pré-enregistrée en E20, points 5-6)** :
  1. **L'amélioration n'est pas validée sur le test** : la configuration finale sous-performe la
     baseline v2 en moyenne sur les seeds (+6.3 % contre +12.2 %). La baseline v2, entraînée sur
     une année baissière, est pourtant longue (+0.6) : son biais suit des facteurs propres aux seeds
     (E22 : r = 0.47 seulement avec la tendance d'entraînement) et il s'est trouvé favorable sur ce
     mois haussier.
  2. Le gain de la v2 par rapport à la v1 sur le test (+1.985 % contre −9.85 % pour le CSV) est
     **non probant** : la v2 neutralise l'exposition (+0.09) et la v1 était short (−0.7) dans un
     mois à +19 % (log) ; aucune capacité de timing n'est démontrée (test de symétrie, E22-E23).
  3. Ce qui est cohérent entre sélection, secondaire et test : la v2 réduit le biais directionnel
     et le risque (drawdown de l'ensemble 7.5 % contre 28.1 % pour l'ensemble baseline), au prix
     d'un rendement proche de zéro ; aucune configuration ne bat le buy & hold.
- **Audit** : scaler de déploiement ajusté sur 2025-08-17 → 2026-08-17 uniquement ; prix du test ×1.5
  → scaler inchangé (écart 0) ; 744 heures du test recalculées avec les seules données passées
  (écart 0) ; features du test identiques à celles du pipeline v1 (écart 0).
- **Soumission** : conformément à E20 (règle 5), le CSV v2 remplace le CSV v1 (archivé dans
  `eval/v1/`), indépendamment de ce résultat.

## 2026-11-30 — E25 : Documentation v2 (README, PRESENTATION) et vérifications

- **Fichiers** : `README.md` réécrit (deux protocoles, commandes v2 complètes et ordonnées, procédure
  d'utilisation de l'ensemble dans le notebook, structure, méthode, résultats v1/v2/secondaire/test,
  limites) ; `PRESENTATION.md` réécrit (trame 10 min v1 → v2 → secondaire → test → conclusions).
- **Vérifications** : la procédure « notebook » du README (scaler du déploiement + positions
  symétriques + `EnsembleAgent`) redonne exactement le rendement moyen du CSV (0.01985) ;
  répartition des 10 mois de sélection : 2 haussiers, 3 baissiers, 5 neutres (seuil ±5 %, fichier
  `selection_per_fold.csv`) ; 670 runs v2 (240 + 280 + 120 + 30) ; 55 tests ; 24 configurations.
- **Erreur corrigée** : E24 indiquait un rendement moyen de +1.97 % et un excès de −19.15 % ; les
  valeurs exactes du CSV sont +1.985 % et −19.135 % (corrigé dans E24).
- **Commandes** : `uv run pytest` → 55 passed ; `uv run ruff check .` → All checks passed.

## 2026-11-30 — E26 : Relecture indépendante n°2 (évaluation finale complète) et corrections

- **Verdict du relecteur** : aucun défaut bloquant ; 17 points de la relecture n°1 vérifiés
  (14 corrigés, 3 partiels devenus mineurs) ; chronologie vérifiée sur git et horodatages :
  décision figée et résultats secondaires commités avant l'évaluation du test ; rejeu indépendant de
  l'évaluation officielle hors dépôt : rendement moyen 0.01985, écart max 1e-16 avec le CSV.
  Un point MAJOR (documentaire) et 10 points MINOR ; corrections ci-dessous.
- **N1 (majeur)** : le résultat de l'objet soumis sur les folds secondaires (ensemble w6 −9.7 %/mois,
  σ 8.2 %, DD 14.9 %, pire que la moyenne de ses seeds, le cash et le buy & hold) est ajouté au README
  et aux diapositives, avec le +1.3 % des folds de sélection (optimiste). Nuance ajoutée à E23 :
  l'ensemble réduit la dispersion entre folds par rapport à un modèle seul (8.2 % contre 13.7 % en
  secondaire ; 4.6 % contre 8.2 % en sélection) mais son rendement est instable.
- **N2** : pente de w6 sur le marché = 0.1548 → « 0.15 » (et non 0.16) dans README, diapositives, E22.
- **N3** : libellés du test de symétrie corrigés (code `wf_stats.py`, `wf_report.py`, rapports
  régénérés) : corrélation ≈ −1 = politique symétrique qui réagit à la direction ; ≈ +1 = exposition
  propre au modèle, insensible à la direction (cas observé).
- **N4** : les 10 rendus v1 sont déplacés de `eval/render_logs/` vers `eval/v1/render_logs/` (non
  versionnés) ; `eval/render_logs/` ne contient plus que les 10 rendus v2.
- **N5** : `PRESENTATION.md` converti en diapositives Marp (10 diapositives, 4 figures du dépôt).
- **N6** : figure des scores régénérée avec la mention « cash strategy: S = 0 » ; pas de bande
  d'incertitude (IC dans `selection_score_uncertainty.csv`, signalé dans le README).
- **N7** : tests ajoutés pour `wf_stats` (score_rows = score_table, bootstrap apparié, détection
  de H1) ; `hypotheses` compte les tirages valides (H2 : 1 978 / 2 000) ; README : IC des folds
  secondaires grossiers (35 multi-ensembles de folds distincts).
- **N8** : E22 précise que `final_decision.json` a été commité dans 05620c1 (le JSON enregistre le
  HEAD 8c78556) ; comparaison de dispersion rectifiée (voir N1).
- **N9** : formulation d'E20 : 45 des 280 runs à 10 seeds étaient terminés au moment du commit
  adf9495 mais aucun résultat n'avait été agrégé ni lu ; lire « avant agrégation des résultats ».
- **N10, N11, asymétries** : limites ajoutées au README (poids des folds non versionnés →
  diagnostics par fold à ré-entraîner ; un seul fold d'entraînement baissier comparable au
  déploiement, aucun fold ne reproduit la transition du test ; récence réel/miroir des checkpoints ;
  intérêt d'emprunt côté short ; réseau potentiellement capable de distinguer la série miroir).
- **Régénération** : `wf-report … --role selection --require-seeds 10 --diagnostics --ensemble …` et
  `wf-report … --role secondary --diagnostics --ensemble …` (sans `--freeze`) : `final_decision.json`,
  `selection_selection.csv`, ensembles, symétrie et valeurs des hypothèses inchangés (diff git vide) ;
  seuls les libellés, la colonne `n_valid_draws` et la figure des scores changent.
- **Commandes** : `uv run pytest` → 58 passed ; `uv run ruff check .` → All checks passed.

## 2026-11-30 — E27 : Relecture indépendante n°3 (confirmation finale)

- **Verdict du relecteur** : aucun défaut BLOCKING ni MAJOR ; N1-N11 tous corrigés (preuves :
  `git show 4872705 --stat`, `git diff 05620c1 HEAD` vide pour la décision, la sélection, les
  ensembles, la symétrie et l'incertitude du score ; aucun fichier de `eval/` ni `models/` modifié
  depuis 9123043 ; dispersions ensemble/modèle seul recalculées) ; conformité intégrale au sujet
  confirmée ; le test n'a servi à aucune décision (ordre décision 05620c1 → secondaire 18125a6 →
  test 9123043 inchangé).
- **3 points MINOR corrigés** :
  1. E26 annonçait « 5 figures » (4 en réalité, corrigé) et omettait que la régénération sans
     `--freeze` a retiré le bloc `decision` de `selection_report.json` ; sans conséquence :
     `results/walkforward/final_decision.json` (inchangé depuis 05620c1) fait foi.
  2. Durées des diapositives ramenées à 9.5 min (limite 10 min).
  3. Diapositive « Test » : le drawdown 7.5 % est attribué au rejeu de l'ensemble avec position
     initiale 0 (+2.3 %), distinct du CSV officiel (+1.985 %, positions initiales aléatoires).
- **État final** : `uv run pytest` → 58 passed ; `uv run ruff check .` → All checks passed ;
  arbre git propre après ce commit.

## 2026-12-02 — E28 : Présentation orale (deck HTML autonome, script, relecture n°4)

- **Décision** : remplacer le brouillon Marp `PRESENTATION.md` par un deck HTML autonome
  `presentation/presentation.html` (14 diapositives, ~9 min) et un script oral `presentation/script.md`.
  Fond blanc, peu de texte, figures produites depuis les fichiers de résultats ; animations limitées
  aux révélations commentées (boucle d'apprentissage du DQN, verdicts, test, construction du
  walk-forward, finale v2, seconde boucle). Récit : v1 → échec sur le test → v2 → bilan ; conclusion :
  l'expérimentateur est une seconde boucle d'apprentissage qui surapprend sa fenêtre de validation.
- **Alternatives** : garder Marp (pas d'étapes d'animation fines ni de panneau de script) ; un
  service de diapositives en ligne (écarté : le deck doit s'ouvrir hors ligne, avec des raccourcis
  précis ← → N F). HTML + JS vanilla, figures SVG matplotlib inlinées en data URI, script injecté en
  JSON : un seul fichier, aucune requête réseau (vérifié dans Chrome, contexte hors ligne).
- **Commandes** : `uv run python presentation/make_figures.py` (12 SVG dans `presentation/figures/`,
  lus depuis `results/` et `eval/` ; aucun entraînement, aucune évaluation relancée) puis
  `uv run python presentation/build_deck.py` (refuse un deck dont le nombre de diapositives diffère
  du script, ou qui contient une ressource externe).
- **Travail préparatoire conservé** : `presentation/travail/01_idees.md` (65 idées),
  `02_chronologie.md`, `03_decoupage.md`, `04_relecture.md` (rapport du relecteur indépendant n°4,
  tel quel), `05_correctifs.md` (suite donnée à chaque correctif).
- **Relecture n°4** (sous-agent sans accès à notre raisonnement) : 2 correctifs P1, 10 P2, 14 P3.
  Principaux : libellé faux « +11 355 % rejoué » (c'est le rendement de l'épisode d'entraînement 30
  de `norm_rscale`, pas un rejeu glouton) ; tableau du bilan mélangeant moyennes des seeds et
  ensembles (désormais tout en ensembles : drawdown folds vierges 14.9 % contre 24.2 %, rendement
  −9.7 % contre +7.4 %) ; « 80 % à découvert » (moyenne des 10 seeds) remplacé par 83 % (agent
  soumis) ; titre « dose-réponse » contredit par le point 0.02 % ; affirmation sur le biais long de la
  baseline déjà rectifiée en E20 ; durée orale trop longue (script ramené à ~1 020 mots).
- **Rectifications d'entrées antérieures (sans réécrire l'historique)** : le marché de la fenêtre
  d'entraînement v1 fait **−43.99 %** (`train_market_return`), et non −45 % (E11, E15,
  `PRESENTATION.md`) ; `p2_ddqn` fait **−1.849 %** en validation, soit −1.8 % et non −1.9 % (E07).
- **Résultat** : deck et script cohérents chiffre par chiffre avec les fichiers de résultats ;
  raccourcis ← → (étapes puis diapositives), N (panneau du script), F (plein écran), Home/End et
  ancre `#diapo.étape` testés ; aucun débordement à 1600×900 ; README pointe vers le deck.

## 2026-12-02 — E29 : Diapositives traduites en anglais, script oral conservé en français

- **Décision** : tout le texte visible du deck passe en anglais : titres, libellés, tableau, schémas, figures SVG et aide. Le script oral (`presentation/script.md`, panneau N) reste en français, à la demande.
- **Conventions** : typographie anglaise. Pas d'espace avant « % » (+21.12%), séparateur de milliers « , » (+11,355%), intervalles « 95% CI [−1.3, +2.1] », prix « $130k ». Les chiffres sont inchangés et sont tous relus depuis les mêmes fichiers.
- **Alternative écartée** : garder deux versions, française et anglaise, en parallèle. Cela doublerait la maintenance et le risque d'incohérence chiffrée. La version française reste disponible dans l'historique git (805e659).
- **Commandes** : `uv run python presentation/make_figures.py` puis `uv run python presentation/build_deck.py`.
- **Résultat** : le test Chrome hors ligne est inchangé (24 états, N, F, ancre, aucun débordement, aucune requête). Les titres du panneau N restent ceux du script, en français.

## 2026-12-02 — E30 : Répartition de l'oral entre les deux orateurs

- **Décision** : l'orateur A (Alessandro) présente les slides 1 à 7 : le cadre, le DQN et l'optimisation v1, jusqu'au choix figé. L'orateur B (Thomas) présente les slides 8 à 14 : le verdict du test, son diagnostic, la v2, le bilan et la conclusion. Il n'y a qu'un relais, avant « Le verdict du test ».
- **Équilibre** : A parle 245 s pour 481 mots (46 %), B parle 300 s pour 563 mots (54 %).
- **Justification** : le relais tombe sur le pivot du récit, entre ce que nous avons construit et ce que le test nous a appris. Aucune partie n'est coupée. B présente la v2 de bout en bout, et la conclusion en découle.
- **Alternatives écartées** :
  - Relais après la slide 9 : la v1 resterait entière chez A, mais l'écart serait de 59/41 (A 320 s, B 225 s).
  - Rendre la conclusion à A, qui avait posé la question : A 290 s contre B 255 s, mais 56 % des mots pour A, au prix d'un second relais juste avant la chute.
  - Alterner par partie (1-3, 4-9, 10-14) : A 320 s contre B 225 s (61 % des mots), donc des parts déséquilibrées et il y aurait plus de relais, sans gain logique.
- **Mise en œuvre** : `presentation/script.md` indique l'orateur de chaque slide, ce qui apparaît dans le panneau N. Il contient aussi la phrase de relais à la fin de la slide 7, et la présentation de B à la slide 1.
