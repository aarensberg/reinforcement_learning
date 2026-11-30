"""Registre des expériences : chaque entrée est une configuration nommée et justifiée dans LOG.md.

Les expériences dérivent les unes des autres par un seul changement à la fois (ablation
cumulative) afin d'attribuer chaque écart de performance à une modification précise.
"""

from __future__ import annotations

from dataclasses import replace

from .config import AgentConfig, ExperimentConfig, TrainConfig


def derive(base: ExperimentConfig, name: str, description: str, agent: dict | None = None, train: dict | None = None, **changes) -> ExperimentConfig:
    """Copie `base` en modifiant les champs donnés (y compris ceux de l'agent et du train)."""
    return replace(
        base,
        name=name,
        description=description,
        agent=replace(base.agent, **(agent or {})),
        train=replace(base.train, **(train or {})),
        **changes,
    )


BASELINE = ExperimentConfig(
    name="baseline",
    description=(
        "DQN du TD3 (MLP 64x64, MSE, Adam 1e-4, gamma 0.99, buffer 50k, cible tous les 250 "
        "updates) ; features brutes du notebook ; positions [-1, 0, 0.5, 1, 2] ; récompense "
        "log-rendement par défaut ; épisodes sur toute la période d'entraînement."
    ),
    agent=AgentConfig(),
    train=TrainConfig(episodes=30),
)

# --- Phase 1 : échelle des entrées et des cibles (diagnostic E05 du LOG) -------------------
NORM = derive(BASELINE, "norm", "Baseline + z-score des features (stats du train).", normalize=True)
RSCALE = derive(BASELINE, "rscale", "Baseline + récompense x100 (log-rendement en %).", agent={"reward_scale": 100.0})
NORM_RSCALE = derive(NORM, "norm_rscale", "z-score + récompense x100.", agent={"reward_scale": 100.0})

# --- Phase 2 : un changement à la fois à partir de norm_rscale (diagnostic E07 du LOG) -----
P2 = NORM_RSCALE
DDQN = derive(P2, "p2_ddqn", "norm_rscale + Double DQN (surestimation des Q).", agent={"double_dqn": True})
HUBER = derive(P2, "p2_huber", "norm_rscale + perte de Huber (robustesse aux rendements extrêmes).", agent={"loss": "huber"})
EXTENDED = derive(P2, "p2_extended", "norm_rscale + features étendues (tendance, volatilité, RSI, heure).", feature_set="extended")
GAMMA = derive(P2, "p2_gamma90", "norm_rscale + gamma 0.9 (horizon plus court, cibles moins bruitées).", agent={"gamma": 0.9})
NOLEV = derive(P2, "p2_nolev", "norm_rscale + positions [-1, 0, 1] (sans levier ni demi-position).", positions=(-1, 0, 1))

# --- Phase 3 : généralisation et rotation (diagnostic E10 : surapprentissage, ~600 trades) --
HIST3Y = derive(
    P2, "p3_hist3y",
    "norm_rscale + 3 ans d'historique (plus de régimes) ; 10 épisodes et epsilon_decay 0.6 "
    "pour un nombre de transitions comparable (~248k vs 219k).",
    history_years=3, agent={"epsilon_decay": 0.6}, train={"episodes": 10},
)
TURNOVER = derive(
    P2, "p3_turnover",
    "norm_rscale + pénalité de rotation 0.05 % par unité de position échangée (5x les frais).",
    train={"turnover_penalty": 0.0005},
)
SMALL_L2 = derive(
    P2, "p3_small_l2", "norm_rscale + MLP 32x32 + AdamW weight decay 0.01 (capacité réduite).",
    agent={"hidden_sizes": (32, 32), "weight_decay": 0.01},
)

# --- Phase 4 : autour du meilleur changement (pénalité de rotation, LOG E11) ---------------
TURN_LOW = derive(TURNOVER, "p4_turn02", "p3_turnover avec pénalité 0.02 % (2x les frais).", train={"turnover_penalty": 0.0002})
TURN_HIGH = derive(TURNOVER, "p4_turn10", "p3_turnover avec pénalité 0.10 % (10x les frais).", train={"turnover_penalty": 0.001})
TURN_NOLEV = derive(TURNOVER, "p4_turn_nolev", "p3_turnover + positions [-1, 0, 1] (drawdown réduit en phase 2).", positions=(-1, 0, 1))
TURN_DDQN = derive(TURNOVER, "p4_turn_ddqn", "p3_turnover + Double DQN.", agent={"double_dqn": True})

# --- Phase 5 : prolonger la tendance pénalité -> validation et combiner (LOG E12) ----------
TURN_HIGHER = derive(TURN_HIGH, "p5_turn20", "p4_turn10 avec pénalité 0.20 % (20x les frais).", train={"turnover_penalty": 0.002})
TURN_HIGH_DDQN = derive(TURN_HIGH, "p5_turn10_ddqn", "p4_turn10 + Double DQN.", agent={"double_dqn": True})

# --- Protocole walk-forward (LOG E18) : mécanismes symétriques contre le biais directionnel ---
SYMMETRIC_POSITIONS = (-1, -0.5, 0, 0.5, 1)
W2 = derive(TURN_HIGH, "w2_mirror", "p4_turn10 + augmentation miroir (série réelle / série inversée P0²/P).",
            mirror_augment=True)
W3 = derive(TURN_HIGH, "w3_sympos", "p4_turn10 + positions symétriques [-1, -0.5, 0, 0.5, 1].",
            positions=SYMMETRIC_POSITIONS)
W4 = derive(TURN_HIGH, "w4_mirror_sympos", "p4_turn10 + miroir + positions symétriques.",
            mirror_augment=True, positions=SYMMETRIC_POSITIONS)
W5 = derive(W4, "w5_ddqn", "w4 + Double DQN.", agent={"double_dqn": True})
W6 = derive(W4, "w6_expcost", "w4 + coût d'exposition 0.001 %/h x |position|.", train={"exposure_penalty": 1e-5})
W7 = derive(W4, "w7_explore", "w4 + exploration plancher epsilon_min = 0.05.", agent={"epsilon_min": 0.05})
WF_SCREEN = ["baseline", "p4_turn10", "w2_mirror", "w3_sympos", "w4_mirror_sympos", "w5_ddqn", "w6_expcost",
             "w7_explore"]

_ALL = [
    BASELINE, NORM, RSCALE, NORM_RSCALE, DDQN, HUBER, EXTENDED, GAMMA, NOLEV, HIST3Y, TURNOVER, SMALL_L2,
    TURN_LOW, TURN_HIGH, TURN_NOLEV, TURN_DDQN, TURN_HIGHER, TURN_HIGH_DDQN, W2, W3, W4, W5, W6, W7,
]
EXPERIMENTS: dict[str, ExperimentConfig] = {cfg.name: cfg for cfg in _ALL}


def get_experiment(name: str) -> ExperimentConfig:
    if name not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment {name!r}; available: {sorted(EXPERIMENTS)}")
    # Copie profonde pour que les surcharges en ligne de commande ne modifient pas le registre.
    return ExperimentConfig.from_dict(EXPERIMENTS[name].to_dict())
