"""Constantes imposées par les consignes et configurations d'expérience (dataclasses)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

# --- Fenêtre d'évaluation imposée (UTC, début inclus, fin exclue) -------------------------
EVAL_START = pd.Timestamp("2026-08-17", tz="UTC")
EVAL_END = pd.Timestamp("2026-09-17", tz="UTC")

# Début de la validation : les deux mois précédant la période de test.
# L'entraînement s'arrête strictement avant VAL_START, la validation strictement avant EVAL_START.
VAL_START = pd.Timestamp("2026-06-17", tz="UTC")

# Jours supplémentaires téléchargés avant l'entraînement pour le warm-up des features.
WARMUP_DAYS = 7

# --- Paramètres de l'environnement fixés par le notebook de consignes ----------------------
TRADING_FEES = 0.01 / 100  # 0.01 % par achat / vente
BORROW_INTEREST_RATE = 0.0003 / 100  # 0.0003 % par pas de temps (1 h)
DEFAULT_POSITIONS: tuple[float, ...] = (-1, 0, 0.5, 1, 2)
ENV_NAME = "BTCUSD"

# --- Arborescence du dépôt ----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
EVAL_DIR = PROJECT_ROOT / "eval"
MODELS_DIR = PROJECT_ROOT / "models"
# Livrables du protocole v1 (fenêtre de validation unique), archivés et reproductibles (E20-E21).
V1_EVAL_DIR = EVAL_DIR / "v1"
V1_MODEL_DIR = MODELS_DIR / "v1_final"


@dataclass
class AgentConfig:
    """Hyperparamètres de l'agent DQN (valeurs par défaut issues du TD3 du cours)."""

    lr: float = 1e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_size: int = 50_000
    target_update_freq: int = 250
    hidden_sizes: tuple[int, ...] = (64, 64)
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    # Décroissance multiplicative appliquée à la fin de chaque épisode (comme dans le cours).
    epsilon_decay: float = 0.85
    double_dqn: bool = False
    loss: str = "mse"  # "mse" (cours) ou "huber"
    reward_scale: float = 1.0  # multiplicateur appliqué aux récompenses stockées
    grad_clip: float | None = None
    weight_decay: float = 0.0  # régularisation L2 (AdamW) contre le surapprentissage
    train_freq: int = 1  # une mise à jour toutes les `train_freq` transitions
    learning_starts: int = 1_000  # transitions minimales avant la première mise à jour


@dataclass
class TrainConfig:
    """Procédure d'entraînement."""

    episodes: int = 30
    # "max" = épisode sur toute la période d'entraînement ; entier = fenêtres aléatoires (h).
    max_episode_duration: int | str = "max"
    eval_every: int = 1  # validation tous les `eval_every` épisodes
    # Pénalité de rotation (unités de log-rendement par unité de position échangée), ajoutée
    # uniquement à la récompense d'apprentissage ; les métriques restent celles de l'env.
    turnover_penalty: float = 0.0
    # Coût d'exposition par heure et par unité de |position| (rend la position neutre attractive
    # en l'absence de signal) ; récompense d'apprentissage uniquement.
    exposure_penalty: float = 0.0
    # Épisodes auxquels sauvegarder un checkpoint (sélection du nombre d'épisodes en walk-forward).
    checkpoint_episodes: tuple[int, ...] = ()


@dataclass
class ExperimentConfig:
    """Configuration complète et sérialisable d'une expérience."""

    name: str
    description: str
    feature_set: str = "baseline"  # "baseline" (notebook) ou "extended"
    normalize: bool = False  # z-score des features avec les statistiques du train
    positions: tuple[float, ...] = DEFAULT_POSITIONS
    history_years: int = 1  # profondeur d'historique avant EVAL_START
    # Augmentation miroir : épisodes alternés sur la série réelle et la série inversée P0²/P.
    mirror_augment: bool = False
    agent: AgentConfig = field(default_factory=AgentConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, data: dict) -> ExperimentConfig:
        data = dict(data)
        agent = dict(data.pop("agent"))
        agent["hidden_sizes"] = tuple(agent["hidden_sizes"])
        train_dict = dict(data.pop("train"))
        train_dict["checkpoint_episodes"] = tuple(train_dict.get("checkpoint_episodes", ()))
        train = TrainConfig(**train_dict)
        data["positions"] = tuple(data["positions"])
        return cls(agent=AgentConfig(**agent), train=train, **data)

    @classmethod
    def load(cls, path: Path) -> ExperimentConfig:
        return cls.from_dict(json.loads(path.read_text()))
