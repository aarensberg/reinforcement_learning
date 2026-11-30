"""Pipeline de données et boucle d'entraînement DQN avec sélection sur la validation."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .agent import DQNAgent
from .config import RESULTS_DIR, ExperimentConfig
from .data import Splits, load_market_data, split_data
from .env import make_env
from .evaluation import run_episode
from .features import FeatureScaler, add_features


def set_global_seeds(seed: int) -> None:
    """Fixe toutes les sources d'aléa : TradingEnv utilise le générateur global de NumPy
    (position initiale aléatoire, point de départ des épisodes courts)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@lru_cache(maxsize=4)
def _raw_data(history_years: int) -> pd.DataFrame:
    return load_market_data(history_years)


@dataclass
class PreparedData:
    splits: Splits
    scaler: FeatureScaler | None


def prepare_data(cfg: ExperimentConfig, raw: pd.DataFrame | None = None) -> PreparedData:
    """Features causales sur tout l'historique, découpage temporel, puis normalisation (fit train)."""
    raw = _raw_data(cfg.history_years) if raw is None else raw
    splits = split_data(add_features(raw, cfg.feature_set), cfg.history_years)
    scaler = None
    if cfg.normalize:
        scaler = FeatureScaler().fit(splits.train)
        splits = Splits(
            train=scaler.transform(splits.train),
            val=scaler.transform(splits.val),
            test=scaler.transform(splits.test),
        )
    return PreparedData(splits=splits, scaler=scaler)


def validation_start_position(positions) -> float:
    """Position initiale fixe pour une validation déterministe (0 = hors marché si possible)."""
    return 0 if 0 in positions else positions[0]


def shaped_reward(
    reward: float,
    previous_position: float,
    new_position: float,
    penalty: float,
    exposure_penalty: float = 0.0,
) -> float:
    """Récompense d'apprentissage : log-rendement de l'env moins une pénalité de rotation
    (|Δposition|) et un coût d'exposition (|position| tenue pendant l'heure)."""
    return reward - penalty * abs(new_position - previous_position) - exposure_penalty * abs(new_position)


def run_dir(name: str, seed: int, root: Path = RESULTS_DIR) -> Path:
    return root / name / f"seed_{seed}"


@dataclass
class FitResult:
    agent: DQNAgent
    history: pd.DataFrame
    best_episode: int
    best_val: float
    train_time_s: float


def fit_agent(
    cfg: ExperimentConfig,
    seed: int,
    train_frames: list[pd.DataFrame],
    val_frame: pd.DataFrame | None,
    out_dir: Path,
    verbose: bool = True,
    save_best: bool = True,
    label: str = "",
) -> FitResult:
    """Boucle DQN commune. Les épisodes alternent entre les séries de `train_frames` (série réelle
    puis série miroir si augmentation). Validation gloutonne tous les `eval_every` épisodes ;
    checkpoints aux épisodes `checkpoint_episodes` ; meilleur checkpoint de validation si `save_best`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    set_global_seeds(seed)
    positions = list(cfg.positions)
    envs = [make_env(f, positions, max_episode_duration=cfg.train.max_episode_duration) for f in train_frames]
    env_val = (
        make_env(val_frame, positions, initial_position=validation_start_position(positions))
        if val_frame is not None
        else None
    )
    state_size = int(np.prod(envs[0].observation_space.shape))
    agent = DQNAgent(state_size, envs[0].action_space.n, cfg.agent, seed=seed)

    history: list[dict] = []
    best_val = -np.inf
    best_episode = -1
    start = time.time()
    for episode in range(1, cfg.train.episodes + 1):
        env_train = envs[(episode - 1) % len(envs)]
        state, _ = env_train.reset()
        done = truncated = False
        total_reward = 0.0
        losses: list[float] = []
        q_means: list[float] = []
        while not (done or truncated):
            action = agent.choose_action(state)
            previous_position = env_train.unwrapped._position
            next_state, reward, done, truncated, _ = env_train.step(action)
            learn_reward = shaped_reward(
                reward, previous_position, positions[action], cfg.train.turnover_penalty, cfg.train.exposure_penalty
            )
            # Seule la faillite (done) est terminale ; la fin des données est une troncature.
            agent.store_experience(state, action, learn_reward, next_state, done)
            out = agent.train_step()
            if out is not None:
                losses.append(out[0])
                q_means.append(out[1])
            state = next_state
            total_reward += reward
        metrics = env_train.unwrapped.get_metrics()
        row = {
            "episode": episode,
            "train_series": (episode - 1) % len(envs),
            "epsilon": agent.epsilon,
            "train_total_reward": total_reward,
            "train_portfolio_return": float(metrics["Portfolio Return"].strip("%")) / 100,
            "train_market_return": float(metrics["Market Return"].strip("%")) / 100,
            "train_steps": int(env_train.unwrapped._step),
            "loss": float(np.mean(losses)) if losses else np.nan,
            "q_mean": float(np.mean(q_means)) if q_means else np.nan,
            "elapsed_s": time.time() - start,
        }
        agent.decay_epsilon()
        if episode in cfg.train.checkpoint_episodes:
            agent.save(out_dir / f"ckpt_e{episode:02d}.pt")

        if env_val is not None and (episode % cfg.train.eval_every == 0 or episode == cfg.train.episodes):
            report = run_episode(agent, env_val, positions)
            row.update({f"val_{k}": v for k, v in report.metrics.items()})
            if report.metrics["portfolio_return"] > best_val:
                best_val = report.metrics["portfolio_return"]
                best_episode = episode
                if save_best:
                    agent.save(out_dir / "best.pt")
        history.append(row)
        if verbose:
            print(
                f"[{label or cfg.name} s{seed}] ep {episode:3d}/{cfg.train.episodes} "
                f"eps={row['epsilon']:.3f} train_ret={row['train_portfolio_return']:+.2%} "
                f"loss={row['loss']:.3g} q={row['q_mean']:.3g} "
                f"val_ret={row.get('val_portfolio_return', np.nan):+.2%} "
                f"({row['elapsed_s']:.0f}s)",
                flush=True,
            )
    return FitResult(agent, pd.DataFrame(history), best_episode, best_val, time.time() - start)


def train_experiment(
    cfg: ExperimentConfig,
    seed: int,
    out_dir: Path | None = None,
    raw: pd.DataFrame | None = None,
    verbose: bool = True,
) -> dict:
    """Protocole principal (E04) : entraîne sur le train, sélectionne le checkpoint sur la validation."""
    if cfg.mirror_augment:
        raise ValueError("mirror_augment is only supported by the walk-forward protocol")
    out_dir = out_dir or run_dir(cfg.name, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.json")
    data = prepare_data(cfg, raw)
    if data.scaler is not None:
        data.scaler.save(out_dir / "scaler.json")
    fit = fit_agent(cfg, seed, [data.splits.train], data.splits.val, out_dir, verbose=verbose)
    fit.agent.save(out_dir / "last.pt")
    fit.history.drop(columns=["train_series"]).to_csv(out_dir / "history.csv", index=False)
    summary = {
        "experiment": cfg.name,
        "seed": seed,
        "best_episode": fit.best_episode,
        "best_val_portfolio_return": fit.best_val,
        "train_time_s": fit.train_time_s,
        "updates": fit.agent.update_count,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _worker(args: tuple[dict, int, str]) -> dict:
    """Point d'entrée d'un processus : 1 thread torch par processus pour paralléliser les seeds."""
    cfg_dict, seed, root = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    return train_experiment(cfg, seed, run_dir(cfg.name, seed, Path(root)))


def train_many(cfgs: list[ExperimentConfig], seeds: list[int], jobs: int, root: Path = RESULTS_DIR) -> list[dict]:
    """Lance toutes les combinaisons (expérience, seed) en parallèle sur `jobs` processus."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    tasks = [(cfg.to_dict(), seed, str(root)) for cfg in cfgs for seed in seeds]
    if jobs <= 1:
        return [_worker(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        return list(pool.map(_worker, tasks))
