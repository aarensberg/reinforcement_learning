"""Validation walk-forward multi-régimes, score de sélection pré-enregistré (LOG E18) et
entraînement de l'agent final (ensemble de seeds) sans utiliser la période de test."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import EVAL_START, RESULTS_DIR, ExperimentConfig
from .data import load_extended_history, validate_hourly
from .env import make_env
from .evaluation import ConstantPositionAgent, run_episode
from .features import FeatureScaler, add_features, mirror_prices

WF_DIR = RESULTS_DIR / "walkforward"
ANCHOR = pd.Timestamp("2026-07-17", tz="UTC")  # dernier mois complet avant le test
STEP_MONTHS = 4
TRAIN_MONTHS = 12
SELECTION_K = range(10)  # 10 folds de sélection : 2023-07-17 ... 2026-07-17
# Folds secondaires : k = 13..16 (2022-03-17 ... 2021-03-17). k = 10..12 sont exclus car leur mois
# de validation tombe dans les fenêtres d'entraînement des folds de sélection.
SECONDARY_K = range(13, 17)
EPISODE_GRID = (5, 10, 15, 20, 25, 30)
# Configurations sans e éligible : déployées pour comparaison avec le protocole v1 (30 épisodes, E20).
REFERENCE_EPISODES = 30
DECISION_FILE = "final_decision.json"
MAX_TRADES_PER_MONTH = 150
# Poids du score pré-enregistré (E18).
WEIGHTS = {"fold_std": 0.5, "seed_std": 0.25, "drawdown": 0.5, "bias": 0.05}
REGIME_THRESHOLD = 0.05  # |log-rendement mensuel du marché| > 5 % -> mois haussier / baissier


@dataclass(frozen=True)
class Fold:
    name: str
    role: str  # "selection", "secondary" ou "deploy"
    train_start: pd.Timestamp
    val_start: pd.Timestamp  # = fin (exclue) de l'entraînement
    val_end: pd.Timestamp | None


def _fold(k: int, role: str) -> Fold:
    val_start = ANCHOR - pd.DateOffset(months=STEP_MONTHS * k)
    return Fold(
        name=f"{val_start:%Y-%m}",
        role=role,
        train_start=val_start - pd.DateOffset(months=TRAIN_MONTHS),
        val_start=val_start,
        val_end=val_start + pd.DateOffset(months=1),
    )


def make_folds(role: str) -> list[Fold]:
    if role == "selection":
        return [_fold(k, role) for k in sorted(SELECTION_K, reverse=True)]
    if role == "secondary":
        return [_fold(k, role) for k in sorted(SECONDARY_K, reverse=True)]
    if role == "deploy":
        # Entraînement final : les 12 mois précédant le test ; aucune validation.
        return [Fold("deploy", "deploy", EVAL_START - pd.DateOffset(months=TRAIN_MONTHS), EVAL_START, None)]
    raise ValueError(role)


def get_fold(name: str) -> Fold:
    for role in ("selection", "secondary", "deploy"):
        for fold in make_folds(role):
            if fold.name == name:
                return fold
    raise KeyError(name)


@lru_cache(maxsize=1)
def history() -> pd.DataFrame:
    return load_extended_history()


@lru_cache(maxsize=8)
def features_for(feature_set: str, mirrored: bool) -> pd.DataFrame:
    raw = history()
    return add_features(mirror_prices(raw) if mirrored else raw, feature_set)


def _slice(df: pd.DataFrame, start, end) -> pd.DataFrame:
    return df.loc[(df.index >= start) & (df.index < end)].copy()


@dataclass
class FoldData:
    train_frames: list[pd.DataFrame]
    val: pd.DataFrame | None
    scaler: FeatureScaler | None


def fold_data(cfg: ExperimentConfig, fold: Fold) -> FoldData:
    """Fenêtres du fold ; le scaler n'utilise que la fenêtre d'entraînement (réelle + miroir)."""
    if fold.val_start > EVAL_START or (fold.val_end is not None and fold.val_end > EVAL_START):
        raise ValueError("Walk-forward folds must end before the test period")
    feats = features_for(cfg.feature_set, False)
    train = _slice(feats, fold.train_start, fold.val_start)
    validate_hourly(train, fold.train_start, fold.val_start, f"fold {fold.name} train")
    frames = [train]
    if cfg.mirror_augment:
        frames.append(_slice(features_for(cfg.feature_set, True), fold.train_start, fold.val_start))
    val = None
    if fold.val_end is not None:
        val = _slice(feats, fold.val_start, fold.val_end)
        validate_hourly(val, fold.val_start, fold.val_end, f"fold {fold.name} validation")
    scaler = None
    if cfg.normalize:
        scaler = FeatureScaler().fit(pd.concat(frames))
        frames = [scaler.transform(f) for f in frames]
        val = scaler.transform(val) if val is not None else None
    return FoldData(frames, val, scaler)


def mirrored_validation(cfg: ExperimentConfig, fold: Fold, scaler: FeatureScaler | None) -> pd.DataFrame:
    """Mois de validation de la série miroir, normalisé avec le scaler du fold (diagnostic de symétrie)."""
    val = _slice(features_for(cfg.feature_set, True), fold.val_start, fold.val_end)
    validate_hourly(val, fold.val_start, fold.val_end, f"fold {fold.name} mirrored validation")
    return scaler.transform(val) if scaler is not None else val


def wf_config(cfg: ExperimentConfig, episodes: int | None = None) -> ExperimentConfig:
    """Configuration effective en walk-forward : validation et checkpoints sur la grille d'épisodes."""
    train = replace(cfg.train, eval_every=EPISODE_GRID[0], checkpoint_episodes=EPISODE_GRID)
    if episodes is not None:
        train = replace(train, episodes=episodes, checkpoint_episodes=(episodes,))
    return replace(cfg, train=train)


def run_fold(cfg: ExperimentConfig, fold: Fold, seed: int, root: Path = WF_DIR, verbose: bool = False) -> dict:
    """Entraîne un seed sur un fold (reprise possible : un run terminé n'est pas recalculé)."""
    from .train import fit_agent

    out = root / cfg.name / fold.name / f"seed_{seed}"
    if (out / "summary.json").exists():
        # Reprise : refuse de réutiliser un run produit avec une autre configuration.
        if ExperimentConfig.load(out / "config.json") != cfg:
            raise RuntimeError(f"{out} was produced with a different configuration")
        return json.loads((out / "summary.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.json")
    data = fold_data(cfg, fold)
    if data.scaler is not None:
        data.scaler.save(out / "scaler.json")
    fit = fit_agent(cfg, seed, data.train_frames, data.val, out, verbose=verbose, save_best=False,
                    label=f"{cfg.name}/{fold.name}")
    fit.history.to_csv(out / "history.csv", index=False)
    summary = {"experiment": cfg.name, "fold": fold.name, "role": fold.role, "seed": seed,
               "train_time_s": fit.train_time_s, "updates": fit.agent.update_count, "git_commit": git_commit()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _wf_worker(args: tuple[dict, str, int, str]) -> dict:
    cfg_dict, fold_name, seed, root = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    return run_fold(ExperimentConfig.from_dict(cfg_dict), get_fold(fold_name), seed, Path(root))


def train_walkforward(cfgs: list[ExperimentConfig], role: str, seeds: list[int], jobs: int,
                      root: Path = WF_DIR, episodes: dict[str, int] | None = None) -> list[dict]:
    """Lance (configuration × fold × seed) en parallèle. `episodes` fixe e* pour le rôle deploy."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    tasks = []
    for cfg in cfgs:
        eff = wf_config(cfg, (episodes or {}).get(cfg.name) if role == "deploy" else None)
        tasks += [(eff.to_dict(), fold.name, seed, str(root)) for fold in make_folds(role) for seed in seeds]
    if jobs <= 1:
        return [_wf_worker(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        return list(pool.map(_wf_worker, tasks))


# ------------------------------------------------------------------------- agrégation
def load_fold_results(names: list[str], role: str, root: Path = WF_DIR) -> pd.DataFrame:
    """Une ligne par (configuration, fold, seed, épisode de la grille) avec les métriques de validation."""
    folds = {f.name for f in make_folds(role)}
    frames = []
    for name in names:
        for path in sorted((root / name).glob("*/seed_*/history.csv")):
            fold = path.parent.parent.name
            if fold not in folds:
                continue
            h = pd.read_csv(path)
            h = h[h["episode"].isin(EPISODE_GRID)].dropna(subset=["val_total_reward"])
            frames.append(h.assign(experiment=name, fold=fold, seed=int(path.parent.name.split("_")[1])))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def score_table(results: pd.DataFrame, weights: dict[str, float] = WEIGHTS) -> pd.DataFrame:
    """Score pré-enregistré par (configuration, épisode) ; voir LOG E18."""
    rows = []
    for (name, episode), g in results.groupby(["experiment", "episode"]):
        per_fold = g.groupby("fold").agg(
            R=("val_total_reward", "mean"), R_seed_std=("val_total_reward", "std"),
            dd=("val_max_drawdown", "mean"), ne=("val_net_exposure", "mean"), trades=("val_trades", "mean"),
        )
        mu = per_fold["R"].mean()
        fold_std = per_fold["R"].std()
        seed_std = per_fold["R_seed_std"].fillna(0).mean()
        dd = -per_fold["dd"].mean()
        bias = abs(per_fold["ne"].mean())
        trades = per_fold["trades"].mean()
        score = (mu - weights["fold_std"] * fold_std - weights["seed_std"] * seed_std
                 - weights["drawdown"] * dd - weights["bias"] * bias)
        rows.append({
            "experiment": name, "episode": episode, "n_folds": len(per_fold), "n_seeds": g["seed"].nunique(),
            "mean_logret": mu, "fold_std": fold_std, "seed_std": seed_std, "mean_max_dd": dd,
            "net_exposure": per_fold["ne"].mean(), "abs_bias": bias, "trades_per_month": trades,
            "eligible": trades <= MAX_TRADES_PER_MONTH,
            "score": score if trades <= MAX_TRADES_PER_MONTH else -np.inf,
        })
    return pd.DataFrame(rows)


def select(scores: pd.DataFrame, required_seeds: int | None = None) -> pd.DataFrame:
    """e*(c) = argmax_e S ; configurations classées par S(c, e*). Les configurations sans e éligible
    sont exclues (colonne `eligible` à False, e = REFERENCE_EPISODES pour les comparaisons)."""
    if required_seeds is not None:
        bad = scores.loc[scores["n_seeds"] != required_seeds, "experiment"].unique()
        if len(bad):
            raise ValueError(f"Configurations without exactly {required_seeds} seeds: {sorted(bad)}")
    rows = []
    for _, g in scores.groupby("experiment"):
        eligible = g[np.isfinite(g["score"])]
        if eligible.empty:
            ref = g[g["episode"] == REFERENCE_EPISODES].iloc[0].copy()
            ref["eligible"] = False
            rows.append(ref)
        else:
            rows.append(eligible.loc[eligible["score"].idxmax()])
    out = pd.DataFrame(rows)
    return out.sort_values(["eligible", "score"], ascending=[False, False]).reset_index(drop=True)


def git_commit() -> str:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def freeze_decision(selection: pd.DataFrame, root: Path = WF_DIR, force: bool = False) -> dict:
    """Fige la décision (configuration finale, e* de chaque configuration) ; refuse de l'écraser."""
    path = root / DECISION_FILE
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists: the decision is frozen")
    eligible = selection[selection["eligible"]]
    decision = {
        "final": eligible["experiment"].iloc[0],
        "episodes": {r.experiment: int(r.episode) for r in selection.itertuples()},
        "eligible": {r.experiment: bool(r.eligible) for r in selection.itertuples()},
        "n_seeds": {r.experiment: int(r.n_seeds) for r in selection.itertuples()},
        "rule": "LOG E18 + E20",
        "git_commit": git_commit(),
        "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    path.write_text(json.dumps(decision, indent=2))
    return decision


def load_decision(root: Path = WF_DIR) -> dict:
    return json.loads((root / DECISION_FILE).read_text())


def fold_benchmarks(role: str) -> pd.DataFrame:
    """Buy & hold, short et cash constants sur chaque mois de validation."""
    cfg = ExperimentConfig(name="bench", description="")
    positions = list(cfg.positions)
    rows = []
    for fold in make_folds(role):
        val = fold_data(cfg, fold).val
        for label, pos in (("buy & hold", 1), ("short", -1), ("cash", 0)):
            env = make_env(val, positions, initial_position=pos)
            m = run_episode(ConstantPositionAgent(positions.index(pos)), env, positions).metrics
            rows.append({"fold": fold.name, "agent": label, "logret": m["total_reward"],
                         "max_dd": m["max_drawdown"], "market_logret": np.log1p(m["market_return"])})
    return pd.DataFrame(rows)


def regime_of(market_logret: float) -> str:
    if market_logret > REGIME_THRESHOLD:
        return "up"
    if market_logret < -REGIME_THRESHOLD:
        return "down"
    return "range"


def regime_dependence(per_fold: pd.DataFrame) -> tuple[float, float]:
    """Pente et corrélation du log-rendement de l'agent sur celui du marché, entre folds."""
    x, y = per_fold["market_logret"].to_numpy(), per_fold["R"].to_numpy()
    slope = float(np.polyfit(x, y, 1)[0])
    return slope, float(np.corrcoef(x, y)[0, 1])
