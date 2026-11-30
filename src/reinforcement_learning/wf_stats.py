"""Statistiques du walk-forward : bootstrap (folds × seeds) du score et des hypothèses secondaires,
diagnostics de symétrie et de dépendance à la tendance d'entraînement. Aucune décision ici."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .agent import DQNAgent
from .config import ExperimentConfig
from .env import make_env
from .evaluation import run_episode
from .walkforward import WEIGHTS, WF_DIR, fold_data, history, make_folds, mirrored_validation

ROW_COLUMNS = {"val_total_reward": "R", "val_max_drawdown": "dd", "val_net_exposure": "ne", "val_trades": "trades"}


def rows_at(results: pd.DataFrame, episodes: dict[str, int]) -> pd.DataFrame:
    """Lignes (configuration, fold, seed) au nombre d'épisodes figé de chaque configuration."""
    parts = [results[(results.experiment == n) & (results.episode == e)] for n, e in episodes.items()]
    rows = pd.concat(parts, ignore_index=True).rename(columns=ROW_COLUMNS)
    return rows[["experiment", "fold", "seed", *ROW_COLUMNS.values()]].assign(base_fold=lambda d: d["fold"])


def score_rows(df: pd.DataFrame, weights: dict[str, float] = WEIGHTS) -> float:
    """Score E18 calculé à partir de lignes (fold, seed) d'une configuration."""
    per_fold = df.groupby("fold").agg(R=("R", "mean"), sd=("R", "std"), dd=("dd", "mean"), ne=("ne", "mean"))
    return float(per_fold["R"].mean() - weights["fold_std"] * per_fold["R"].std()
                 - weights["seed_std"] * per_fold["sd"].fillna(0).mean()
                 - weights["drawdown"] * (-per_fold["dd"].mean()) - weights["bias"] * abs(per_fold["ne"].mean()))


def slope_on_market(df: pd.DataFrame, market: pd.Series) -> float:
    per_fold = df.groupby("fold")["R"].mean()
    x = market.loc[per_fold.index].to_numpy()
    return float(np.polyfit(x, per_fold.to_numpy(), 1)[0]) if np.ptp(x) > 0 else np.nan


def resample(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Bootstrap apparié : mêmes folds tirés pour toutes les configurations, seeds rééchantillonnés
    indépendamment dans chaque fold. Les folds tirés sont renommés pour rester distincts."""
    folds = rows["fold"].unique()
    drawn = rng.choice(folds, size=len(folds), replace=True)
    parts = []
    for i, fold in enumerate(drawn):
        for _, g in rows[rows.fold == fold].groupby("experiment"):
            parts.append(g.iloc[rng.integers(0, len(g), len(g))].assign(fold=f"{fold}#{i}"))
    return pd.concat(parts, ignore_index=True)


def bootstrap(rows: pd.DataFrame, stat: Callable[[pd.DataFrame], float], n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([stat(resample(rows, rng)) for _ in range(n_boot)])


def score_uncertainty(rows: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    """IC 95 % du score de chaque configuration et probabilité d'être première (bootstrap)."""
    names = sorted(rows["experiment"].unique())

    def all_scores(sample: pd.DataFrame) -> np.ndarray:
        return np.array([score_rows(sample[sample.experiment == n]) for n in names])

    rng = np.random.default_rng(0)
    draws = np.array([all_scores(resample(rows, rng)) for _ in range(n_boot)])
    winners = draws.argmax(axis=1)
    return pd.DataFrame({
        "experiment": names,
        "score": [score_rows(rows[rows.experiment == n]) for n in names],
        "ci_lo": np.percentile(draws, 2.5, axis=0), "ci_hi": np.percentile(draws, 97.5, axis=0),
        "p_first": [(winners == i).mean() for i in range(len(names))],
    }).sort_values("score", ascending=False)


def hypotheses(rows: pd.DataFrame, final: str, baseline: str, bench: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """Hypothèses H1-H5 pré-enregistrées (E20) : écart > 0 attendu ; confirmée si moyenne > 0 et IC exclut 0."""
    market = bench[bench.agent == "buy & hold"].set_index("fold")["market_logret"]
    bh = bench[bench.agent == "buy & hold"].set_index("fold")["logret"]

    def part(s, name):
        return s[s.experiment == name]

    def per_fold(d):
        return d.groupby("fold").agg(R=("R", "mean"), base=("base_fold", "first"))

    def h1(s):
        return abs(part(s, baseline)["ne"].mean()) - abs(part(s, final)["ne"].mean())

    def h2(s):
        def slope(d):
            pf = per_fold(d)
            x = market.loc[pf["base"]].to_numpy()
            return float(np.polyfit(x, pf["R"].to_numpy(), 1)[0]) if np.ptp(x) > 0 else np.nan
        return abs(slope(part(s, baseline))) - abs(slope(part(s, final)))

    def h3(s):
        return score_rows(part(s, final)) - score_rows(part(s, baseline))

    def h4(s):
        return float(per_fold(part(s, final))["R"].mean())

    def h5(s):
        pf = per_fold(part(s, final))
        return float((pf["R"].to_numpy() - bh.loc[pf["base"]].to_numpy()).mean())

    tests = {
        "H1 |expo. nette| finale < baseline": h1, "H2 |pente marché| finale < baseline": h2,
        "H3 S(finale) > S(baseline)": h3, "H4 R(finale) > 0 (cash)": h4, "H5 R(finale) > buy & hold": h5,
    }
    out = []
    for label, fn in tests.items():
        point = fn(rows)
        draws = bootstrap(rows, fn, n_boot=n_boot)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        # Tirages où la statistique est indéfinie (ex. pente avec un seul fold distinct) : comptés.
        out.append({"hypothesis": label, "estimate": point, "ci_lo": lo, "ci_hi": hi,
                    "n_valid_draws": int(np.isfinite(draws).sum()), "n_draws": len(draws),
                    "verdict": "confirmée" if point > 0 and lo > 0 else "non confirmée"})
    return pd.DataFrame(out)


def training_trends(role: str) -> pd.Series:
    """Log-rendement du marché sur la fenêtre d'entraînement de chaque fold."""
    close = history()["close"]
    out = {}
    for fold in make_folds(role):
        seg = close[(close.index >= fold.train_start) & (close.index < fold.val_start)]
        out[fold.name] = float(np.log(seg.iloc[-1] / seg.iloc[0]))
    return pd.Series(out)


def exposure_vs_training_trend(rows: pd.DataFrame, role: str) -> pd.DataFrame:
    """Corrélation entre l'exposition nette moyenne d'un fold et la tendance de sa fenêtre d'entraînement."""
    trend = training_trends(role)
    out = []
    for name, d in rows.groupby("experiment"):
        ne = d.groupby("fold")["ne"].mean()
        x = trend.loc[ne.index].to_numpy()
        out.append({"experiment": name, "corr_ne_train_trend": float(np.corrcoef(x, ne.to_numpy())[0, 1]),
                    "slope_ne_per_train_logret": float(np.polyfit(x, ne.to_numpy(), 1)[0])})
    return pd.DataFrame(out)


def symmetry_diagnostic(name: str, episode: int, role: str) -> pd.DataFrame:
    """Rejoue chaque checkpoint sur le mois de validation réel puis miroir (sans ré-entraînement).
    Politique symétrique (qui réagit à la direction des prix) : exposition miroir ≈ − exposition réelle
    (corrélation ≈ −1). Corrélation ≈ +1 : exposition propre au modèle, insensible à la direction."""
    rows = []
    for fold in make_folds(role):
        seed_dirs = sorted((WF_DIR / name / fold.name).glob("seed_*"))
        if not seed_dirs:
            continue
        cfg = ExperimentConfig.load(seed_dirs[0] / "config.json")
        data = fold_data(cfg, fold)
        val_m = mirrored_validation(cfg, fold, data.scaler)
        positions = list(cfg.positions)
        for d in seed_dirs:
            agent = DQNAgent.load(d / f"ckpt_e{episode:02d}.pt")
            real = run_episode(agent, make_env(data.val, positions, initial_position=0), positions).metrics
            mirr = run_episode(agent, make_env(val_m, positions, initial_position=0), positions).metrics
            rows.append({"experiment": name, "fold": fold.name, "seed": int(d.name.split("_")[1]),
                         "ne_real": real["net_exposure"], "ne_mirror": mirr["net_exposure"],
                         "R_real": real["total_reward"], "R_mirror": mirr["total_reward"]})
    return pd.DataFrame(rows)


def summarize_symmetry(sym: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, d in sym.groupby("experiment"):
        out.append({"experiment": name, "corr_ne_real_mirror": float(np.corrcoef(d["ne_real"], d["ne_mirror"])[0, 1]),
                    "mean_ne_real": d["ne_real"].mean(), "mean_ne_mirror": d["ne_mirror"].mean(),
                    "mean_abs_ne_sum": (d["ne_real"] + d["ne_mirror"]).abs().mean()})
    return pd.DataFrame(out)
