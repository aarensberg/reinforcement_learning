"""Agrégation des résultats, références simples, figures et évaluation finale officielle."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .agent import DQNAgent
from .config import RESULTS_DIR, V1_EVAL_DIR, V1_MODEL_DIR, ExperimentConfig
from .env import make_env
from .evaluation import ConstantPositionAgent, RandomAgent, evaluate_agent, run_episode
from .train import prepare_data, set_global_seeds, validation_start_position

FIG_DIR = RESULTS_DIR / "figures"
# Palette catégorielle de référence (ordre fixe, validée daltonisme) — skill dataviz.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"
# Jalons de l'optimisation tracés sur les courbes d'apprentissage (≤ 8 séries, une couleur chacune).
KEY_EXPERIMENTS = ["baseline", "norm_rscale", "p3_turnover", "p4_turn10", "p5_turn10_ddqn"]
# Nombre d'épisodes finaux utilisés pour mesurer la stabilité de la politique apprise.
TAIL_EPISODES = 10


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.title.set_color(TEXT)


def seed_dirs(name: str, root: Path = RESULTS_DIR) -> list[Path]:
    return sorted(p for p in (root / name).glob("seed_*") if (p / "summary.json").exists())


def load_histories(names: list[str], root: Path = RESULTS_DIR) -> pd.DataFrame:
    frames = []
    for name in names:
        for d in seed_dirs(name, root):
            seed = int(d.name.split("_")[1])
            frames.append(pd.read_csv(d / "history.csv").assign(experiment=name, seed=seed))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def evaluate_run(run: Path, with_test: bool) -> dict:
    """Recharge le meilleur checkpoint (choisi sur la validation) et le rejoue en glouton."""
    cfg = ExperimentConfig.load(run / "config.json")
    data = prepare_data(cfg)
    agent = DQNAgent.load(run / "best.pt")
    summary = json.loads((run / "summary.json").read_text())
    hist = pd.read_csv(run / "history.csv")
    positions = list(cfg.positions)
    start = validation_start_position(positions)
    row = {
        "experiment": cfg.name,
        "seed": summary["seed"],
        "best_episode": summary["best_episode"],
        "val_tail_return": float(hist["val_portfolio_return"].tail(TAIL_EPISODES).mean()),
        "val_last_return": float(hist["val_portfolio_return"].iloc[-1]),
    }
    splits = {"val": data.splits.val, "test": data.splits.test} if with_test else {"val": data.splits.val}
    for split, frame in splits.items():
        report = run_episode(agent, make_env(frame, positions, initial_position=start), positions)
        row.update({f"{split}_{k}": v for k, v in report.metrics.items()})
    return row


def benchmarks(with_test: bool, seed: int = 0) -> pd.DataFrame:
    """Références : positions constantes (dont buy & hold = 1) et agent aléatoire."""
    cfg = ExperimentConfig(name="benchmarks", description="")
    data = prepare_data(cfg)
    positions = list(cfg.positions)
    rows = []
    splits = {"val": data.splits.val, "test": data.splits.test} if with_test else {"val": data.splits.val}
    for split, frame in splits.items():
        for i, pos in enumerate(positions):
            env = make_env(frame, positions, initial_position=pos)
            rows.append({"split": split, "agent": f"constant {pos:g}", **run_episode(ConstantPositionAgent(i), env, positions).metrics})
        env = make_env(frame, positions, initial_position=0)
        set_global_seeds(seed)
        env.action_space.seed(seed)
        returns = [run_episode(RandomAgent(env.action_space), env, positions).metrics for _ in range(10)]
        rows.append({"split": split, "agent": "random (mean of 10)", **pd.DataFrame(returns).mean().to_dict()})
    return pd.DataFrame(rows)


def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = [c for c in runs.columns if c not in ("experiment", "seed") and not c.startswith(("val_time", "test_time"))]
    agg = runs.groupby("experiment", sort=False)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.insert(0, "n_seeds", runs.groupby("experiment", sort=False)["seed"].count())
    return agg


def plot_learning_curves(hist: pd.DataFrame, names: list[str], path: Path) -> None:
    """Courbes moyennes sur les seeds (bande = min/max) : validation, Q moyen, perte."""
    panels = [
        ("val_portfolio_return", "Validation return (greedy)"),
        ("train_portfolio_return", "Training return (epsilon-greedy)"),
        ("q_mean", "Mean Q(s,a) on replay batches"),
        ("val_trades", "Validation trades"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (col, title) in zip(axes.flat, panels, strict=True):
        for i, name in enumerate(names):
            g = hist[hist.experiment == name].groupby("episode")[col]
            mean = g.mean()
            ax.plot(mean.index, mean.values, color=PALETTE[i % len(PALETTE)], linewidth=2, label=name)
            ax.fill_between(mean.index, g.min().values, g.max().values, color=PALETTE[i % len(PALETTE)], alpha=0.12, linewidth=0)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("episode", fontsize=8, color=MUTED)
        _style(ax)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_comparison(runs: pd.DataFrame, names: list[str], bench: pd.DataFrame, path: Path, with_test: bool) -> None:
    """Rendement par expérience (points = seeds, barre = moyenne) + buy & hold en référence."""
    splits = ["val", "test"] if with_test else ["val"]
    fig, axes = plt.subplots(1, len(splits), figsize=(6 * len(splits), 0.45 * len(names) + 1.8), squeeze=False)
    for ax, split in zip(axes[0], splits, strict=True):
        col = f"{split}_portfolio_return"
        for y, name in enumerate(names):
            vals = runs.loc[runs.experiment == name, col]
            ax.barh(y, vals.mean(), color=PALETTE[0], height=0.5)
            ax.scatter(vals, np.full(len(vals), y), color=TEXT, s=10, zorder=3)
        bh = bench[(bench.split == split) & (bench.agent == "constant 1")]["portfolio_return"].iloc[0]
        ax.axvline(bh, color=PALETTE[1], linewidth=2, linestyle="--", label=f"buy & hold ({bh:+.1%})")
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(f"{split} portfolio return (best-val checkpoint; dots = seeds)", fontsize=10, loc="left")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build_report(names: list[str], with_test: bool = False, root: Path = RESULTS_DIR) -> pd.DataFrame:
    """Évalue tous les runs, écrit les CSV de synthèse et les figures."""
    names = [n for n in names if seed_dirs(n, root)]
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame([evaluate_run(d, with_test) for n in names for d in seed_dirs(n, root)])
    suffix = "_with_test" if with_test else ""
    runs.to_csv(root / f"runs{suffix}.csv", index=False)
    agg = aggregate(runs)
    agg.to_csv(root / f"summary{suffix}.csv")
    bench = benchmarks(with_test)
    bench.to_csv(root / f"benchmarks{suffix}.csv", index=False)
    curve_names = names if len(names) <= len(PALETTE) else [n for n in KEY_EXPERIMENTS if n in names]
    plot_learning_curves(load_histories(curve_names, root), curve_names, FIG_DIR / "learning_curves.png")
    plot_comparison(runs, names, bench, FIG_DIR / f"comparison{suffix}.png", with_test)

    cols = ["val_portfolio_return", "val_tail_return", "val_sharpe", "val_max_drawdown", "val_trades"]
    if with_test:
        cols += ["test_portfolio_return", "test_excess_return", "test_sharpe", "test_max_drawdown"]
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(agg[["n_seeds"] + [f"{c}_{s}" for c in cols for s in ("mean", "std")]].round(4))
        print(bench.round(4).to_string(index=False))
    return agg


def select_final_run(name: str, root: Path = RESULTS_DIR) -> Path:
    """Choisit le seed dont le checkpoint a le meilleur rendement de validation (jamais le test)."""
    dirs = seed_dirs(name, root)
    scores = {d: json.loads((d / "summary.json").read_text())["best_val_portfolio_return"] for d in dirs}
    return max(scores, key=scores.get)


def plot_equity(curves: dict[str, pd.DataFrame], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (label, h) in enumerate(curves.items()):
        ax.plot(pd.to_datetime(h["date"]), h["valuation"] / h["valuation"].iloc[0] - 1, color=PALETTE[i], linewidth=2, label=label)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Cumulative return on the evaluation period (2026-08-17 to 2026-09-17)", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def final_evaluation(name: str, num_episodes: int = 10, render: bool = True, baseline: str = "baseline") -> pd.DataFrame:
    """Copie le modèle final dans models/final et produit eval/evaluation_results.csv."""
    run = select_final_run(name)
    cfg = ExperimentConfig.load(run / "config.json")
    final_dir = V1_MODEL_DIR
    final_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("best.pt", "best.json", "config.json", "scaler.json", "summary.json", "history.csv"):
        if (run / fname).exists():
            shutil.copy(run / fname, final_dir / fname)
    agent = DQNAgent.load(final_dir / "best.pt")
    data = prepare_data(cfg)

    # Environnement d'évaluation identique au notebook (position initiale aléatoire, verbose=1).
    V1_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    env_eval = make_env(data.splits.test, list(cfg.positions), verbose=1)
    set_global_seeds(0)
    df_results = evaluate_agent(
        agent, env_eval, num_episodes=num_episodes, render=render,
        csv_path=V1_EVAL_DIR / "evaluation_results.csv", renderer_logs_dir=V1_EVAL_DIR / "render_logs",
    )

    # Courbes de capital : agent final vs baseline (même protocole de sélection) vs buy & hold.
    positions = list(cfg.positions)
    curves = {f"final ({name}, {run.name})": run_episode(agent, make_env(data.splits.test, positions, initial_position=0), positions).history}
    base_run = select_final_run(baseline)
    base_cfg = ExperimentConfig.load(base_run / "config.json")
    base_data = prepare_data(base_cfg)
    base_positions = list(base_cfg.positions)
    curves[f"baseline ({base_run.name})"] = run_episode(
        DQNAgent.load(base_run / "best.pt"), make_env(base_data.splits.test, base_positions, initial_position=0), base_positions
    ).history
    bh_idx = base_positions.index(1)
    curves["buy & hold"] = run_episode(ConstantPositionAgent(bh_idx), make_env(base_data.splits.test, base_positions, initial_position=1), base_positions).history
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_equity(curves, FIG_DIR / "equity_test.png")
    summary = {
        "experiment": name,
        "selected_run": str(run.relative_to(RESULTS_DIR.parent)),
        "baseline_run": str(base_run.relative_to(RESULTS_DIR.parent)),
        "mean_portfolio_return": float(df_results["portfolio_return"].mean()),
        "mean_market_return": float(df_results["market_return"].mean()),
        "mean_excess_return": float(df_results["excess_return"].mean()),
        "final_curve_return": float(curves[next(iter(curves))]["valuation"].iloc[-1] / 1000 - 1),
        "baseline_curve_return": float(curves[f"baseline ({base_run.name})"]["valuation"].iloc[-1] / 1000 - 1),
    }
    (V1_EVAL_DIR / "final_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return df_results
