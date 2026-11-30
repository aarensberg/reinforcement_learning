"""Rapport walk-forward : score pré-enregistré, e*, dépendance au régime, sensibilité, ensemble."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .agent import EnsembleAgent
from .config import ExperimentConfig
from .env import make_env
from .evaluation import run_episode
from .report import MUTED, PALETTE, TEXT, _style
from .robustness import bootstrap_ci
from .walkforward import (
    DECISION_FILE,
    EPISODE_GRID,
    WEIGHTS,
    WF_DIR,
    fold_benchmarks,
    fold_data,
    freeze_decision,
    load_decision,
    load_fold_results,
    make_folds,
    regime_dependence,
    regime_of,
    score_table,
    select,
)
from .wf_stats import (
    exposure_vs_training_trend,
    hypotheses,
    rows_at,
    score_uncertainty,
    summarize_symmetry,
    symmetry_diagnostic,
)

# Variantes de poids pour la sensibilité du classement (rapportée, jamais utilisée pour choisir).
SENSITIVITY = {
    "pré-enregistré": WEIGHTS,
    "sans pénalité": {k: 0.0 for k in WEIGHTS},
    "pénalités x2": {k: 2 * v for k, v in WEIGHTS.items()},
    "sans biais": {**WEIGHTS, "bias": 0.0},
    "biais x4": {**WEIGHTS, "bias": 4 * WEIGHTS["bias"]},
}


def chosen_episodes(root: Path = WF_DIR) -> dict[str, int]:
    """e* figés dans la décision (sinon dernière sélection écrite) ; jamais recalculés sur d'autres folds."""
    if (root / DECISION_FILE).exists():
        return {k: int(v) for k, v in load_decision(root)["episodes"].items()}
    sel = pd.read_csv(root / "selection_selection.csv")
    return dict(zip(sel["experiment"], sel["episode"].astype(int), strict=True))


def per_fold_table(results: pd.DataFrame, episodes: dict[str, int], bench: pd.DataFrame) -> pd.DataFrame:
    market = bench[bench.agent == "buy & hold"].set_index("fold")["market_logret"]
    rows = []
    for name, e in episodes.items():
        g = results[(results.experiment == name) & (results.episode == e)]
        for fold, f in g.groupby("fold"):
            rows.append({
                "experiment": name, "episode": e, "fold": fold, "market_logret": market[fold],
                "regime": regime_of(market[fold]), "n_seeds": len(f),
                "R": f["val_total_reward"].mean(), "R_std": f["val_total_reward"].std(),
                "max_dd": f["val_max_drawdown"].mean(), "net_exposure": f["val_net_exposure"].mean(),
                "gross_exposure": f["val_gross_exposure"].mean(), "trades": f["val_trades"].mean(),
                "time_long": f[[c for c in f.columns if c.startswith("val_time_in_") and _pos(c) > 0]].sum(axis=1).mean(),
                "time_short": f[[c for c in f.columns if c.startswith("val_time_in_") and _pos(c) < 0]].sum(axis=1).mean(),
                "time_flat": f["val_time_in_0"].mean(),
            })
    return pd.DataFrame(rows)


def _pos(col: str) -> float:
    return float(col.removeprefix("val_time_in_"))


def ensemble_fold_metrics(name: str, episode: int, role: str, root: Path = WF_DIR) -> pd.DataFrame:
    """Rejoue l'ensemble des seeds (moyenne des Q) au checkpoint e* sur chaque mois de validation."""
    rows = []
    for fold in make_folds(role):
        seed_dirs = sorted((root / name / fold.name).glob("seed_*"))
        # Seuls les runs terminés (summary.json) sont pris en compte.
        paths = [d / f"ckpt_e{episode:02d}.pt" for d in seed_dirs if (d / "summary.json").exists()]
        if not paths:
            continue
        cfg = ExperimentConfig.load(seed_dirs[0] / "config.json")
        val = fold_data(cfg, fold).val
        positions = list(cfg.positions)
        m = run_episode(EnsembleAgent.load(paths), make_env(val, positions, initial_position=0), positions).metrics
        rows.append({"experiment": name, "fold": fold.name, "n_members": len(paths), "R": m["total_reward"],
                     "max_dd": m["max_drawdown"], "net_exposure": m["net_exposure"], "trades": m["trades"]})
    return pd.DataFrame(rows)


def plot_regime_dependence(per_fold: pd.DataFrame, bench: pd.DataFrame, names: list[str], path: Path, title: str) -> None:
    """Log-rendement de l'agent vs log-rendement du marché, un point par fold (pente = dépendance)."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.linspace(per_fold["market_logret"].min() - 0.02, per_fold["market_logret"].max() + 0.02, 10)
    ax.plot(x, x, color=MUTED, linewidth=1, linestyle="--", label="buy & hold (slope 1)")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for i, name in enumerate(names):
        d = per_fold[per_fold.experiment == name]
        slope, corr = regime_dependence(d)
        ax.scatter(d["market_logret"], d["R"], color=PALETTE[i], s=40, zorder=3,
                   label=f"{name} (slope {slope:+.2f}, r {corr:+.2f})")
        ax.plot(x, np.polyval(np.polyfit(d["market_logret"], d["R"], 1), x), color=PALETTE[i], linewidth=2)
    ax.set_xlabel("market log-return of the validation month", fontsize=8, color=MUTED)
    ax.set_ylabel("agent log-return (mean over seeds)", fontsize=8, color=MUTED)
    ax.set_title(title, fontsize=10, loc="left", color=TEXT)
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_scores(scores: pd.DataFrame, path: Path) -> None:
    """Score S en fonction du nombre d'épisodes, une ligne par configuration."""
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    names = list(dict.fromkeys(scores.sort_values("score", ascending=False)["experiment"]))
    for i, name in enumerate(names[: len(PALETTE)]):
        d = scores[scores.experiment == name].sort_values("episode")
        ax.plot(d["episode"], d["score"].replace(-np.inf, np.nan), color=PALETTE[i], linewidth=2, marker="o",
                markersize=4, label=name)
    ax.set_xticks(EPISODE_GRID)
    ax.set_xlabel("training episodes (missing point = ineligible, > 150 trades/month)", fontsize=8, color=MUTED)
    ax.set_title("Pre-registered walk-forward score S (selection folds; cash strategy: S = 0)", fontsize=10, loc="left", color=TEXT)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _md_table(df: pd.DataFrame, floatfmt: str = "{:+.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float | np.floating) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_wf_report(names: list[str], role: str = "selection", root: Path = WF_DIR,
                    ensemble_names: list[str] | None = None, required_seeds: int | None = None,
                    freeze: bool = False, diagnostics: bool = False) -> dict:
    """Sélection : calcule S, e*, classement. Secondaire : applique les e* de la sélection (aucun choix)."""
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    results = load_fold_results(names, role, root)
    results.to_csv(root / f"{role}_fold_results.csv", index=False)
    bench = fold_benchmarks(role)
    bench.to_csv(root / f"{role}_benchmarks.csv", index=False)
    out: dict = {"role": role}
    lines = [f"# Walk-forward — folds de {role}", ""]

    if role == "selection":
        scores = score_table(results)
        scores.to_csv(root / "selection_scores.csv", index=False)
        sel = select(scores, required_seeds)
        sel.to_csv(root / "selection_selection.csv", index=False)
        episodes = dict(zip(sel["experiment"], sel["episode"].astype(int), strict=True))
        plot_scores(scores, fig_dir / "selection_scores.png")
        ranks = {}
        for label, w in SENSITIVITY.items():
            ranks[label] = select(score_table(results, w)).reset_index(drop=True).reset_index().set_index("experiment")["index"] + 1
        sens = pd.DataFrame(ranks)
        sens.to_csv(root / "selection_sensitivity.csv")
        out["ranking"] = sel["experiment"].tolist()
        if freeze:
            out["decision"] = freeze_decision(sel, root)
        lines += ["## Classement (score pré-enregistré, e* = argmax sur la grille d'épisodes)", "",
                  _md_table(sel[["experiment", "episode", "eligible", "n_seeds", "score", "mean_logret", "fold_std",
                                 "seed_std", "mean_max_dd", "net_exposure", "trades_per_month"]]), "",
                  "Référence : la stratégie cash a S = 0 (aucun rendement, aucun risque).", "",
                  "## Sensibilité du rang aux poids (information, ne modifie pas le choix)", "",
                  _md_table(sens.reset_index().astype({c: str for c in sens.columns})), ""]
    else:
        episodes = {n: e for n, e in chosen_episodes(root).items() if n in names}
        decision = load_decision(root)
        rows = rows_at(results, episodes)
        hyp = hypotheses(rows, decision["final"], "baseline", bench)
        hyp.to_csv(root / "secondary_hypotheses.csv", index=False)
        lines += ["## Hypothèses pré-enregistrées (E20), bootstrap folds × seeds, IC 95 %", "", _md_table(hyp), ""]
        out["hypotheses"] = hyp.to_dict(orient="records")

    per_fold = per_fold_table(results, episodes, bench)
    per_fold.to_csv(root / f"{role}_per_fold.csv", index=False)
    summary_rows = []
    for name, e in episodes.items():
        d = per_fold[per_fold.experiment == name]
        lo, hi = bootstrap_ci(d["R"].to_numpy())
        slope, corr = regime_dependence(d)
        row = {"experiment": name, "episode": e, "mean_R": d["R"].mean(), "ci_lo": lo, "ci_hi": hi,
               "slope_on_market": slope, "corr_with_market": corr, "net_exposure": d["net_exposure"].mean(),
               "gross_exposure": d["gross_exposure"].mean(), "time_long": d["time_long"].mean(),
               "time_short": d["time_short"].mean(), "time_flat": d["time_flat"].mean(),
               "max_dd": d["max_dd"].mean(), "trades": d["trades"].mean()}
        for regime in ("up", "range", "down"):
            row[f"R_{regime}"] = d.loc[d.regime == regime, "R"].mean()
            row[f"ne_{regime}"] = d.loc[d.regime == regime, "net_exposure"].mean()
        summary_rows.append(row)
    for label in ("buy & hold", "short", "cash"):
        b = bench[bench.agent == label].assign(regime=lambda x: x["market_logret"].map(regime_of))
        lo, hi = bootstrap_ci(b["logret"].to_numpy())
        row = {"experiment": label, "episode": np.nan, "mean_R": b["logret"].mean(), "ci_lo": lo, "ci_hi": hi,
               "max_dd": b["max_dd"].mean()}
        for regime in ("up", "range", "down"):
            row[f"R_{regime}"] = b.loc[b.regime == regime, "logret"].mean()
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(root / f"{role}_summary.csv", index=False)
    lines += ["## Synthèse à e* (moyenne des seeds par fold, puis moyenne des folds ; IC 95 % bootstrap sur les folds)", "",
              _md_table(summary.drop(columns=["episode"]).fillna(np.nan)), ""]

    if diagnostics:
        rows = rows_at(results, episodes)
        unc = score_uncertainty(rows)
        unc.to_csv(root / f"{role}_score_uncertainty.csv", index=False)
        trend = exposure_vs_training_trend(rows, role)
        trend.to_csv(root / f"{role}_exposure_vs_training_trend.csv", index=False)
        sym = pd.concat([symmetry_diagnostic(n, e, role) for n, e in episodes.items()], ignore_index=True)
        sym.to_csv(root / f"{role}_symmetry.csv", index=False)
        sym_sum = summarize_symmetry(sym)
        lines += ["## Incertitude du score (bootstrap apparié folds × seeds, 1000 tirages)", "", _md_table(unc), "",
                  "## Exposition nette vs tendance de la fenêtre d'entraînement (par fold)", "", _md_table(trend), "",
                  "## Test de symétrie (checkpoint rejoué sur le mois de validation miroir)", "",
                  "Politique symétrique (réagit à la direction des prix) : corrélation exposition réelle / miroir",
                  "≈ −1 et somme ≈ 0. Corrélation ≈ +1 : exposition propre au modèle, insensible à la direction.", "",
                  _md_table(sym_sum), ""]

    if ensemble_names:
        ens = pd.concat([ensemble_fold_metrics(n, episodes[n], role, root) for n in ensemble_names], ignore_index=True)
        ens.to_csv(root / f"{role}_ensemble.csv", index=False)
        ens_sum = ens.groupby("experiment").agg(mean_R=("R", "mean"), std_R=("R", "std"), max_dd=("max_dd", "mean"),
                                                net_exposure=("net_exposure", "mean"), trades=("trades", "mean"),
                                                n_members=("n_members", "min")).reset_index()
        lines += ["## Ensemble des seeds (moyenne des Q) à e*", "", _md_table(ens_sum), ""]
        out["ensemble"] = ens_sum.to_dict(orient="records")

    # Références (baseline, ancienne finale) + deux premières configurations du classement de sélection.
    ranking = pd.read_csv(root / "selection_selection.csv")
    ranking = ranking.loc[ranking["eligible"], "experiment"].tolist()
    refs = [n for n in ("baseline", "p4_turn10") if n in episodes]
    key = refs + [n for n in ranking if n in episodes and n not in refs][:2]
    plot_regime_dependence(per_fold, bench, key, fig_dir / f"{role}_regime_dependence.png",
                           f"Regime dependence on {role} folds (one dot per validation month)")
    (root / f"{role}_report.md").write_text("\n".join(lines))
    out["episodes"] = episodes
    print("\n".join(lines))
    (root / f"{role}_report.json").write_text(json.dumps(out, indent=2, default=str))
    return out
