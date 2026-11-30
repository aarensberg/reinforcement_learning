"""Agent final du protocole walk-forward : ensemble des seeds ré-entraînés sur les 12 mois avant le
test, évaluation officielle (`evaluate_agent`) puis analyse de robustesse sur le test.

Ce module n'effectue aucun choix : la configuration et e* sont lus dans
`results/walkforward/final_decision.json` (sélection sur les folds, LOG E18 et E20)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .agent import DQNAgent, EnsembleAgent
from .config import EVAL_DIR, EVAL_END, EVAL_START, MODELS_DIR, ExperimentConfig
from .data import validate_hourly
from .env import make_env
from .evaluation import ConstantPositionAgent, evaluate_agent, run_episode
from .features import FeatureScaler, add_features, feature_columns
from .robustness import (
    RALLY_END,
    RALLY_START,
    bootstrap_diff_ci,
    fmt_ci,
    fmt_pct,
    regime_table,
    summarize,
    window_summary,
)
from .train import set_global_seeds
from .walkforward import WF_DIR, features_for, fold_data, history, load_decision, make_folds
from .wf_report import chosen_episodes

FINAL_MODEL_DIR = MODELS_DIR / "final"


def deploy_dir(name: str, seed: int, root: Path = WF_DIR) -> Path:
    return root / name / "deploy" / f"seed_{seed}"


def deploy_test_frame(cfg: ExperimentConfig) -> tuple[pd.DataFrame, FeatureScaler | None]:
    """Features du test normalisées avec le scaler de la fenêtre de déploiement (train seul)."""
    deploy = make_folds("deploy")[0]
    data = fold_data(cfg, deploy)
    feats = features_for(cfg.feature_set, False)
    test = feats.loc[(feats.index >= EVAL_START) & (feats.index < EVAL_END)].copy()
    validate_hourly(test, EVAL_START, EVAL_END, "Evaluation")
    return (data.scaler.transform(test) if data.scaler is not None else test), data.scaler


N_DEPLOY_SEEDS = 10


def load_deploy_agents(name: str, episode: int, root: Path = WF_DIR,
                       expected: int = N_DEPLOY_SEEDS) -> tuple[list[int], list[DQNAgent]]:
    """Charge les modèles de déploiement terminés ; exige exactement `expected` seeds."""
    dirs = sorted((root / name / "deploy").glob("seed_*"), key=lambda d: int(d.name.split("_")[1]))
    paths = [(int(d.name.split("_")[1]), d / f"ckpt_e{episode:02d}.pt") for d in dirs if (d / "summary.json").exists()]
    if len(paths) != expected:
        raise RuntimeError(f"{name}: {len(paths)} finished deploy seeds, expected {expected}")
    return [s for s, _ in paths], [DQNAgent.load(p) for _, p in paths]


def final_name(root: Path = WF_DIR) -> str:
    """Configuration finale figée dans results/walkforward/final_decision.json (E20)."""
    return load_decision(root)["final"]


def official_evaluation(name: str | None = None, num_episodes: int = 10, render: bool = True,
                        root: Path = WF_DIR) -> pd.DataFrame:
    """Copie l'ensemble final dans models/final et produit eval/evaluation_results.csv."""
    name = name or final_name(root)
    episode = chosen_episodes(root)[name]
    seeds, _ = load_deploy_agents(name, episode, root)
    cfg = ExperimentConfig.load(deploy_dir(name, seeds[0], root) / "config.json")
    test, scaler = deploy_test_frame(cfg)

    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        src = deploy_dir(name, seed, root)
        shutil.copy(src / f"ckpt_e{episode:02d}.pt", FINAL_MODEL_DIR / f"seed_{seed}.pt")
        shutil.copy(src / f"ckpt_e{episode:02d}.json", FINAL_MODEL_DIR / f"seed_{seed}.json")
    shutil.copy(deploy_dir(name, seeds[0], root) / "config.json", FINAL_MODEL_DIR / "config.json")
    if scaler is not None:
        scaler.save(FINAL_MODEL_DIR / "scaler.json")
    (FINAL_MODEL_DIR / "selection.json").write_text(json.dumps(
        {"experiment": name, "episodes": episode, "seeds": seeds, "agent": "EnsembleAgent (mean Q over seeds)",
         "selection": "results/walkforward/final_decision.json (LOG E18, E20)"}, indent=2))

    agent = EnsembleAgent.load([FINAL_MODEL_DIR / f"seed_{s}.pt" for s in seeds])
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    env_eval = make_env(test, list(cfg.positions), verbose=1)
    set_global_seeds(0)
    return evaluate_agent(agent, env_eval, num_episodes=num_episodes, render=render,
                          csv_path=EVAL_DIR / "evaluation_results.csv", renderer_logs_dir=EVAL_DIR / "render_logs")


# ---------------------------------------------------------------------------- robustesse test
def _replay(agent, test: pd.DataFrame, positions: list[float], initial=0) -> pd.DataFrame:
    return run_episode(agent, make_env(test, positions, initial_position=initial), positions).history


def test_robustness(names: list[str], root: Path = WF_DIR, out_md: Path = EVAL_DIR / "robustness_analysis.md",
                    baseline: str = "baseline") -> dict:
    """Métriques test par seed et pour l'ensemble, buy & hold, régimes, hausse 19-21 août, audit."""
    episodes = chosen_episodes(root)
    rows, regimes, windows, ens_rows = [], [], [], []
    curves: dict[str, list[pd.DataFrame]] = {}
    for name in names:
        seeds, agents = load_deploy_agents(name, episodes[name], root)
        cfg = ExperimentConfig.load(deploy_dir(name, seeds[0], root) / "config.json")
        test, _ = deploy_test_frame(cfg)
        positions = list(cfg.positions)
        for seed, agent in zip(seeds, agents, strict=True):
            h = _replay(agent, test, positions)
            curves.setdefault(name, []).append(h)
            rows.append({"agent": name, "seed": seed, **summarize(h)})
            regimes.append(regime_table(h).reset_index().assign(agent=name, seed=seed))
            windows.append({"agent": name, "seed": seed, **window_summary(h, RALLY_START, RALLY_END)})
        h = _replay(EnsembleAgent(agents), test, positions)
        curves[f"{name} (ensemble)"] = [h]
        ens_rows.append({"agent": f"{name} (ensemble)", "seed": "ens", **summarize(h)})
        regimes.append(regime_table(h).reset_index().assign(agent=f"{name} (ensemble)", seed="ens"))
        windows.append({"agent": f"{name} (ensemble)", "seed": "ens", **window_summary(h, RALLY_START, RALLY_END)})
    bh_cfg = ExperimentConfig(name="bh", description="")
    test, _ = deploy_test_frame(bh_cfg)
    positions = list(bh_cfg.positions)
    h = _replay(ConstantPositionAgent(positions.index(1)), test, positions, initial=1)
    curves["buy & hold"] = [h]
    ens_rows.append({"agent": "buy & hold", "seed": "-", **summarize(h)})
    regimes.append(regime_table(h).reset_index().assign(agent="buy & hold", seed="-"))
    windows.append({"agent": "buy & hold", "seed": "-", **window_summary(h, RALLY_START, RALLY_END)})

    plot_test_equity(curves, WF_DIR / "figures" / "test_equity_v2.png")
    per_seed = pd.DataFrame(rows)
    single = pd.DataFrame(ens_rows)
    regimes_df = pd.concat(regimes, ignore_index=True)
    windows_df = pd.DataFrame(windows)
    per_seed.to_csv(EVAL_DIR / "robustness_metrics.csv", index=False)
    single.to_csv(EVAL_DIR / "robustness_ensembles.csv", index=False)
    regimes_df.to_csv(EVAL_DIR / "robustness_regimes.csv", index=False)
    windows_df.to_csv(EVAL_DIR / "robustness_rally.csv", index=False)
    audit = normalization_audit(names[-1], root)
    (EVAL_DIR / "robustness_normalization_audit.json").write_text(json.dumps(audit, indent=2))
    out_md.write_text(render(names, episodes, per_seed, single, regimes_df, windows_df, audit, baseline))
    return {"audit": audit}


def plot_test_equity(curves: dict[str, list[pd.DataFrame]], path: Path) -> None:
    """Capital cumulé sur le test : ensembles (traits), plage min-max des seeds (bande), buy & hold."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .report import MUTED, PALETTE, TEXT, _style

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    names = [k for k in curves if not k.endswith("(ensemble)") and k != "buy & hold"]
    for i, name in enumerate(names):
        dates = pd.to_datetime(curves[name][0]["date"])
        values = np.array([h["valuation"].to_numpy() / h["valuation"].iloc[0] - 1 for h in curves[name]])
        ax.fill_between(dates, values.min(axis=0), values.max(axis=0), color=PALETTE[i], alpha=0.12, linewidth=0)
        ens = curves[f"{name} (ensemble)"][0]
        ax.plot(dates, ens["valuation"] / ens["valuation"].iloc[0] - 1, color=PALETTE[i], linewidth=2,
                label=f"{name} ensemble (band: seed range)")
    bh = curves["buy & hold"][0]
    ax.plot(pd.to_datetime(bh["date"]), bh["valuation"] / bh["valuation"].iloc[0] - 1, color=MUTED, linewidth=2,
            linestyle="--", label="buy & hold")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Test period (2026-08-17 to 2026-09-17), v2 walk-forward protocol, evaluated once",
                 fontsize=10, loc="left", color=TEXT)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    _style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def normalization_audit(name: str, root: Path = WF_DIR) -> dict:
    """Le scaler de déploiement n'utilise que 2025-08-17 -> 2026-08-17 ; features du test causales."""
    cfg = ExperimentConfig.load(next((root / name / "deploy").glob("seed_*")) / "config.json")
    deploy = make_folds("deploy")[0]
    test, scaler = deploy_test_frame(cfg)
    raw = history()
    cols = [c for c in feature_columns(test)]
    perturbed = raw.copy()
    perturbed.loc[perturbed.index >= EVAL_START, ["open", "high", "low", "close", "volume"]] *= 1.5
    feats_p = add_features(perturbed, cfg.feature_set)
    train_p = feats_p.loc[(feats_p.index >= deploy.train_start) & (feats_p.index < EVAL_START)]
    frames_p = [train_p]
    if cfg.mirror_augment:
        from .features import mirror_prices

        fm = add_features(mirror_prices(perturbed), cfg.feature_set)
        frames_p.append(fm.loc[(fm.index >= deploy.train_start) & (fm.index < EVAL_START)])
    gap_scaler = 0.0
    if scaler is not None:
        sp = FeatureScaler().fit(pd.concat(frames_p))
        gap_scaler = max(max(abs(sp.mean[k] - scaler.mean[k]), abs(sp.std[k] - scaler.std[k])) for k in sp.mean)
    gaps = []
    for t in test.index:
        prefix = add_features(raw.loc[raw.index <= t], cfg.feature_set).iloc[[-1]]
        row = scaler.transform(prefix) if scaler is not None else prefix
        gaps.append(float(np.abs(row[cols].to_numpy() - test.loc[[t], cols].to_numpy()).max()))
    # Les features du test sont identiques à celles du protocole principal (même source Binance).
    from .data import load_market_data

    legacy = add_features(load_market_data(1), cfg.feature_set)
    legacy_test = legacy.loc[(legacy.index >= EVAL_START) & (legacy.index < EVAL_END), cols]
    unscaled = features_for(cfg.feature_set, False)
    unscaled_test = unscaled.loc[(unscaled.index >= EVAL_START) & (unscaled.index < EVAL_END), cols]
    return {
        "experiment": name, "normalize": cfg.normalize, "mirror_augment": cfg.mirror_augment,
        "scaler_fit_window": f"{deploy.train_start:%Y-%m-%d} -> {EVAL_START:%Y-%m-%d} (exclusive) UTC",
        "scaler_gap_when_test_ohlcv_x1.5": gap_scaler,
        "test_hours_prefix_checked": len(gaps), "test_prefix_max_gap": max(gaps),
        "test_features_vs_legacy_pipeline_max_gap": float(np.abs(unscaled_test.to_numpy() - legacy_test.to_numpy()).max()),
    }


def render(names, episodes, per_seed, single, regimes, windows, audit, baseline) -> str:
    cols = [("return", "Rendement", True), ("sharpe", "Sharpe", False), ("max_drawdown", "Drawdown max", True),
            ("net_exposure", "Expo. nette", False), ("gross_exposure", "Expo. brute", False),
            ("time_long", "% long", True), ("time_short", "% short", True), ("time_flat", "% flat", True),
            ("trades", "Trades", False), ("turnover", "Turnover", False), ("pnl_per_trade_usd", "PnL/trade ($)", False),
            ("contrib_long", "Contrib. long", True), ("contrib_short", "Contrib. short", True)]
    final = names[-1]
    n_seeds = {n: int((per_seed.agent == n).sum()) for n in names}
    lines = [
        "# Analyse de robustesse sur le test — protocole walk-forward (v2)",
        "",
        "Générée par `uv run reinforcement-learning wf-final` après le choix final. Le test n'a servi à aucune",
        "décision (configuration et nombres d'épisodes lus dans `results/walkforward/final_decision.json`).",
        "Analyse v1 (protocole à fenêtre de validation unique) conservée dans `eval/v1/`.",
        "",
        "## Définitions",
        "",
        f"- **Baseline** = configuration `{baseline}` (DQN du TD3, features brutes du notebook, positions",
        "  [−1, 0, 0.5, 1, 2], récompense log-rendement brute), même protocole que la finale : nombre d'épisodes",
        f"  figé par le walk-forward ({episodes[baseline]}), ré-entraînée sur 2025-08-17 → 2026-08-17, {n_seeds[baseline]} seeds.",
        f"- **Agent final** = `{final}` ({episodes[final]} épisodes), même fenêtre, {n_seeds[final]} seeds ; **agent soumis**",
        f"  = ensemble des {n_seeds[final]} seeds (moyenne des Q), `models/final/`.",
        "- Autres configurations rapportées pour contexte : " + ", ".join(f"`{n}` (e* = {episodes[n]})" for n in names[1:-1]) + ".",
        "- Rejeu glouton, position initiale 0. Moyenne ± écart-type entre seeds [IC 95 % bootstrap].",
        "",
        "## 1. Synthèse test (2026-08-17 → 2026-09-17)",
        "",
        "| Métrique | " + " | ".join(f"`{n}` ({n_seeds[n]} seeds)" for n in names) + " | " + " | ".join(f"`{n}` ensemble" for n in names) + " | Buy & hold |",
        "|---" * (2 * len(names) + 2) + "|",
    ]
    for c, label, pct in cols:
        cells = [fmt_ci(per_seed.loc[per_seed.agent == n, c], pct) for n in names]
        for n in names:
            v = single.loc[single.agent == f"{n} (ensemble)", c].iloc[0]
            cells.append(fmt_pct(v) if pct else f"{v:.2f}")
        v = single.loc[single.agent == "buy & hold", c].iloc[0]
        cells.append(fmt_pct(v) if pct else ("n/a" if pd.isna(v) else f"{v:.2f}"))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    fin, base = per_seed[per_seed.agent == final]["return"], per_seed[per_seed.agent == baseline]["return"]
    lo, hi = bootstrap_diff_ci(fin.to_numpy(), base.to_numpy())
    verdict = ("**L'agent final sous-performe la baseline en moyenne sur les seeds : l'amélioration n'est pas validée sur le test.**"
               if fin.mean() < base.mean() else
               "L'agent final fait mieux que la baseline en moyenne sur les seeds ; l'écart doit être lu avec son IC.")
    lines += ["", f"Écart final − baseline (moyenne des seeds) : {fmt_pct(fin.mean() - base.mean())} (IC 95 % [{fmt_pct(lo)} ; {fmt_pct(hi)}]). {verdict}", ""]

    lines += ["## 2. Résultats par seed", ""]
    for n in names:
        d = per_seed[per_seed.agent == n]
        lines += [f"### `{n}`", "", "| seed | " + " | ".join(lbl for _, lbl, _ in cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for _, r in d.iterrows():
            lines.append(f"| {r['seed']} | " + " | ".join(fmt_pct(r[c]) if p else f"{r[c]:.2f}" for c, _, p in cols) + " |")
        lines.append("")

    lines += ["## 3. Performance par régime journalier (jour up/down si |log-rendement du marché| > 1 %)", "",
              "| Agent | Régime | Jours | Marché (log) | Agent (log) | Expo. nette | Contrib. short |", "|---|---|---|---|---|---|---|"]
    for agent in [*names, *[f"{n} (ensemble)" for n in names], "buy & hold"]:
        r = regimes[regimes.agent == agent]
        for regime in ("up", "range", "down"):
            g = r[r.regime == regime]
            if g.empty:
                continue
            agent_cell = fmt_ci(g["agent_logret"]) if len(g) > 1 else fmt_pct(g["agent_logret"].iloc[0])
            lines.append(f"| {agent} | {regime} | {int(g['days'].iloc[0])} | {fmt_pct(g['market_logret'].iloc[0])} | "
                         f"{agent_cell} | {g['net_exposure'].mean():+.2f} | {fmt_pct(g['contrib_short'].mean())} |")
    lines += ["", f"## 4. Hausse du {RALLY_START:%Y-%m-%d} au 2026-08-21 inclus", "",
              "| Agent | Marché (log) | Agent (log) | Contrib. short | Contrib. long | % short | Expo. nette | Trades |",
              "|---|---|---|---|---|---|---|---|"]
    for agent in [*names, *[f"{n} (ensemble)" for n in names], "buy & hold"]:
        w = windows[windows.agent == agent]
        agent_cell = fmt_ci(w["agent_logret"]) if len(w) > 1 else fmt_pct(w["agent_logret"].iloc[0])
        lines.append(f"| {agent} | {fmt_pct(w['market_logret'].iloc[0])} | {agent_cell} | {fmt_pct(w['contrib_short'].mean())} | "
                     f"{fmt_pct(w['contrib_long'].mean())} | {fmt_pct(w['time_short'].mean(), 0)} | {w['net_exposure'].mean():+.2f} | "
                     f"{w['trades'].mean():.1f} |")
    lines += ["", "## 5. Audit de normalisation (agent final)", "", "```json", json.dumps(audit, indent=2), "```", "",
              "- `scaler_gap_when_test_ohlcv_x1.5` = 0 : multiplier les prix du test par 1.5 ne change pas le scaler.",
              "- `test_prefix_max_gap` = 0 : pour chaque heure du test, les features recalculées avec les seules données",
              "  disponibles jusqu'à cette heure sont identiques à celles de l'évaluation.",
              "- `test_features_vs_legacy_pipeline_max_gap` = 0 : l'historique étendu (trous comblés avant 2023-08) ne modifie",
              "  pas les features du test.", ""]
    return "\n".join(lines)
