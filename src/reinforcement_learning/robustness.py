"""Analyse de robustesse a posteriori : baseline vs agent final vs buy & hold.

Aucune sélection ni modification de modèle : on rejoue des checkpoints déjà choisis sur la
validation (`best.pt`) et on décompose leur comportement sur le test et par régime de marché.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .agent import DQNAgent
from .config import EVAL_START, TRADING_FEES, V1_EVAL_DIR, V1_MODEL_DIR, VAL_START, ExperimentConfig
from .data import load_market_data, split_data, train_start
from .env import make_env
from .evaluation import HOURS_PER_YEAR, ConstantPositionAgent, max_drawdown, run_episode
from .features import FeatureScaler, add_features, feature_columns
from .report import seed_dirs, select_final_run
from .train import prepare_data

BASELINE_EXP = "baseline"
FINAL_EXP = "p4_turn10"
# Hausse du 19 au 21 août inclus (dates TradingEnv : heure d'ouverture UTC sans fuseau).
RALLY_START = pd.Timestamp("2026-08-19 00:00")
RALLY_END = pd.Timestamp("2026-08-22 00:00")
# Régime journalier : jour haussier / baissier si |rendement du marché du jour| > 1 %.
DAY_THRESHOLD = np.log(1.01)
SPLITS = ("train", "val", "test")


def step_frame(history: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par intervalle horaire (t-1, t] : position détenue, log-rendements agent / marché."""
    h = history.copy()
    h["date"] = pd.to_datetime(h["date"])
    h["port_logret"] = np.log(h["valuation"]).diff()
    h["mkt_logret"] = np.log(h["close"]).diff()
    # La ligne t de l'historique porte la position tenue entre t-1 et t ; la ligne 0 = position initiale.
    h["prev_position"] = h["position"].shift(1)
    return h.iloc[1:].reset_index(drop=True)


def side(position: pd.Series) -> pd.Series:
    return np.sign(position).map({1.0: "long", -1.0: "short", 0.0: "flat"})


def summarize(history: pd.DataFrame) -> dict:
    """Métriques d'un épisode ; contributions additives en log-rendement par côté (long/short/flat)."""
    steps = step_frame(history)
    valuation = history["valuation"].to_numpy(dtype=float)
    lr = steps["port_logret"]
    position = steps["position"]
    traded = position != steps["prev_position"]
    trades = int(traded.sum())
    pnl = float(valuation[-1] - valuation[0])
    # Segments = périodes entre deux changements de position (un « trade » ouvre un segment).
    segment_returns = lr.groupby(traded.cumsum()).sum()
    sides = side(position)
    metrics = {
        "return": float(valuation[-1] / valuation[0] - 1),
        "market_return": float(history["close"].iloc[-1] / history["close"].iloc[0] - 1),
        "sharpe": float(lr.mean() / lr.std() * np.sqrt(HOURS_PER_YEAR)) if lr.std() > 0 else 0.0,
        "max_drawdown": max_drawdown(valuation),
        "net_exposure": float(position.mean()),
        "gross_exposure": float(position.abs().mean()),
        "time_long": float((sides == "long").mean()),
        "time_short": float((sides == "short").mean()),
        "time_flat": float((sides == "flat").mean()),
        "trades": trades,
        "turnover": float((position - steps["prev_position"]).abs().sum()),
        "fees_logret_est": float(-(position - steps["prev_position"]).abs().sum() * TRADING_FEES),
        "pnl_usd": pnl,
        "pnl_per_trade_usd": pnl / trades if trades else np.nan,
        "mean_segment_logret": float(segment_returns.mean()),
        "segment_win_rate": float((segment_returns > 0).mean()),
        "total_logret": float(lr.sum()),
    }
    for name in ("long", "short", "flat"):
        metrics[f"contrib_{name}"] = float(lr[sides == name].sum())
    return metrics


def regime_table(history: pd.DataFrame) -> pd.DataFrame:
    """Performance conditionnelle au régime journalier du marché (descriptif, a posteriori)."""
    steps = step_frame(history)
    day = steps["date"].dt.floor("D")
    day_market = steps.groupby(day)["mkt_logret"].transform("sum")
    steps["regime"] = np.select([day_market > DAY_THRESHOLD, day_market < -DAY_THRESHOLD], ["up", "down"], "range")
    sides = side(steps["position"])
    rows = []
    for regime, g in steps.groupby("regime"):
        s = sides.loc[g.index]
        rows.append({
            "regime": regime,
            "days": g["date"].dt.floor("D").nunique(),
            "hours": len(g),
            "market_logret": g["mkt_logret"].sum(),
            "agent_logret": g["port_logret"].sum(),
            "net_exposure": g["position"].mean(),
            "time_short": (s == "short").mean(),
            "contrib_short": g.loc[s == "short", "port_logret"].sum(),
        })
    return pd.DataFrame(rows).set_index("regime")


def window_summary(history: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Comportement sur une fenêtre [start, end) : rendements, exposition, contribution du short."""
    steps = step_frame(history)
    g = steps[(steps["date"] >= start) & (steps["date"] < end)]
    s = side(g["position"])
    return {
        "hours": len(g),
        "market_logret": g["mkt_logret"].sum(),
        "agent_logret": g["port_logret"].sum(),
        "net_exposure": g["position"].mean(),
        "time_short": (s == "short").mean(),
        "time_long": (s == "long").mean(),
        "contrib_short": g.loc[s == "short", "port_logret"].sum(),
        "contrib_long": g.loc[s == "long", "port_logret"].sum(),
        "trades": int((g["position"] != g["prev_position"]).sum()),
    }


@dataclass
class AgentRun:
    """Un agent rejoué sur train / validation / test (position initiale 0, glouton)."""

    label: str
    experiment: str
    seed: int | None
    histories: dict[str, pd.DataFrame]


def replay_run(run: Path) -> AgentRun:
    cfg = ExperimentConfig.load(run / "config.json")
    data = prepare_data(cfg)
    agent = DQNAgent.load(run / "best.pt")
    positions = list(cfg.positions)
    frames = {"train": data.splits.train, "val": data.splits.val, "test": data.splits.test}
    histories = {
        split: run_episode(agent, make_env(frame, positions, initial_position=0), positions).history
        for split, frame in frames.items()
    }
    return AgentRun(cfg.name, cfg.name, int(run.name.split("_")[1]), histories)


def replay_buy_and_hold() -> AgentRun:
    cfg = ExperimentConfig(name="buy_and_hold", description="")
    data = prepare_data(cfg)
    positions = list(cfg.positions)
    agent = ConstantPositionAgent(positions.index(1))
    frames = {"train": data.splits.train, "val": data.splits.val, "test": data.splits.test}
    histories = {
        split: run_episode(agent, make_env(frame, positions, initial_position=1), positions).history
        for split, frame in frames.items()
    }
    return AgentRun("buy & hold", "buy_and_hold", None, histories)


def bootstrap_ci(values: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """IC à 95 % de la moyenne par bootstrap percentile (seed fixe)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """IC à 95 % de mean(a) - mean(b), rééchantillonnage indépendant des deux groupes."""
    rng = np.random.default_rng(seed)
    ma = rng.choice(a, size=(n_boot, len(a)), replace=True).mean(axis=1)
    mb = rng.choice(b, size=(n_boot, len(b)), replace=True).mean(axis=1)
    return float(np.percentile(ma - mb, 2.5)), float(np.percentile(ma - mb, 97.5))


def normalization_audit(cfg: ExperimentConfig) -> dict:
    """Vérifie que les features et la normalisation du test n'utilisent aucune information future."""
    raw = load_market_data(cfg.history_years)
    data = prepare_data(cfg, raw)
    cols = [c for c in feature_columns(data.splits.test) if not c.startswith("dynamic")]
    saved = FeatureScaler.load(V1_MODEL_DIR / "scaler.json")
    start = train_start(cfg.history_years)

    def fit_from(raw_frame: pd.DataFrame) -> FeatureScaler:
        feats = add_features(raw_frame, cfg.feature_set)
        return FeatureScaler().fit(feats.loc[(feats.index >= start) & (feats.index < VAL_START)])

    def scaler_gap(a: FeatureScaler, b: FeatureScaler) -> float:
        return max(max(abs(a.mean[k] - b.mean[k]), abs(a.std[k] - b.std[k])) for k in a.mean)

    # 1) Aucune donnée de validation/test disponible : le scaler doit être identique.
    no_future = fit_from(raw.loc[raw.index < VAL_START])
    # 2) Test perturbé (+50 % sur OHLCV) : scaler, features train et validation inchangés.
    perturbed = raw.copy()
    perturbed.loc[perturbed.index >= EVAL_START, ["open", "high", "low", "close", "volume"]] *= 1.5
    pert_scaler = fit_from(perturbed)
    feats, pert_feats = add_features(raw, cfg.feature_set), add_features(perturbed, cfg.feature_set)
    before_test = feats.index < EVAL_START
    pre_test_gap = float(np.abs(feats.loc[before_test, cols].to_numpy() - pert_feats.loc[before_test, cols].to_numpy()).max())
    # 3) Causalité heure par heure : la feature normalisée de l'heure t calculée avec les données
    #    tronquées à t (incluse) est identique à celle calculée avec toute la période de test.
    full_test = data.splits.test[cols]
    gaps = []
    for t in full_test.index:
        prefix = add_features(raw.loc[raw.index <= t], cfg.feature_set).iloc[[-1]]
        row = saved.transform(prefix)[cols].to_numpy() if cfg.normalize else prefix[cols].to_numpy()
        gaps.append(float(np.abs(row - full_test.loc[[t]].to_numpy()).max()))
    n_train = int(((feats.index >= start) & (feats.index < VAL_START)).sum())
    return {
        "feature_set": cfg.feature_set,
        "normalize": cfg.normalize,
        "scaler_fit_rows": n_train,
        "scaler_fit_period": f"{start:%Y-%m-%d %H:%M} -> {VAL_START:%Y-%m-%d %H:%M} (exclusive) UTC",
        # Ré-estimation sur le split train *brut* (les splits de `prepare_data` sont déjà normalisés).
        "saved_vs_refit_train_gap": scaler_gap(saved, FeatureScaler().fit(split_data(feats, cfg.history_years, check=False).train)),
        "saved_vs_no_future_data_gap": scaler_gap(saved, no_future),
        "saved_vs_perturbed_test_gap": scaler_gap(saved, pert_scaler),
        "pre_test_features_gap_when_test_perturbed": pre_test_gap,
        "test_hours_checked_prefix": len(gaps),
        "test_prefix_max_gap": max(gaps),
    }


# ----------------------------------------------------------------------------- rendu
def fmt_pct(x: float, digits: int = 1) -> str:
    return "n/a" if pd.isna(x) else f"{100 * x:+.{digits}f} %"


def fmt_ci(values: pd.Series, pct: bool = True, digits: int = 1) -> str:
    lo, hi = bootstrap_ci(values.to_numpy())
    f = (lambda v: f"{100 * v:+.{digits}f}") if pct else (lambda v: f"{v:.{digits}f}")
    unit = " %" if pct else ""
    return f"{f(values.mean())} ± {100 * values.std() if pct else values.std():.{digits}f}{unit} [{f(lo)} ; {f(hi)}]"


METRIC_COLS = [
    ("return", "Rendement", True), ("sharpe", "Sharpe", False), ("max_drawdown", "Drawdown max", True),
    ("net_exposure", "Exposition nette", False), ("gross_exposure", "Exposition brute", False),
    ("time_long", "% long", True), ("time_short", "% short", True), ("time_flat", "% flat", True),
    ("trades", "Trades", False), ("pnl_per_trade_usd", "PnL/trade ($)", False),
    ("contrib_long", "Contrib. long (log)", True), ("contrib_short", "Contrib. short (log)", True),
]


def _seed_table(df: pd.DataFrame) -> str:
    header = "| seed | " + " | ".join(label for _, label, _ in METRIC_COLS) + " |"
    sep = "|---" * (len(METRIC_COLS) + 1) + "|"
    lines = [header, sep]
    for _, r in df.iterrows():
        cells = [fmt_pct(r[c]) if p else f"{r[c]:.2f}" for c, _, p in METRIC_COLS]
        lines.append(f"| {int(r['seed'])} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_robustness(out_md: Path = V1_EVAL_DIR / "robustness_analysis.md") -> dict:
    """Rejoue les agents, calcule toutes les métriques et écrit le rapport + CSV associés."""
    runs = [replay_run(d) for exp in (BASELINE_EXP, FINAL_EXP) for d in seed_dirs(exp)]
    bh = replay_buy_and_hold()
    final_run = select_final_run(FINAL_EXP)
    baseline_ref = select_final_run(BASELINE_EXP)

    rows, regimes, windows = [], [], []
    for run in [*runs, bh]:
        for split in SPLITS:
            rows.append({"agent": run.label, "seed": run.seed, "split": split, **summarize(run.histories[split])})
        reg = regime_table(run.histories["test"]).reset_index()
        regimes.append(reg.assign(agent=run.label, seed=run.seed))
        windows.append({"agent": run.label, "seed": run.seed, **window_summary(run.histories["test"], RALLY_START, RALLY_END)})
    metrics = pd.DataFrame(rows)
    regimes_df = pd.concat(regimes, ignore_index=True)
    windows_df = pd.DataFrame(windows)
    metrics.to_csv(V1_EVAL_DIR / "robustness_metrics.csv", index=False)
    regimes_df.to_csv(V1_EVAL_DIR / "robustness_regimes.csv", index=False)
    windows_df.to_csv(V1_EVAL_DIR / "robustness_rally.csv", index=False)
    audit = normalization_audit(ExperimentConfig.load(V1_MODEL_DIR / "config.json"))
    (V1_EVAL_DIR / "robustness_normalization_audit.json").write_text(json.dumps(audit, indent=2))

    test = metrics[metrics.split == "test"]
    base, fin = test[test.agent == BASELINE_EXP], test[test.agent == FINAL_EXP]
    bh_test = test[test.agent == "buy & hold"].iloc[0]
    diff = fin["return"].mean() - base["return"].mean()
    diff_ci = bootstrap_diff_ci(fin["return"].to_numpy(), base["return"].to_numpy())
    welch_t = diff / np.sqrt(fin["return"].var() / len(fin) + base["return"].var() / len(base))
    summary = {
        "baseline_mean_test_return": float(base["return"].mean()),
        "final_config_mean_test_return": float(fin["return"].mean()),
        "final_minus_baseline": float(diff),
        "final_minus_baseline_ci95": diff_ci,
        "welch_t": float(welch_t),
        "final_submitted_seed": int(final_run.name.split("_")[1]),
        "baseline_reference_seed": int(baseline_ref.name.split("_")[1]),
        "buy_and_hold_test_return": float(bh_test["return"]),
    }
    out_md.write_text(render_markdown(metrics, regimes_df, windows_df, audit, summary))
    print(json.dumps(summary, indent=2))
    return summary


def render_markdown(metrics, regimes, windows, audit, s) -> str:
    test = metrics[metrics.split == "test"]
    base, fin = test[test.agent == BASELINE_EXP], test[test.agent == FINAL_EXP]
    bh = test[test.agent == "buy & hold"].iloc[0]
    sub = fin[fin.seed == s["final_submitted_seed"]].iloc[0]
    ref = base[base.seed == s["baseline_reference_seed"]].iloc[0]
    underperforms = s["final_config_mean_test_return"] < s["baseline_mean_test_return"]
    lines = [
        "# Analyse de robustesse (a posteriori, sans sélection)",
        "",
        "Générée par `uv run reinforcement-learning robustness` (`src/reinforcement_learning/robustness.py`).",
        "Aucun modèle n'a été modifié ni choisi à partir du test : on rejoue les checkpoints `best.pt` déjà",
        "sélectionnés sur la validation. Données brutes : `eval/v1/robustness_metrics.csv`,",
        "`eval/v1/robustness_regimes.csv`, `eval/v1/robustness_rally.csv`, `eval/v1/robustness_normalization_audit.json`.",
        "",
        "## Définitions",
        "",
        "- **Baseline** = configuration `baseline` du registre : DQN du TD3 (MLP 64×64, ReLU, MSE, Adam",
        "  lr 1e-4, γ 0.99, batch 64, buffer 50 000, réseau cible synchronisé toutes les 250 mises à jour,",
        "  ε 1 → 0.01 avec décroissance ×0.85 par épisode, 1 000 transitions avant apprentissage), 5 features",
        "  brutes du notebook (non normalisées) + 2 features dynamiques, positions [−1, 0, 0.5, 1, 2],",
        "  récompense = log-rendement de l'environnement (sans mise à l'échelle ni pénalité), 30 épisodes",
        "  complets sur 2025-08-17 → 2026-06-17. Pour chaque seed (0-9), checkpoint au meilleur rendement de",
        f"  validation. Baseline « de référence » (même règle que l'agent soumis) : seed {s['baseline_reference_seed']}.",
        "- **Agent final** = configuration `p4_turn10` (baseline + z-score des features ajusté sur le train +",
        "  récompense ×100 + pénalité de rotation 0.10 % × |Δposition|), 10 seeds ; **agent soumis** = seed",
        f"  {s['final_submitted_seed']} (`models/v1_final/`).",
        "- **Buy & hold** = position 1 constante (déterministe : pas d'écart-type).",
        "- Rejeu glouton avec position initiale 0 (le CSV officiel tire la position initiale au hasard :",
        "  écart ≤ 1.2 point). Écarts-types = entre seeds ; IC 95 % = bootstrap percentile de la moyenne",
        "  (10 000 tirages, seed 0) — avec n = 10, ces IC sont indicatifs.",
        "- Contributions long/short : somme des log-rendements horaires du portefeuille pendant les heures",
        "  où la position tenue est > 0 / < 0 (décomposition additive exacte du log-rendement total).",
        "- PnL/trade = PnL total en $ (capital initial 1 000 $) / nombre de changements de position.",
        "",
        "## 1. Test (2026-08-17 → 2026-09-17) — synthèse",
        "",
        "Format : moyenne ± écart-type [IC 95 %] sur 10 seeds.",
        "",
        ("| Métrique | Baseline (10 seeds) | Agent final `p4_turn10` (10 seeds) | Agent soumis (seed "
        f"{s['final_submitted_seed']}) | Buy & hold |"),
        "|---|---|---|---|---|",
    ]
    for col, label, pct in METRIC_COLS:
        sub_v = fmt_pct(sub[col]) if pct else f"{sub[col]:.2f}"
        bh_v = fmt_pct(bh[col]) if pct else ("n/a" if pd.isna(bh[col]) else f"{bh[col]:.2f}")
        lines.append(f"| {label} | {fmt_ci(base[col], pct)} | {fmt_ci(fin[col], pct)} | {sub_v} | {bh_v} |")
    lo, hi = s["final_minus_baseline_ci95"]
    lines += [
        "",
        (f"**Écart agent final − baseline (rendement test moyen)** : {fmt_pct(s['final_minus_baseline'])} "
        f"(IC 95 % bootstrap [{fmt_pct(lo)} ; {fmt_pct(hi)}], t de Welch = {s['welch_t']:.2f})."),
        "",
    ]
    if underperforms:
        lines += [
            "> **L'amélioration n'est pas validée sur le test** : la configuration finale sous-performe la",
            (f"> baseline en moyenne sur les seeds ({fmt_pct(s['final_config_mean_test_return'])} contre "
            f"{fmt_pct(s['baseline_mean_test_return'])}). Le gain mesuré en validation ne se transfère pas."),
            f"> La comparaison agent soumis (seed {s['final_submitted_seed']}, {fmt_pct(sub['return'])}) vs baseline de référence",
            f"> (seed {s['baseline_reference_seed']}, {fmt_pct(ref['return'])}) est favorable mais repose sur un seul tirage par",
            "> configuration et ne doit pas être présentée comme une validation.",
            "",
        ]
    lines += ["## 2. Résultats par seed (test)", "", "### Baseline", "", _seed_table(base), "",
              "### Agent final `p4_turn10`", "", _seed_table(fin), ""]

    # Régimes au niveau des périodes.
    lines += ["## 3. Sensibilité au régime", "", "### 3.1 Par période (régime de marché global)", "",
              "| Période | Marché | Baseline | Agent final | Buy & hold | % short baseline | % short final |",
              "|---|---|---|---|---|---|---|"]
    for split in SPLITS:
        m = metrics[metrics.split == split]
        b, f = m[m.agent == BASELINE_EXP], m[m.agent == FINAL_EXP]
        h = m[m.agent == "buy & hold"].iloc[0]
        lines.append(
            f"| {split} | {fmt_pct(h['market_return'])} | {fmt_ci(b['return'])} | {fmt_ci(f['return'])} | "
            f"{fmt_pct(h['return'])} | {fmt_pct(b['time_short'].mean(), 0)} | {fmt_pct(f['time_short'].mean(), 0)} |"
        )
    lines += ["", "Le rendement « train » est obtenu en rejouant la politique gloutonne sur la période",
              "d'entraînement elle-même (mesure de mémorisation, pas de généralisation).", ""]

    # Régimes journaliers dans le test.
    lines += ["### 3.2 Par régime journalier sur le test",
              "",
              "Jour « up » / « down » si le log-rendement du marché du jour UTC dépasse ±1 %, « range » sinon.",
              "Log-rendements cumulés sur les heures du régime (moyenne ± écart-type entre seeds).", "",
              "| Régime | Jours | Marché (log) | Baseline (log) | Final (log) | B&H (log) | Expo. nette baseline | Expo. nette final | Contrib. short baseline | Contrib. short final |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for regime in ("up", "range", "down"):
        r = regimes[regimes.regime == regime]
        if r.empty:
            continue
        b, f, h = r[r.agent == BASELINE_EXP], r[r.agent == FINAL_EXP], r[r.agent == "buy & hold"].iloc[0]
        lines.append(
            f"| {regime} | {int(h['days'])} | {fmt_pct(h['market_logret'])} | {fmt_ci(b['agent_logret'])} | "
            f"{fmt_ci(f['agent_logret'])} | {fmt_pct(h['agent_logret'])} | {b['net_exposure'].mean():+.2f} | "
            f"{f['net_exposure'].mean():+.2f} | {fmt_pct(b['contrib_short'].mean())} | {fmt_pct(f['contrib_short'].mean())} |"
        )

    # Hausse du 19 au 21 août.
    w = windows
    wb, wf = w[w.agent == BASELINE_EXP], w[w.agent == FINAL_EXP]
    wh = w[w.agent == "buy & hold"].iloc[0]
    ws = wf[wf.seed == s["final_submitted_seed"]].iloc[0]
    fin_total = fin["total_logret"]
    lines += [
        "",
        "## 4. Contribution des positions courtes",
        "",
        "### 4.1 Sur tout le test",
        "",
        f"- Agent final : log-rendement total {fmt_ci(fin_total)}, dont short {fmt_ci(fin['contrib_short'])},",
        f"  long {fmt_ci(fin['contrib_long'])} (flat = 0 par construction, hors frais d'entrée).",
        f"- Baseline : total {fmt_ci(base['total_logret'])}, dont short {fmt_ci(base['contrib_short'])},",
        f"  long {fmt_ci(base['contrib_long'])}.",
        (f"- Agent soumis (seed {s['final_submitted_seed']}) : total {fmt_pct(sub['total_logret'])}, short "
        f"{fmt_pct(sub['contrib_short'])}, long {fmt_pct(sub['contrib_long'])}, {fmt_pct(sub['time_short'], 0)} du temps à découvert."),
        "",
        f"### 4.2 Hausse du {RALLY_START:%Y-%m-%d} au 2026-08-21 inclus ({int(wh['hours'])} h)",
        "",
        "| Agent | Marché (log) | Agent (log) | Contrib. short | Contrib. long | % short | Expo. nette | Trades |",
        "|---|---|---|---|---|---|---|---|",
        (f"| Baseline (10 seeds) | {fmt_pct(wh['market_logret'])} | {fmt_ci(wb['agent_logret'])} | {fmt_ci(wb['contrib_short'])} | "
        f"{fmt_ci(wb['contrib_long'])} | {fmt_pct(wb['time_short'].mean(), 0)} | {wb['net_exposure'].mean():+.2f} | {wb['trades'].mean():.1f} |"),
        (f"| Agent final (10 seeds) | {fmt_pct(wh['market_logret'])} | {fmt_ci(wf['agent_logret'])} | {fmt_ci(wf['contrib_short'])} | "
        f"{fmt_ci(wf['contrib_long'])} | {fmt_pct(wf['time_short'].mean(), 0)} | {wf['net_exposure'].mean():+.2f} | {wf['trades'].mean():.1f} |"),
        (f"| Agent soumis (seed {s['final_submitted_seed']}) | {fmt_pct(wh['market_logret'])} | {fmt_pct(ws['agent_logret'])} | "
        f"{fmt_pct(ws['contrib_short'])} | {fmt_pct(ws['contrib_long'])} | {fmt_pct(ws['time_short'], 0)} | {ws['net_exposure']:+.2f} | {int(ws['trades'])} |"),
        f"| Buy & hold | {fmt_pct(wh['market_logret'])} | {fmt_pct(wh['agent_logret'])} | — | {fmt_pct(wh['contrib_long'])} | 0 % | +1.00 | 0 |",
        "",
        f"Part de la perte totale de l'agent final concentrée sur ces 3 jours : "
        f"{wf['agent_logret'].mean() / fin_total.mean():.0%} (rapport des moyennes de log-rendements)."
        if fin_total.mean() < 0 else "",
        "",
        "## 5. Audit de la normalisation (aucune information future)",
        "",
        f"- Configuration finale : features `{audit['feature_set']}`, normalisation = {audit['normalize']}.",
        f"- Statistiques du scaler estimées sur {audit['scaler_fit_rows']} heures, période {audit['scaler_fit_period']}.",
        f"- Scaler sauvegardé vs ré-estimé sur le split train : écart max {audit['saved_vs_refit_train_gap']:.2e}.",
        (f"- Scaler sauvegardé vs scaler estimé **sans aucune donnée postérieure au 2026-06-17** : écart max "
        f"{audit['saved_vs_no_future_data_gap']:.2e}."),
        f"- Test perturbé (+50 % sur OHLCV) : écart du scaler {audit['saved_vs_perturbed_test_gap']:.2e}, écart des features",
        f"  antérieures au test {audit['pre_test_features_gap_when_test_perturbed']:.2e}.",
        f"- Causalité heure par heure : pour les {audit['test_hours_checked_prefix']} heures du test, les features normalisées",
        "  recalculées avec les seules données disponibles jusqu'à cette heure sont identiques à celles utilisées",
        f"  pendant l'évaluation (écart max {audit['test_prefix_max_gap']:.2e}).",
        "- Conclusion : la normalisation du test n'utilise que des statistiques du train et des fenêtres",
        "  causales ; aucune information future n'entre dans les observations.",
        "",
    ]
    return "\n".join(lines)
