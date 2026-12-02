"""Build the SVG figures of the presentation from the files of the repository (no training, no test access).

Every number drawn here is read from versioned results (`results/`, `eval/`) or from the cached Binance data
(`data/`). Run with `uv run python presentation/make_figures.py`.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
WF = ROOT / "results" / "walkforward"

# Entity colours, identical on every figure (see presentation/travail/03_decoupage.md).
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
BASELINE = "#8a8f98"
V1 = "#f47230"  # p4_turn10, final agent of protocol v1
V2 = "#257de0"  # w6_expcost, final agent of protocol v2
LIGHT = "#d9d9d9"

mpl.rcParams.update(
    {
        "svg.fonttype": "none",
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "sans-serif"],
        "font.size": 17,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK_2,
        "axes.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def save(fig: Figure, name: str) -> None:
    """Write `fig` as a transparent-free SVG in the figures folder."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.svg"
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)
    # Typographic minus sign in text nodes only (paths also contain hyphens).
    svg = path.read_text()
    svg = re.sub(r">([^<>]*)</text>", lambda m: ">" + re.sub(r"-(?=[0-9.])", "\u2212", m.group(1)) + "</text>", svg)
    path.write_text(svg)


def pct(ax: Axes, axis: str = "y", decimals: int = 0) -> None:
    """Format an axis holding fractions as signed percentages."""
    fmt = mpl.ticker.FuncFormatter(lambda v, _: f"{v * 100:+.{decimals}f} %".replace("+0 %", "0 %"))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# --------------------------------------------------------------------------- slides 2 and 8
def price_figures() -> None:
    """BTC close over the v1 split; one version hides the test month, the other reveals it."""
    close = pd.read_pickle(ROOT / "data" / "binance-BTCUSDT-1h-20250810-20260917.pkl")["close"]
    close.index = close.index.tz_localize(None)
    bounds = [pd.Timestamp(d) for d in ("2025-08-17", "2026-06-17", "2026-08-17", "2026-09-17")]
    labels = ["entraînement", "validation", "test"]

    def segment(a: pd.Timestamp, b: pd.Timestamp) -> pd.Series:
        return close[(close.index >= a) & (close.index < b)]

    for reveal in (False, True):
        fig, ax = plt.subplots(figsize=(15, 5.6))
        for i, (a, b) in enumerate(itertools.pairwise(bounds)):
            s = segment(a, b)
            ret = s.iloc[-1] / s.iloc[0] - 1
            if i < 2:
                ax.axvspan(a, b, color="#f4f4f4" if i == 0 else "#eaeaea", lw=0)
            else:
                ax.axvspan(a, b, color="#fde3d6" if reveal else "#f4f4f4", lw=0)
            show = i < 2 or reveal
            if show:
                ax.plot(s.index, s.values, color=INK, lw=1.6)
            value = (f"{ret * 100:+.0f} %", f"{ret * 100:+.1f} %", f"{ret * 100:+.2f} %" if reveal else "?")[i]
            text = f"entraînement · marché {value}" if i == 0 else f"{labels[i]}\n{value}"
            ax.text(
                a + (b - a) / 2,
                117_000,
                text,
                ha="center",
                va="top",
                fontsize=19,
                color=INK,
                linespacing=1.3,
                fontweight="bold" if i == 2 and reveal else "normal",
            )
        ax.set_xlim(bounds[0], bounds[-1])
        ax.set_ylim(55_000, 130_000)
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f} k$"))
        ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%m/%y"))
        ax.grid(axis="x", visible=False)
        fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.10)
        save(fig, "prix_test_revele" if reveal else "prix_test_masque")


# --------------------------------------------------------------------------- slides 4, 5, 7
def runs() -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / "runs.csv")


def dot_plot(names: list[tuple[str, str]], name: str, colors: dict[str, str], bold: set[str]) -> None:
    """Per-seed validation tail returns (dots) and their mean (tick + label), one row per configuration."""
    r = runs()
    fig, ax = plt.subplots(figsize=(11, 0.95 * len(names) + 1.3))
    for row, (exp, label) in enumerate(names):
        y = len(names) - 1 - row
        vals = r.loc[r.experiment == exp, "val_tail_return"].to_numpy()
        color = colors.get(exp, INK)
        ax.scatter(vals, np.full(len(vals), y), s=70, color=color, alpha=0.35, lw=0)
        mean = vals.mean()
        ax.plot([mean, mean], [y - 0.32, y + 0.32], color=color, lw=4, solid_capstyle="round")
        ax.text(
            0.47,
            y,
            f"{mean * 100:+.1f} %",
            va="center",
            ha="right",
            fontsize=19,
            color=INK,
            fontweight="bold" if exp in bold else "normal",
        )
        ax.text(
            -0.42,
            y,
            f"{label}",
            va="center",
            ha="right",
            fontsize=19,
            color=INK,
            fontweight="bold" if exp in bold else "normal",
        )
        ax.text(-0.42, y - 0.36, f"{len(vals)} seeds", va="center", ha="right", fontsize=13, color=INK_2)
    ax.axvline(0, color=INK_2, lw=1)
    ax.set_xlim(-0.40, 0.48)
    ax.set_ylim(-0.7, len(names) - 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    pct(ax, "x")
    ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3])
    ax.set_xlabel("rendement de validation, moyenne des 10 derniers épisodes")
    fig.subplots_adjust(left=0.24, right=0.98, top=0.97, bottom=0.92 / (0.95 * len(names) + 1.3))
    save(fig, name)


def phase_figures() -> None:
    dot_plot(
        [
            ("baseline", "baseline"),
            ("norm", "+ z-score"),
            ("rscale", "+ récompense ×100"),
            ("norm_rscale", "z-score + ×100"),
        ],
        "phase1",
        {"baseline": BASELINE},
        {"norm_rscale"},
    )
    dot_plot(
        [
            ("norm_rscale", "z-score + ×100"),
            ("p2_ddqn", "+ Double DQN"),
            ("p2_huber", "+ Huber"),
            ("p2_extended", "+ 17 features"),
            ("p2_gamma90", "+ γ = 0.9"),
            ("p2_nolev", "+ sans levier"),
        ],
        "phase2",
        {},
        {"norm_rscale"},
    )


def dose_figure() -> None:
    """Turnover penalty dose-response on the v1 validation window."""
    r = runs()
    s = pd.read_csv(ROOT / "results" / "summary.csv").set_index("experiment")
    steps = [
        ("norm_rscale", "0"),
        ("p4_turn02", "0.02 %"),
        ("p3_turnover", "0.05 %"),
        ("p4_turn10", "0.10 %"),
        ("p5_turn20", "0.20 %"),
    ]
    fig, ax = plt.subplots(figsize=(12, 6.2))
    base = r.loc[r.experiment == "baseline", "val_tail_return"].mean()
    ax.axhline(base, color=BASELINE, lw=2)
    ax.text(-0.45, base - 0.012, f"baseline {base * 100:+.1f} %", color=INK_2, va="top", ha="left", fontsize=16)
    for x, (exp, _) in enumerate(steps):
        vals = r.loc[r.experiment == exp, "val_tail_return"].to_numpy()
        color = V1 if exp == "p4_turn10" else INK
        rng = np.random.default_rng(x)
        ax.scatter(x + rng.uniform(-0.08, 0.08, len(vals)), vals, s=60, color=color, alpha=0.35, lw=0)
        mean = vals.mean()
        ax.plot([x - 0.22, x + 0.22], [mean, mean], color=color, lw=4, solid_capstyle="round")
        ax.text(
            x,
            0.30,
            f"{mean * 100:+.1f} %",
            ha="center",
            fontsize=18,
            color=INK,
            fontweight="bold" if exp == "p4_turn10" else "normal",
        )
        trades = int(s.loc[exp, "val_trades_mean"] + 0.5)  # round half up, as in the README
        ax.text(x, -0.215, f"{trades} trades\n{len(vals)} seeds", ha="center", va="top", fontsize=14, color=INK_2)
    ax.set_xticks(range(len(steps)), [label for _, label in steps], fontsize=18)
    ax.set_xlim(-0.5, 5.2)
    ax.set_ylim(-0.31, 0.36)
    pct(ax)
    ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("pénalité de rotation (récompense d'apprentissage, par unité de position échangée)", labelpad=34)
    ax.set_ylabel("validation, 10 derniers épisodes")
    fig.subplots_adjust(left=0.11, right=0.98, top=0.97, bottom=0.2)
    save(fig, "dose")


# --------------------------------------------------------------------------- slide 9
def val_test_figure() -> None:
    """Validation (selected checkpoint) vs test return of the 105 v1 runs."""
    r = pd.read_csv(ROOT / "results" / "runs_with_test.csv")
    corr = r[["val_portfolio_return", "test_portfolio_return"]].corr().iloc[0, 1]
    bench = pd.read_csv(ROOT / "results" / "benchmarks_with_test.csv")
    bh = bench.loc[(bench.split == "test") & (bench.agent == "constant 1"), "portfolio_return"].iloc[0]
    fig, ax = plt.subplots(figsize=(11, 6.4))
    others = r[~r.experiment.isin(["baseline", "p4_turn10"])]
    n_other = others.experiment.nunique()
    ax.scatter(
        others.val_portfolio_return,
        others.test_portfolio_return,
        s=60,
        color="#e2e2e2",
        lw=0,
        label=f"autres runs ({n_other} configurations)",
    )
    for exp, color, label in (("baseline", BASELINE, "baseline"), ("p4_turn10", V1, "finale v1")):
        d = r[r.experiment == exp]
        ax.scatter(
            d.val_portfolio_return,
            d.test_portfolio_return,
            s=80,
            color=color,
            lw=1.5,
            edgecolor="white",
            label=label,
            zorder=3,
        )
    ax.axhline(bh, color=INK, lw=1.5, ls=(0, (5, 4)))
    ax.text(0.585, bh + 0.012, f"buy & hold {bh * 100:+.1f} %", ha="right", va="bottom", fontsize=16, color=INK)
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.text(-0.11, -0.30, f"r = {corr:+.2f}  (n = {len(r)} runs)", ha="left", fontsize=22, color=INK, fontweight="bold")
    ax.set_xlim(-0.12, 0.62)
    ax.set_ylim(-0.33, 0.34)
    pct(ax)
    pct(ax, "x")
    ax.set_xlabel("validation (checkpoint retenu)")
    ax.set_ylabel("test")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=16, handletextpad=0.2)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.9, bottom=0.13)
    save(fig, "val_test")


# --------------------------------------------------------------------------- slide 10
def walkforward_figures() -> None:
    """Walk-forward folds drawn on the BTC log price, built in three steps."""
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from reinforcement_learning.walkforward import make_folds

    close = pd.read_pickle(ROOT / "data" / "binance-BTCUSDT-1h-20200310-20260917-filled.pkl")["close"]
    close = close.resample("1D").last()
    close.index = close.index.tz_localize(None)
    sel = make_folds("selection")
    sec = make_folds("secondary")
    dep = make_folds("deploy")[0]
    test_start, test_end = pd.Timestamp("2026-08-17"), pd.Timestamp("2026-09-17")

    def naive(t: pd.Timestamp) -> pd.Timestamp:
        return t.tz_localize(None) if t.tzinfo else t

    for step in (1, 2, 3):
        fig, (top, ax) = plt.subplots(2, 1, figsize=(16, 7.4), sharex=True, gridspec_kw={"height_ratios": [1, 2.6]})
        top.plot(close.index, close.values, color=INK, lw=1.3)
        top.set_yscale("log")
        top.set_yticks([10_000, 30_000, 100_000], ["10 k$", "30 k$", "100 k$"])
        top.minorticks_off()
        top.grid(axis="x", visible=False)
        rows = 10 + 4 + 1
        h = 0.62

        def bar(
            row: int, a: pd.Timestamp, b: pd.Timestamp, color: str, ax: Axes = ax, rows: int = rows, h: float = h
        ) -> None:
            ax.barh(rows - 1 - row, (naive(b) - naive(a)).days, left=naive(a), height=h, color=color, lw=0)

        for i, f in enumerate(sel):
            bar(i, f.train_start, f.val_start, LIGHT)
            bar(i, f.val_start, f.val_end, V2)
        ax.text(
            naive(sel[0].train_start) - pd.Timedelta(days=20),
            rows - 5.5,
            "10 folds de sélection\n12 mois → 1 mois",
            ha="right",
            va="center",
            fontsize=17,
            color=INK,
        )
        if step >= 2:
            for j, f in enumerate(sec):
                bar(10 + j, f.train_start, f.val_start, LIGHT)
                bar(10 + j, f.val_start, f.val_end, INK)
            ax.text(
                naive(sec[-1].val_end) + pd.Timedelta(days=40),
                rows - 12.5,
                "4 folds vierges\njamais utilisés pour décider",
                ha="left",
                va="center",
                fontsize=17,
                color=INK,
            )
        if step >= 3:
            bar(14, dep.train_start, dep.val_start, LIGHT)
            bar(14, test_start, test_end, "#ec4647")
            ax.text(
                naive(dep.train_start) - pd.Timedelta(days=20),
                0,
                "déploiement → test, évalué une fois",
                ha="right",
                va="center",
                fontsize=17,
                color=INK,
            )
            for a in (top, ax):
                a.axvspan(test_start, test_end, color="#fde3d6", lw=0, zorder=0)
        ax.set_ylim(-0.6, rows - 0.4)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(pd.Timestamp("2020-03-01"), pd.Timestamp("2026-10-15"))
        ax.xaxis.set_major_locator(mpl.dates.YearLocator())
        ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
        fig.subplots_adjust(left=0.05, right=0.99, top=0.98, bottom=0.06, hspace=0.08)
        save(fig, f"walkforward_{step}")


# --------------------------------------------------------------------------- slide 11
def regime_figures() -> None:
    """Mean monthly log-return of each configuration against the market, on the 10 selection folds."""
    pf = pd.read_csv(WF / "selection_per_fold.csv")
    series = [("baseline", BASELINE, "baseline"), ("p4_turn10", V1, "finale v1"), ("w6_expcost", V2, "finale v2")]
    lim = np.array([-0.125, 0.175])
    for step in (1, 2):
        fig, ax = plt.subplots(figsize=(12, 6.6))
        ax.plot(lim, lim, color=INK, lw=1.5, ls=(0, (5, 4)))
        ax.text(lim[1] + 0.004, 0.155, "buy & hold\npente 1", va="center", fontsize=16, color=INK)
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.axvline(0, color=INK_2, lw=0.8)
        for exp, color, label in series:
            if exp == "w6_expcost" and step == 1:
                continue
            d = pf[pf.experiment == exp]
            slope, icpt = np.polyfit(d.market_logret, d.R, 1)
            ax.plot(lim, icpt + slope * lim, color=color, lw=2.5)
            ax.scatter(d.market_logret, d.R, s=90, color=color, lw=1.5, edgecolor="white", zorder=3)
            ys = icpt + slope * lim[1]
            offset = {"baseline": -0.012, "p4_turn10": 0.0, "w6_expcost": 0.0}[exp]
            ax.text(
                lim[1] + 0.004,
                ys + offset,
                f"{label}\npente {slope:.2f}",
                va="center",
                fontsize=16,
                color=INK,
                fontweight="bold" if exp == "w6_expcost" else "normal",
            )
        ax.set_xlim(-0.13, 0.215)
        ax.set_ylim(-0.2, 0.235)
        pct(ax)
        pct(ax, "x")
        ax.set_xlabel("marché sur le mois de validation (log-rendement)")
        ax.set_ylabel("agent (moyenne des 10 seeds)")
        fig.subplots_adjust(left=0.12, right=0.98, top=0.97, bottom=0.13)
        save(fig, f"regime_{step}")


# --------------------------------------------------------------------------- slide 12
def symmetry_figure() -> None:
    """Net exposure on the real validation month vs on its mirror, w6_expcost checkpoints (10 folds × 10 seeds)."""
    sym = pd.read_csv(WF / "selection_symmetry.csv")
    d = sym[sym.experiment == "w6_expcost"]
    corr = np.corrcoef(d.ne_real, d.ne_mirror)[0, 1]
    fig, ax = plt.subplots(figsize=(8.4, 7.4))
    line = np.array([-1.05, 1.05])
    ax.plot(line, -line, color=INK, lw=1.5, ls=(0, (5, 4)))
    ax.text(-0.55, 0.8, "attendu si l'agent\nlisait la direction", fontsize=16, color=INK, va="top")
    ax.scatter(d.ne_real, d.ne_mirror, s=70, color=V2, alpha=0.75, lw=1, edgecolor="white", zorder=3)
    ax.text(
        -0.1,
        -0.97,
        f"observé : r = {corr:+.3f}\n({len(d)} modèles)",
        ha="left",
        va="bottom",
        fontsize=19,
        color=INK,
        fontweight="bold",
    )
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("exposition nette, mois réel")
    ax.set_ylabel("exposition nette, mois miroir")
    fig.subplots_adjust(left=0.15, right=0.97, top=0.97, bottom=0.12)
    save(fig, "symetrie")


if __name__ == "__main__":
    price_figures()
    phase_figures()
    dose_figure()
    val_test_figure()
    walkforward_figures()
    regime_figures()
    symmetry_figure()
    print(sorted(p.name for p in OUT.glob("*.svg")))
