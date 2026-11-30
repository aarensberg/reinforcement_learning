"""Interface en ligne de commande : `uv run reinforcement-learning <commande>`."""

from __future__ import annotations

import argparse

from .experiments import EXPERIMENTS, get_experiment


def _cmd_data(args: argparse.Namespace) -> None:
    from .data import load_market_data, split_data
    from .features import add_features

    raw = load_market_data(args.history_years)
    split_data(add_features(raw, "baseline"), args.history_years)


def _cmd_train(args: argparse.Namespace) -> None:
    from .train import train_many

    cfgs = [get_experiment(name) for name in args.experiments]
    if args.episodes is not None:
        for cfg in cfgs:
            cfg.train.episodes = args.episodes
    for summary in train_many(cfgs, args.seeds, args.jobs):
        print(summary)


def _cmd_list(_: argparse.Namespace) -> None:
    for name, cfg in EXPERIMENTS.items():
        print(f"{name:24s} {cfg.description}")


def _cmd_report(args: argparse.Namespace) -> None:
    from .report import build_report

    build_report(args.experiments or list(EXPERIMENTS), with_test=args.with_test)


def _cmd_final(args: argparse.Namespace) -> None:
    from .report import final_evaluation

    final_evaluation(args.experiment, num_episodes=args.episodes, render=not args.no_render)


def _cmd_robustness(_: argparse.Namespace) -> None:
    from .robustness import build_robustness

    build_robustness()


def _cmd_wf_train(args: argparse.Namespace) -> None:
    from .walkforward import train_walkforward

    cfgs = [get_experiment(name) for name in args.experiments]
    episodes = dict(zip(args.experiments, args.deploy_episodes, strict=True)) if args.deploy_episodes else None
    train_walkforward(cfgs, args.role, args.seeds, args.jobs, episodes=episodes)


def _cmd_wf_report(args: argparse.Namespace) -> None:
    from .wf_report import build_wf_report

    build_wf_report(args.experiments, role=args.role, ensemble_names=args.ensemble,
                    required_seeds=args.require_seeds, freeze=args.freeze, diagnostics=args.diagnostics)


def _cmd_wf_final(args: argparse.Namespace) -> None:
    from .walkforward import train_walkforward
    from .wf_final import final_name, official_evaluation, test_robustness
    from .wf_report import chosen_episodes

    final = final_name()
    names = [n for n in args.compare if n != final] + [final]
    if not args.robustness_only:
        episodes = chosen_episodes()
        train_walkforward([get_experiment(n) for n in names], "deploy", args.seeds, args.jobs, episodes=episodes)
        official_evaluation(final, num_episodes=args.episodes, render=not args.no_render)
    test_robustness(names)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reinforcement-learning", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("data", help="Télécharge, valide et met en cache les bougies Binance")
    p.add_argument("--history-years", type=int, default=1)
    p.set_defaults(func=_cmd_data)

    p = sub.add_parser("list", help="Liste les expériences disponibles")
    p.set_defaults(func=_cmd_list)

    p = sub.add_parser("train", help="Entraîne une ou plusieurs expériences sur plusieurs seeds")
    p.add_argument("experiments", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--episodes", type=int, default=None, help="Surcharge du budget (épisodes)")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("report", help="Agrège les résultats (validation, et test si demandé)")
    p.add_argument("experiments", nargs="*")
    p.add_argument("--with-test", action="store_true", help="Évalue aussi sur la période de test")
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser("final", help="Évaluation officielle (evaluate_agent) -> eval/evaluation_results.csv")
    p.add_argument("experiment")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--no-render", action="store_true")
    p.set_defaults(func=_cmd_final)

    p = sub.add_parser("wf-train", help="Walk-forward : entraîne (configuration x fold x seed)")
    p.add_argument("experiments", nargs="+")
    p.add_argument("--role", choices=["selection", "secondary", "deploy"], default="selection")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--deploy-episodes", type=int, nargs="+", default=None,
                   help="e* de chaque expérience (rôle deploy uniquement)")
    p.set_defaults(func=_cmd_wf_train)

    p = sub.add_parser("wf-report", help="Walk-forward : score pré-enregistré, tableaux et figures")
    p.add_argument("experiments", nargs="+")
    p.add_argument("--role", choices=["selection", "secondary"], default="selection")
    p.add_argument("--ensemble", nargs="*", default=None, help="Configurations dont on évalue l'ensemble des seeds")
    p.add_argument("--require-seeds", type=int, default=None, help="Refuse les configurations sans ce nombre de seeds")
    p.add_argument("--freeze", action="store_true", help="Fige la décision dans final_decision.json (une seule fois)")
    p.add_argument("--diagnostics", action="store_true", help="Bootstrap du score, symétrie, tendance d'entraînement")
    p.set_defaults(func=_cmd_wf_report)

    p = sub.add_parser("wf-final", help="Ré-entraîne (deploy) la sélection walk-forward, évalue l'ensemble, robustesse test")
    p.add_argument("--compare", nargs="*", default=["baseline", "p4_turn10"], help="Configurations de comparaison")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--robustness-only", action="store_true")
    p.set_defaults(func=_cmd_wf_final)

    p = sub.add_parser("robustness", help="Analyse de robustesse a posteriori -> eval/robustness_analysis.md")
    p.set_defaults(func=_cmd_robustness)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
