"""Évaluation : fonction `evaluate_agent` fournie par les consignes + métriques détaillées."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

HOURS_PER_YEAR = 24 * 365


def evaluate_agent(agent, env, num_episodes=10, max_steps=None, render=False, csv_path="evaluation_results.csv", renderer_logs_dir="render_logs"):
    """
    Evaluate the agent on the environment for a number of episodes.
    """
    # Copie conforme de la fonction fournie dans Project_Instruction.ipynb (ne pas modifier).

    results = []
    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        step = 0
        reward_total = 0.0
        while not done and not truncated:
            action = agent.choose_action_eval(obs)
            obs, reward, done, truncated, info = env.step(action)
            reward_total += reward
            step += 1
            if (max_steps is not None) and (step >= max_steps):
                break

        # Get metrics from the environment
        metrics = env.get_metrics()
        # Transform metrics
        # Assume metrics contain keys "Portfolio Return" and "Market Return" as strings like "45.24%"
        port_ret = float(metrics["Portfolio Return"].strip('%')) / 100.0
        market_ret = float(metrics["Market Return"].strip('%')) / 100.0

        results.append({
            "episode": ep+1,
            "portfolio_return": port_ret,
            "market_return": market_ret,
            "excess_return": port_ret - market_ret,
            "steps": step,
            "total_reward": reward_total,
        })
        if render:
            print(f"Eval Episode {ep+1}: Total Reward: {reward_total:.2f}, Portfolio Return: {port_ret:.2%}, Market Return: {market_ret:.2%}, Excess Return: {(port_ret - market_ret):.2%}, Steps: {step}")
            time.sleep(1)  # Pause between episodes in case the execution is too fast and files are not saved properly
            env.save_for_render(dir = renderer_logs_dir)

    df_results = pd.DataFrame(results)

    df_results.to_csv(csv_path, index=False)
    print(f"Saved submission to {csv_path}")

    return df_results


class RandomAgent:
    """Agent aléatoire du notebook (référence basse)."""

    def __init__(self, action_space):
        self.action_space = action_space

    def act(self, observation):
        return self.action_space.sample()

    def choose_action_eval(self, state):
        return self.act(state)


class ConstantPositionAgent:
    """Agent qui choisit toujours le même indice de position (ex. buy & hold avec la position 1)."""

    def __init__(self, action_index: int):
        self.action_index = action_index

    def choose_action_eval(self, state):
        return self.action_index


@dataclass
class EpisodeReport:
    """Métriques d'un épisode glouton + séries temporelles pour les graphiques."""

    metrics: dict
    history: pd.DataFrame


def max_drawdown(valuations: np.ndarray) -> float:
    """Perte maximale depuis un plus-haut, en fraction (valeur négative ou nulle)."""
    peaks = np.maximum.accumulate(valuations)
    return float(np.min(valuations / peaks - 1.0))


def run_episode(agent, env, positions) -> EpisodeReport:
    """Exécute un épisode avec `choose_action_eval` et calcule des métriques de trading."""
    obs, _ = env.reset()
    done = truncated = False
    total_reward = 0.0
    while not (done or truncated):
        obs, reward, done, truncated, _ = env.step(agent.choose_action_eval(obs))
        total_reward += reward
    hist = env.unwrapped.historical_info
    valuation = np.asarray(hist["portfolio_valuation"], dtype=float)
    close = np.asarray(hist["data_close"], dtype=float)
    position = np.asarray(hist["position"], dtype=float)
    log_ret = np.diff(np.log(np.maximum(valuation, 1e-12)))
    std = log_ret.std()
    sharpe = float(log_ret.mean() / std * np.sqrt(HOURS_PER_YEAR)) if std > 0 else 0.0
    portfolio_return = float(valuation[-1] / valuation[0] - 1)
    market_return = float(close[-1] / close[0] - 1)
    metrics = {
        "portfolio_return": portfolio_return,
        "market_return": market_return,
        "excess_return": portfolio_return - market_return,
        "total_reward": float(total_reward),
        "sharpe": sharpe,
        "max_drawdown": max_drawdown(valuation),
        "trades": int(np.count_nonzero(np.diff(position))),
        "net_exposure": float(position[1:].mean()),
        "gross_exposure": float(np.abs(position[1:]).mean()),
        "steps": len(valuation) - 1,
    }
    # Part du temps passée dans chaque position (actions prises à partir du pas 1).
    for value in positions:
        metrics[f"time_in_{value:g}"] = float(np.mean(position[1:] == value))
    history = pd.DataFrame(
        {"date": hist["date"], "close": close, "valuation": valuation, "position": position}
    )
    return EpisodeReport(metrics=metrics, history=history)
