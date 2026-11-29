"""Création des environnements Gym Trading Env avec les paramètres imposés par les consignes."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import gymnasium as gym
import pandas as pd

from .config import BORROW_INTEREST_RATE, ENV_NAME, TRADING_FEES

_filters_before = list(warnings.filters)
import gym_trading_env  # noqa: F401  (enregistre "TradingEnv" auprès de gymnasium)

# gym_trading_env exécute `warnings.filterwarnings("error")` à l'import, ce qui transforme
# n'importe quel avertissement (pandas, torch...) en exception dans tout le processus.
# On restaure les filtres précédents ; la dynamique de l'environnement n'en dépend pas.
warnings.filters[:] = _filters_before


def prepare_env_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Copie de la fonction du notebook : dates UTC sans fuseau, comme l'attend TradingEnv."""
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, utc=True).tz_localize(None)
    if "date_close" in frame.columns:
        frame["date_close"] = pd.to_datetime(frame["date_close"], utc=True).dt.tz_localize(None)
    return frame


def make_env(
    df: pd.DataFrame,
    positions: Sequence[float],
    *,
    max_episode_duration: int | str = "max",
    initial_position: float | str = "random",
    verbose: int = 0,
    name: str = ENV_NAME,
) -> gym.Env:
    """Crée un TradingEnv avec les frais et taux d'emprunt du notebook de consignes."""
    return gym.make(
        "TradingEnv",
        name=name,
        df=prepare_env_data(df),
        positions=list(positions),
        trading_fees=TRADING_FEES,
        borrow_interest_rate=BORROW_INTEREST_RATE,
        max_episode_duration=max_episode_duration,
        initial_position=initial_position,
        verbose=verbose,
    )
