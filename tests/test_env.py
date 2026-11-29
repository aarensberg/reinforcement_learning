import warnings

import numpy as np
import pytest

from reinforcement_learning.config import BORROW_INTEREST_RATE, DEFAULT_POSITIONS, TRADING_FEES
from reinforcement_learning.data import split_data
from reinforcement_learning.env import make_env
from reinforcement_learning.features import add_features, feature_columns


@pytest.fixture(scope="module")
def splits(raw_market):
    return split_data(add_features(raw_market, "baseline"), 1, check=False)


def test_env_parameters_follow_instructions(splits):
    env = make_env(splits.test, DEFAULT_POSITIONS)
    inner = env.unwrapped
    assert inner.trading_fees == TRADING_FEES == pytest.approx(0.0001)
    assert inner.borrow_interest_rate == BORROW_INTEREST_RATE == pytest.approx(0.000003)
    assert inner.positions == [-1, 0, 0.5, 1, 2]


def test_observation_and_action_spaces(splits):
    env = make_env(splits.test, DEFAULT_POSITIONS)
    obs, _ = env.reset()
    n_features = len(feature_columns(splits.test))
    # Features statiques + 2 features dynamiques (dernière position, position réelle).
    assert obs.shape == env.observation_space.shape == (n_features + 2,)
    assert obs.dtype == np.float32
    assert env.action_space.n == len(DEFAULT_POSITIONS)


def test_full_episode_covers_evaluation_period(splits):
    env = make_env(splits.test, DEFAULT_POSITIONS, initial_position=0)
    env.reset()
    steps, done, truncated = 0, False, False
    while not (done or truncated):
        _, _, done, truncated, info = env.step(3)
        steps += 1
    assert steps == len(splits.test) - 1
    assert truncated and not done
    assert info["position"] == 1
    metrics = env.unwrapped.get_metrics()
    assert set(metrics) >= {"Portfolio Return", "Market Return"}


def test_dynamic_position_features_reflect_action(splits):
    env = make_env(splits.test, DEFAULT_POSITIONS, initial_position=0)
    env.reset()
    obs, *_ = env.step(0)  # position -1
    assert obs[-2] == -1


def test_short_episodes_have_requested_length(splits):
    np.random.seed(0)
    env = make_env(splits.train, DEFAULT_POSITIONS, max_episode_duration=100)
    env.reset()
    steps, truncated = 0, False
    while not truncated:
        *_, truncated, _ = env.step(1)
        steps += 1
    assert steps == 99


def test_import_does_not_turn_warnings_into_errors():
    # gym_trading_env force `filterwarnings("error")` ; env.py doit annuler cet effet.
    with warnings.catch_warnings(record=True):
        warnings.warn("harmless", UserWarning, stacklevel=1)
