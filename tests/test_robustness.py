import numpy as np
import pandas as pd
import pytest

from reinforcement_learning.config import EVAL_START, ExperimentConfig
from reinforcement_learning.env import make_env
from reinforcement_learning.evaluation import ConstantPositionAgent, run_episode
from reinforcement_learning.features import add_features, feature_columns
from reinforcement_learning.robustness import bootstrap_ci, bootstrap_diff_ci, regime_table, summarize, window_summary
from reinforcement_learning.train import prepare_data

CFG = ExperimentConfig(name="t", description="", normalize=True)


class AlternatingAgent:
    """Alterne short / long toutes les 24 h pour exercer la décomposition."""

    def __init__(self):
        self.t = 0

    def choose_action_eval(self, state):
        self.t += 1
        return 0 if (self.t // 24) % 2 == 0 else 3


@pytest.fixture(scope="module")
def test_history(raw_market):
    data = prepare_data(CFG, raw_market)
    positions = list(CFG.positions)
    return run_episode(AlternatingAgent(), make_env(data.splits.test, positions, initial_position=0), positions).history


def test_contributions_decompose_total_log_return(test_history):
    m = summarize(test_history)
    assert m["contrib_long"] + m["contrib_short"] + m["contrib_flat"] == pytest.approx(m["total_logret"], abs=1e-9)
    assert m["total_logret"] == pytest.approx(np.log1p(m["return"]), abs=1e-9)
    assert m["time_long"] + m["time_short"] + m["time_flat"] == pytest.approx(1.0)
    assert m["trades"] > 20 and m["pnl_per_trade_usd"] == pytest.approx(m["pnl_usd"] / m["trades"])


def test_regimes_partition_the_episode(test_history):
    table = regime_table(test_history)
    assert table["hours"].sum() == len(test_history) - 1
    assert table["agent_logret"].sum() == pytest.approx(summarize(test_history)["total_logret"], abs=1e-9)


def test_buy_and_hold_window_matches_market(raw_market):
    data = prepare_data(CFG, raw_market)
    positions = list(CFG.positions)
    hist = run_episode(ConstantPositionAgent(3), make_env(data.splits.test, positions, initial_position=1), positions).history
    w = window_summary(hist, pd.Timestamp("2026-08-19"), pd.Timestamp("2026-08-22"))
    assert w["hours"] == 72 and w["time_long"] == 1.0 and w["contrib_short"] == 0
    assert w["agent_logret"] == pytest.approx(w["market_logret"], abs=1e-3)


def test_bootstrap_intervals():
    values = np.arange(10.0)
    lo, hi = bootstrap_ci(values)
    assert lo < values.mean() < hi
    lo, hi = bootstrap_diff_ci(values + 5, values)
    assert lo < 5 < hi


def test_test_normalisation_uses_no_future_information(raw_market):
    """Perturber le test ne change ni le scaler ni les features antérieures ; préfixe = complet."""
    reference = prepare_data(CFG, raw_market)
    perturbed_raw = raw_market.copy()
    perturbed_raw.loc[perturbed_raw.index >= EVAL_START, ["open", "high", "low", "close", "volume"]] *= 1.5
    perturbed = prepare_data(CFG, perturbed_raw)
    assert reference.scaler.mean == perturbed.scaler.mean and reference.scaler.std == perturbed.scaler.std
    pd.testing.assert_frame_equal(reference.splits.val, perturbed.splits.val)
    cols = feature_columns(reference.splits.test)
    for t in reference.splits.test.index[::97]:
        prefix = reference.scaler.transform(add_features(raw_market.loc[raw_market.index <= t]).iloc[[-1]])
        np.testing.assert_allclose(prefix[cols].to_numpy(), reference.splits.test.loc[[t], cols].to_numpy())
