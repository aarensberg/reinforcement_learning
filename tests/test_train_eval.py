import numpy as np
import pandas as pd
import pytest

from reinforcement_learning.agent import DQNAgent
from reinforcement_learning.config import AgentConfig, ExperimentConfig, TrainConfig
from reinforcement_learning.env import make_env
from reinforcement_learning.evaluation import ConstantPositionAgent, evaluate_agent, max_drawdown, run_episode
from reinforcement_learning.experiments import EXPERIMENTS, get_experiment
from reinforcement_learning.train import prepare_data, shaped_reward, train_experiment

TINY = {
    "agent": AgentConfig(hidden_sizes=(16,), learning_starts=200, buffer_size=5_000),
    "train": TrainConfig(episodes=2, max_episode_duration=300),
}


def _cfg(**kwargs) -> ExperimentConfig:
    return ExperimentConfig(name="tiny", description="test", normalize=True, **{**TINY, **kwargs})


def test_shaped_reward_penalises_turnover():
    assert shaped_reward(0.01, 0, 1, 0.0) == 0.01
    assert shaped_reward(0.01, -1, 1, 0.001) == pytest.approx(0.008)
    assert shaped_reward(0.01, 1, 1, 0.001) == 0.01


def test_training_writes_artifacts_and_is_reproducible(tmp_path, raw_market):
    first = train_experiment(_cfg(), seed=1, out_dir=tmp_path / "a", raw=raw_market, verbose=False)
    second = train_experiment(_cfg(), seed=1, out_dir=tmp_path / "b", raw=raw_market, verbose=False)
    for name in ("config.json", "history.csv", "best.pt", "last.pt", "summary.json", "scaler.json"):
        assert (tmp_path / "a" / name).exists()
    ha, hb = pd.read_csv(tmp_path / "a" / "history.csv"), pd.read_csv(tmp_path / "b" / "history.csv")
    cols = [c for c in ha.columns if c != "elapsed_s"]
    pd.testing.assert_frame_equal(ha[cols], hb[cols])
    assert first["best_val_portfolio_return"] == second["best_val_portfolio_return"]
    assert ExperimentConfig.load(tmp_path / "a" / "config.json") == _cfg()


def test_evaluate_agent_produces_submission_csv(tmp_path, raw_market):
    data = prepare_data(_cfg(), raw_market)
    env = make_env(data.splits.test, _cfg().positions)
    agent = DQNAgent(int(np.prod(env.observation_space.shape)), env.action_space.n, seed=0)
    np.random.seed(0)
    df = evaluate_agent(agent, env, num_episodes=3, csv_path=tmp_path / "evaluation_results.csv")
    saved = pd.read_csv(tmp_path / "evaluation_results.csv")
    assert list(saved.columns) == ["episode", "portfolio_return", "market_return", "excess_return", "steps", "total_reward"]
    assert len(saved) == 3 and (saved["steps"] == len(data.splits.test) - 1).all()
    np.testing.assert_allclose(df["excess_return"], df["portfolio_return"] - df["market_return"])


def test_buy_and_hold_matches_market_return(raw_market):
    data = prepare_data(_cfg(), raw_market)
    positions = list(_cfg().positions)
    env = make_env(data.splits.test, positions, initial_position=1)
    metrics = run_episode(ConstantPositionAgent(positions.index(1)), env, positions).metrics
    assert metrics["trades"] == 0 and metrics["time_in_1"] == 1.0
    assert metrics["portfolio_return"] == pytest.approx(metrics["market_return"], abs=1e-4)
    assert metrics["total_reward"] == pytest.approx(np.log1p(metrics["portfolio_return"]), abs=1e-4)


def test_max_drawdown():
    assert max_drawdown(np.array([100, 120, 90, 130, 65])) == pytest.approx(-0.5)
    assert max_drawdown(np.array([1, 2, 3])) == 0.0


def test_registry_configs_roundtrip():
    for name, cfg in EXPERIMENTS.items():
        assert ExperimentConfig.from_dict(cfg.to_dict()) == cfg
        copy = get_experiment(name)
        copy.train.episodes = -1
        assert cfg.train.episodes != -1


def test_evaluate_agent_is_the_provided_function():
    """`evaluate_agent` doit rester identique à la cellule fournie dans le notebook de consignes."""
    import inspect
    import json
    from pathlib import Path

    from reinforcement_learning import evaluation

    def normalise(code: str) -> list[str]:
        lines = [line.split("  # noqa")[0].rstrip() for line in code.splitlines()]
        return [line for line in lines if line.strip() and "Copie conforme" not in line]

    notebook = json.loads((Path(__file__).parents[1] / "Project_Instruction.ipynb").read_text())
    cell = next("".join(c["source"]) for c in notebook["cells"] if "def evaluate_agent" in "".join(c["source"]))
    assert normalise(inspect.getsource(evaluation.evaluate_agent)) == normalise(cell)
