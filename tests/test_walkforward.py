from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from reinforcement_learning import walkforward as wf
from reinforcement_learning.agent import DQNAgent, EnsembleAgent
from reinforcement_learning.config import EVAL_END, EVAL_START, VAL_START, ExperimentConfig
from reinforcement_learning.data import EXTENDED_START, fill_exchange_gaps, validate_hourly
from reinforcement_learning.experiments import get_experiment
from reinforcement_learning.features import mirror_prices
from reinforcement_learning.train import shaped_reward

from .conftest import make_ohlcv


@pytest.fixture(scope="module")
def synthetic_history():
    """Historique synthétique 2020-03-10 -> fin du test, substitué au cache Binance."""
    raw = make_ohlcv(EXTENDED_START, EVAL_END, seed=3)
    original = wf._history
    wf._history = lambda: raw
    wf._features.cache_clear()
    yield raw
    wf._history = original
    wf._features.cache_clear()


def test_folds_are_temporally_separated():
    selection, secondary = wf.make_folds("selection"), wf.make_folds("secondary")
    assert len(selection) == 10 and len(secondary) == 4
    for fold in selection + secondary:
        assert fold.train_start < fold.val_start < fold.val_end <= EVAL_START
        assert fold.val_start - fold.train_start >= pd.Timedelta(days=365)
    # Mois de validation de sélection non chevauchants.
    for a, b in pairwise(selection):
        assert a.val_end <= b.val_start
    # Folds secondaires entièrement antérieurs aux données de sélection (jamais vus pendant le choix).
    first_selection_data = min(f.train_start for f in selection)
    assert max(f.val_end for f in secondary) <= first_selection_data
    deploy = wf.make_folds("deploy")[0]
    assert deploy.val_start == EVAL_START and deploy.val_end is None
    assert selection[-1].val_end == EVAL_START


def test_mirror_prices_negates_log_returns(raw_market):
    mirrored = mirror_prices(raw_market)
    np.testing.assert_allclose(np.diff(np.log(mirrored["close"])), -np.diff(np.log(raw_market["close"])), atol=1e-12)
    validate_hourly(mirrored, raw_market.index[0], raw_market.index[-1] + pd.Timedelta(hours=1), "mirror")
    assert (mirrored["volume"] == raw_market["volume"]).all()


def test_fill_exchange_gaps_is_bounded(raw_market):
    start, end = raw_market.index[0], VAL_START
    holey = raw_market.loc[raw_market.index < end].drop(raw_market.index[[100, 101, 500]])
    filled, gaps = fill_exchange_gaps(holey, start, end)
    assert len(gaps) == 3 and filled.loc[raw_market.index[100], "volume"] == 0
    assert filled.loc[raw_market.index[100], "close"] == holey.loc[raw_market.index[99], "close"]
    validate_hourly(filled, start, end, "filled")
    with pytest.raises(ValueError, match="longer"):
        fill_exchange_gaps(raw_market.loc[raw_market.index < end].drop(raw_market.index[200:210]), start, end)
    with pytest.raises(ValueError, match="Refusing"):
        fill_exchange_gaps(raw_market.drop(raw_market.index[-10]), start, raw_market.index[-1] + pd.Timedelta(hours=1))


def test_fold_scaler_uses_only_fold_training_window(synthetic_history):
    cfg = get_experiment("w4_mirror_sympos")
    fold = wf.make_folds("selection")[3]
    data = wf.fold_data(cfg, fold)
    assert len(data.train_frames) == 2  # série réelle + miroir
    assert data.train_frames[0].index.max() < fold.val_start <= data.val.index.min()
    # Perturber le mois de validation et tout le futur ne change ni le scaler ni l'entraînement.
    perturbed = synthetic_history.copy()
    perturbed.loc[perturbed.index >= fold.val_start, ["open", "high", "low", "close", "volume"]] *= 1.7
    wf._history, saved = (lambda: perturbed), wf._history
    wf._features.cache_clear()
    try:
        other = wf.fold_data(cfg, fold)
    finally:
        wf._history = saved
        wf._features.cache_clear()
    assert other.scaler.mean == data.scaler.mean
    pd.testing.assert_frame_equal(other.train_frames[0], data.train_frames[0])


def test_score_table_and_selection():
    rows = []
    for name, r, ne in (("steady", 0.02, 0.0), ("biased", 0.03, -0.9)):
        for fold in range(4):
            for seed in range(3):
                rows.append({"experiment": name, "episode": 10, "fold": str(fold), "seed": seed,
                             "val_total_reward": r + 0.001 * seed, "val_max_drawdown": -0.05,
                             "val_net_exposure": ne, "val_trades": 20})
    scores = wf.score_table(pd.DataFrame(rows))
    s = scores.set_index("experiment")["score"]
    # Biais persistant -0.9 coûte 0.05 * 0.9 = 0.045 > 0.01 de rendement supplémentaire.
    assert s["steady"] > s["biased"]
    assert wf.select(scores)["experiment"].iloc[0] == "steady"
    churn = pd.DataFrame(rows).assign(val_trades=500)
    assert not wf.score_table(churn)["eligible"].any()


def test_regime_helpers():
    assert wf.regime_of(0.1) == "up" and wf.regime_of(-0.1) == "down" and wf.regime_of(0.01) == "range"
    per_fold = pd.DataFrame({"market_logret": [-0.1, 0.0, 0.1], "R": [0.1, 0.0, -0.1]})
    slope, corr = wf.regime_dependence(per_fold)
    assert slope == pytest.approx(-1) and corr == pytest.approx(-1)


def test_exposure_penalty_is_symmetric():
    assert shaped_reward(0.0, 0, 1, 0.0, 1e-5) == shaped_reward(0.0, 0, -1, 0.0, 1e-5) == pytest.approx(-1e-5)
    assert shaped_reward(0.0, 0, 0, 0.0, 1e-5) == 0.0


def test_ensemble_averages_q_values():
    agents = [DQNAgent(3, 4, seed=s) for s in range(3)]
    ensemble = EnsembleAgent(agents)
    state = np.ones(3, dtype=np.float32)
    expected = np.mean([a.q_values(state) for a in agents], axis=0)
    np.testing.assert_allclose(ensemble.q_values(state), expected)
    assert ensemble.choose_action_eval(state) == int(np.argmax(expected))


def test_wf_config_sets_grid():
    cfg = wf.wf_config(get_experiment("baseline"))
    assert cfg.train.checkpoint_episodes == wf.EPISODE_GRID and cfg.train.eval_every == 5
    deploy = wf.wf_config(get_experiment("baseline"), episodes=15)
    assert deploy.train.episodes == 15 and deploy.train.checkpoint_episodes == (15,)
    assert ExperimentConfig.from_dict(cfg.to_dict()) == cfg
