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
    original = wf.history
    wf.history = lambda: raw
    wf.features_for.cache_clear()
    yield raw
    wf.history = original
    wf.features_for.cache_clear()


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
    wf.history, saved = (lambda: perturbed), wf.history
    wf.features_for.cache_clear()
    try:
        other = wf.fold_data(cfg, fold)
    finally:
        wf.history = saved
        wf.features_for.cache_clear()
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


def test_fit_agent_alternates_series_and_validation_consumes_no_randomness(tmp_path, synthetic_history):
    """Alternance réel/miroir, pénalité d'exposition intégrée, et checkpoint à e de la sélection
    identique à un entraînement de déploiement de e épisodes (la validation ne consomme pas d'aléa)."""
    import torch

    from reinforcement_learning.config import AgentConfig, TrainConfig
    from reinforcement_learning.train import fit_agent

    cfg = ExperimentConfig(
        name="tiny", description="", normalize=True, mirror_augment=True, positions=(-1, 0, 1),
        agent=AgentConfig(hidden_sizes=(8,), learning_starts=100, buffer_size=2_000),
        train=TrainConfig(episodes=3, max_episode_duration=200, eval_every=1, exposure_penalty=1e-5,
                          checkpoint_episodes=(3,)),
    )
    fold = wf.make_folds("selection")[0]
    data = wf.fold_data(cfg, fold)
    with_val = fit_agent(cfg, 0, data.train_frames, data.val, tmp_path / "a", verbose=False, save_best=False)
    without_val = fit_agent(cfg, 0, data.train_frames, None, tmp_path / "b", verbose=False, save_best=False)
    assert with_val.history["train_series"].tolist() == [0, 1, 0]
    assert "val_net_exposure" in with_val.history.columns
    for a, b in zip(with_val.agent.q_network.parameters(), without_val.agent.q_network.parameters(), strict=True):
        assert torch.equal(a, b)
    a = DQNAgent.load(tmp_path / "a" / "ckpt_e03.pt")
    state = np.ones(a.state_size, dtype=np.float32)
    np.testing.assert_allclose(a.q_values(state), without_val.agent.q_values(state))


def test_select_handles_ineligible_and_seed_count():
    rows = []
    for name, trades in (("ok", 20), ("churn", 400)):
        for fold in range(3):
            for seed in range(2):
                for episode in (25, 30):
                    rows.append({"experiment": name, "episode": episode, "fold": str(fold), "seed": seed,
                                 "val_total_reward": 0.01, "val_max_drawdown": -0.05, "val_net_exposure": 0.0,
                                 "val_trades": trades})
    sel = wf.select(wf.score_table(pd.DataFrame(rows)), required_seeds=2)
    assert sel.iloc[0]["experiment"] == "ok" and bool(sel.iloc[0]["eligible"])
    churn = sel[sel.experiment == "churn"].iloc[0]
    assert not churn["eligible"] and churn["episode"] == wf.REFERENCE_EPISODES
    with pytest.raises(ValueError, match="exactly 3 seeds"):
        wf.select(wf.score_table(pd.DataFrame(rows)), required_seeds=3)


def test_decision_is_frozen(tmp_path):
    sel = pd.DataFrame([{"experiment": "a", "episode": 25, "eligible": True, "n_seeds": 10},
                        {"experiment": "b", "episode": 30, "eligible": False, "n_seeds": 10}])
    decision = wf.freeze_decision(sel, tmp_path)
    assert decision["final"] == "a" and wf.load_decision(tmp_path)["episodes"] == {"a": 25, "b": 30}
    with pytest.raises(FileExistsError):
        wf.freeze_decision(sel, tmp_path)


def test_ensemble_load_roundtrip(tmp_path):
    paths = []
    for seed in range(2):
        agent = DQNAgent(3, 2, seed=seed)
        agent.save(tmp_path / f"s{seed}.pt")
        paths.append(tmp_path / f"s{seed}.pt")
    ensemble = EnsembleAgent.load(paths)
    assert len(ensemble.agents) == 2
    with pytest.raises(ValueError):
        EnsembleAgent([])


def test_resume_refuses_different_config(tmp_path, synthetic_history):
    from dataclasses import replace

    from reinforcement_learning.config import AgentConfig, TrainConfig

    cfg = ExperimentConfig(name="tiny", description="", agent=AgentConfig(hidden_sizes=(8,), learning_starts=50),
                           train=TrainConfig(episodes=1, max_episode_duration=100))
    fold = wf.make_folds("selection")[0]
    wf.run_fold(cfg, fold, 0, tmp_path)
    assert wf.run_fold(cfg, fold, 0, tmp_path)["seed"] == 0  # reprise identique acceptée
    with pytest.raises(RuntimeError, match="different configuration"):
        wf.run_fold(replace(cfg, description="changed"), fold, 0, tmp_path)


def test_deploy_frame_uses_deploy_window_scaler(synthetic_history, monkeypatch):
    from reinforcement_learning import wf_final

    monkeypatch.setattr(wf_final, "features_for", wf.features_for)
    cfg = get_experiment("w6_expcost")
    test, scaler = wf_final.deploy_test_frame(cfg)
    deploy = wf.make_folds("deploy")[0]
    expected = wf.fold_data(cfg, deploy).scaler
    assert scaler.mean == expected.mean
    assert test.index.min() == EVAL_START and len(test) == 744


def _toy_results():
    rng = np.random.default_rng(0)
    rows = []
    for name, ne in (("final", 0.05), ("baseline", 0.8)):
        for fold, market in enumerate((-0.1, -0.02, 0.03, 0.12)):
            for seed in range(4):
                rows.append({"experiment": name, "episode": 15, "fold": f"f{fold}", "seed": seed,
                             "val_total_reward": ne * market + rng.normal(0, 0.01),
                             "val_max_drawdown": -0.05, "val_net_exposure": ne + rng.normal(0, 0.02),
                             "val_trades": 40})
    bench = pd.DataFrame([{"fold": f"f{i}", "agent": "buy & hold", "logret": m, "market_logret": m}
                          for i, m in enumerate((-0.1, -0.02, 0.03, 0.12))])
    return pd.DataFrame(rows), bench


def test_score_rows_matches_score_table():
    from reinforcement_learning.wf_stats import rows_at, score_rows

    results, _ = _toy_results()
    table = wf.score_table(results).set_index("experiment")["score"]
    rows = rows_at(results, {"final": 15, "baseline": 15})
    for name in ("final", "baseline"):
        assert score_rows(rows[rows.experiment == name]) == pytest.approx(table[name])


def test_resample_is_paired_and_preserves_shape():
    from reinforcement_learning.wf_stats import resample, rows_at

    results, _ = _toy_results()
    rows = rows_at(results, {"final": 15, "baseline": 15})
    sample = resample(rows, np.random.default_rng(1))
    assert len(sample) == len(rows)
    # Mêmes folds tirés pour les deux configurations (bootstrap apparié).
    for _, g in sample.groupby("fold"):
        assert set(g["experiment"]) == {"final", "baseline"} and g["base_fold"].nunique() == 1


def test_hypotheses_detect_lower_exposure():
    from reinforcement_learning.wf_stats import hypotheses, rows_at

    results, bench = _toy_results()
    hyp = hypotheses(rows_at(results, {"final": 15, "baseline": 15}), "final", "baseline", bench, n_boot=200)
    h = hyp.set_index("hypothesis")
    assert h.loc["H1 |expo. nette| finale < baseline", "verdict"] == "confirmée"
    assert h.loc["H2 |pente marché| finale < baseline", "estimate"] > 0
    assert (hyp["n_valid_draws"] <= hyp["n_draws"]).all()
