import pandas as pd
import pytest

from reinforcement_learning.config import EVAL_END, EVAL_START, VAL_START
from reinforcement_learning.data import download_start, split_data, train_start, validate_hourly
from reinforcement_learning.features import add_features


def test_period_boundaries_follow_instructions():
    assert EVAL_START == pd.Timestamp("2026-08-17 00:00", tz="UTC")
    assert EVAL_END == pd.Timestamp("2026-09-17 00:00", tz="UTC")
    assert train_start(1) == pd.Timestamp("2025-08-17", tz="UTC")
    assert download_start(1) == train_start(1) - pd.Timedelta(days=7)
    assert train_start(1) < VAL_START < EVAL_START


def test_validate_hourly_accepts_complete_data(raw_market):
    validate_hourly(raw_market, download_start(1), EVAL_END, "synthetic")


def test_validate_hourly_rejects_missing_hour(raw_market):
    broken = raw_market.drop(raw_market.index[100])
    with pytest.raises(ValueError, match="missing=1"):
        validate_hourly(broken, download_start(1), EVAL_END, "broken")


def test_validate_hourly_rejects_inconsistent_ohlc(raw_market):
    broken = raw_market.copy()
    broken.iloc[5, broken.columns.get_loc("high")] = broken["low"].iloc[5] * 0.5
    with pytest.raises(ValueError, match="invalid OHLCV"):
        validate_hourly(broken, download_start(1), EVAL_END, "broken")


@pytest.mark.parametrize("feature_set", ["baseline", "extended"])
def test_split_is_chronological_without_overlap(raw_market, feature_set):
    splits = split_data(add_features(raw_market, feature_set), 1)
    # 7 jours de warm-up suffisent : aucune heure manquante dans aucun des trois blocs.
    assert len(splits.test) == 31 * 24 == 744
    assert len(splits.val) == 61 * 24
    assert len(splits.train) == (VAL_START - train_start(1)) / pd.Timedelta(hours=1)
    assert splits.train.index.max() < splits.val.index.min()
    assert splits.val.index.max() < splits.test.index.min()
    assert splits.test.index.min() == EVAL_START
    assert splits.test.index.max() == EVAL_END - pd.Timedelta(hours=1)
