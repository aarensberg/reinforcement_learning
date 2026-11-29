import numpy as np
import pytest

from reinforcement_learning.data import split_data
from reinforcement_learning.features import FeatureScaler, add_features, feature_columns


def test_baseline_features_match_notebook(raw_market):
    df = add_features(raw_market, "baseline")
    assert feature_columns(df) == ["feature_close", "feature_open", "feature_high", "feature_low", "feature_volume"]
    t = df.index[500]
    row, raw = df.loc[t], raw_market
    pos = raw.index.get_loc(t)
    assert row["feature_close"] == pytest.approx(raw["close"].iloc[pos] / raw["close"].iloc[pos - 1] - 1)
    assert row["feature_open"] == pytest.approx(raw["open"].iloc[pos] / raw["close"].iloc[pos])
    assert row["feature_volume"] == pytest.approx(raw["volume"].iloc[pos] / raw["volume"].iloc[pos - 167 : pos + 1].max())


@pytest.mark.parametrize("feature_set", ["baseline", "extended"])
def test_features_are_causal(raw_market, feature_set):
    """Modifier le futur ne doit changer aucune feature passée (pas de fuite temporelle)."""
    cut = 3000
    reference = add_features(raw_market, feature_set)
    altered = raw_market.copy()
    altered.iloc[cut:, :5] *= 1.5
    changed = add_features(altered, feature_set)
    past = reference.index[reference.index < raw_market.index[cut]]
    cols = feature_columns(reference)
    np.testing.assert_allclose(reference.loc[past, cols].to_numpy(), changed.loc[past, cols].to_numpy())


def test_extended_features_are_finite(raw_market):
    df = add_features(raw_market, "extended")
    assert len(feature_columns(df)) == 17  # 5 du notebook + 12 ajoutées
    assert np.isfinite(df[feature_columns(df)].to_numpy()).all()


def test_scaler_uses_training_statistics_only(raw_market):
    splits = split_data(add_features(raw_market, "extended"), 1)
    scaler = FeatureScaler().fit(splits.train)
    train = scaler.transform(splits.train)
    cols = feature_columns(train)
    # Centrage/réduction exacts sur le train (hors écrêtage à +/-5).
    assert np.abs(train[cols].mean()).max() < 0.05
    assert np.abs(train[cols].std() - 1).max() < 0.1
    # Les statistiques ne dépendent pas du test : un test modifié ne change pas le scaler.
    assert scaler.mean["feature_close"] == pytest.approx(splits.train["feature_close"].mean())
    test = scaler.transform(splits.test)
    assert test[cols].abs().max().max() <= 5.0


def test_scaler_roundtrip(tmp_path, raw_market):
    df = add_features(raw_market, "baseline")
    scaler = FeatureScaler().fit(df)
    scaler.save(tmp_path / "s.json")
    loaded = FeatureScaler.load(tmp_path / "s.json")
    assert loaded.mean == scaler.mean and loaded.std == scaler.std


def test_unknown_feature_set(raw_market):
    with pytest.raises(ValueError):
        add_features(raw_market, "nope")
