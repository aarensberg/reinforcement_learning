"""Fixtures communes : marché synthétique couvrant exactement la plage attendue (sans réseau)."""

import numpy as np
import pandas as pd
import pytest

from reinforcement_learning.config import EVAL_END
from reinforcement_learning.data import download_start


def make_ohlcv(start, end, seed: int = 0) -> pd.DataFrame:
    """Bougies horaires synthétiques valides (high >= max(open, close), low <= min)."""
    index = pd.date_range(start, end, freq="h", inclusive="left", name="date_open")
    rng = np.random.default_rng(seed)
    close = 30_000 * np.exp(np.cumsum(rng.normal(0, 0.005, len(index))))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.003, len(index)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.003, len(index)))
    volume = rng.uniform(100, 1000, len(index))
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=index)
    df["date_close"] = df.index + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    return df


@pytest.fixture(scope="session")
def raw_market() -> pd.DataFrame:
    return make_ohlcv(download_start(1), EVAL_END)
