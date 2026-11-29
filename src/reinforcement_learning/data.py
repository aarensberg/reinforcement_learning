"""Téléchargement, validation et découpage temporel des bougies BTC/USDT 1h (Binance).

La logique de téléchargement et de validation reprend fidèlement la cellule « Prepare Data Set »
du notebook de consignes : début inclus, fin exclue, chaque heure attendue est vérifiée.
"""

from __future__ import annotations

import json
import os
import ssl
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import certifi
import numpy as np
import pandas as pd

from .config import DATA_DIR, EVAL_END, EVAL_START, VAL_START, WARMUP_DAYS

BINANCE_KLINES_URL = "https://data-api.binance.vision/api/v3/klines?"
OHLCV = ["open", "high", "low", "close", "volume"]


def train_start(history_years: int = 1) -> pd.Timestamp:
    """Début de la période d'entraînement : `history_years` ans avant l'évaluation."""
    return EVAL_START - pd.DateOffset(years=history_years)


def download_start(history_years: int = 1) -> pd.Timestamp:
    """Début du téléchargement : 7 jours de warm-up avant l'entraînement."""
    return train_start(history_years) - pd.Timedelta(days=WARMUP_DAYS)


def validate_hourly(frame: pd.DataFrame, start, end, label: str) -> None:
    """Vérifie qu'aucune bougie horaire ne manque et que les valeurs OHLCV sont cohérentes."""
    expected = pd.date_range(start, end, freq="h", inclusive="left")
    missing = expected.difference(frame.index)
    unexpected = frame.index.difference(expected)
    if (
        frame.empty
        or frame.index.has_duplicates
        or not frame.index.is_monotonic_increasing
        or len(missing)
        or len(unexpected)
    ):
        raise ValueError(
            f"{label}: incomplete/invalid hourly data; "
            f"missing={len(missing)}, unexpected={len(unexpected)}, "
            f"first missing={missing[:5].tolist()}"
        )
    values = frame[OHLCV]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"{label}: non-finite OHLCV values")
    if (
        (values[["open", "high", "low", "close"]] <= 0).any().any()
        or (values["volume"] < 0).any()
        or (values["high"] < values[["open", "low", "close"]].max(axis=1)).any()
        or (values["low"] > values[["open", "high", "close"]].min(axis=1)).any()
    ):
        raise ValueError(f"{label}: invalid OHLCV values")
    print(
        f"{label}: {len(frame):,} candles, {frame.index.min()} to {frame.index.max()}; "
        "no missing hours"
    )


def _fetch_json(url: str, context: ssl.SSLContext, attempts: int = 5):
    """GET JSON avec nouvelles tentatives (timeouts transitoires observés, voir LOG E09)."""
    for attempt in range(attempts):
        try:
            with urlopen(url, timeout=30, context=context) as response:
                return json.load(response)
        except (TimeoutError, OSError):
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def download_klines(start: pd.Timestamp, end: pd.Timestamp, symbol: str = "BTCUSDT") -> pd.DataFrame:
    """Télécharge les bougies 1h via l'API publique Binance (sans clé), avec pagination."""
    rows: list = []
    cursor = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    context = ssl.create_default_context(cafile=certifi.where())
    while cursor < end_ms:
        query = urlencode(
            {"symbol": symbol, "interval": "1h", "startTime": cursor, "endTime": end_ms - 1, "limit": 1000}
        )
        batch = _fetch_json(BINANCE_KLINES_URL + query, context)
        if not isinstance(batch, list) or not batch:
            raise RuntimeError(f"Binance returned no usable data at {cursor}: {batch}")
        next_cursor = int(batch[-1][0]) + 3_600_000
        if next_cursor <= cursor:
            raise RuntimeError("Binance pagination did not advance")
        rows.extend(batch)
        cursor = next_cursor
        time.sleep(0.1)
    df = pd.DataFrame(
        [row[1:6] for row in rows],
        columns=OHLCV,
        dtype=float,
        index=pd.to_datetime([row[0] for row in rows], unit="ms", utc=True),
    )
    df.index.name = "date_open"
    df["date_close"] = pd.to_datetime([row[6] for row in rows], unit="ms", utc=True)
    return df


def cache_path(history_years: int = 1, data_dir: Path = DATA_DIR) -> Path:
    """Chemin du cache daté (même convention de nommage que le notebook)."""
    start = download_start(history_years)
    return data_dir / f"binance-BTCUSDT-1h-{start:%Y%m%d}-{EVAL_END:%Y%m%d}.pkl"


def load_market_data(history_years: int = 1, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Charge les bougies depuis le cache ou les télécharge, puis les valide avant mise en cache."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = cache_path(history_years, data_dir)
    start = download_start(history_years)
    if path.exists():
        df = pd.read_pickle(path)
        validate_hourly(df, start, EVAL_END, "Downloaded data")
        return df
    df = download_klines(start, EVAL_END)
    validate_hourly(df, start, EVAL_END, "Downloaded data")
    # Écriture atomique : plusieurs processus d'entraînement lisent le cache en parallèle ;
    # une réécriture en place pouvait être lue à moitié (EOFError observée, voir LOG E08).
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    df.to_pickle(tmp)
    os.replace(tmp, path)
    return df


@dataclass
class Splits:
    """Découpage temporel sans chevauchement : train < validation < test."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def split_data(df: pd.DataFrame, history_years: int = 1, check: bool = True) -> Splits:
    """Découpe un DataFrame (features déjà calculées) en train / validation / test."""
    start = train_start(history_years)
    train = df.loc[(df.index >= start) & (df.index < VAL_START)].copy()
    val = df.loc[(df.index >= VAL_START) & (df.index < EVAL_START)].copy()
    test = df.loc[(df.index >= EVAL_START) & (df.index < EVAL_END)].copy()
    if check:
        validate_hourly(train, start, VAL_START, "Training")
        validate_hourly(val, VAL_START, EVAL_START, "Validation")
        validate_hourly(test, EVAL_START, EVAL_END, "Evaluation")
    assert train.index.max() < val.index.min(), "Train/validation overlap"
    assert val.index.max() < test.index.min(), "Validation/test overlap"
    return Splits(train=train, val=val, test=test)
