"""Construction des features causales et normalisation ajustée uniquement sur l'entraînement."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_SETS = ("baseline", "extended")
# Plus longue fenêtre utilisée : elle doit tenir dans les 7 jours de warm-up (168 h).
MAX_WINDOW = 7 * 24


def add_baseline_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features du notebook de consignes (identiques à la cellule « Prepare Data Set »)."""
    df = df.copy()
    df["feature_close"] = df["close"].pct_change()
    df["feature_open"] = df["open"] / df["close"]
    df["feature_high"] = df["high"] / df["close"]
    df["feature_low"] = df["low"] / df["close"]
    df["feature_volume"] = df["volume"] / df["volume"].rolling(7 * 24).max()
    return df


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """RSI de Wilder (moyennes exponentielles des hausses / baisses), causal."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss
    return 100 - 100 / (1 + rs)


def add_extended_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features du notebook + tendance multi-échelle, volatilité, RSI, position dans le range, heure."""
    df = add_baseline_features(df)
    log_close = np.log(df["close"])
    ret_1h = log_close.diff()
    for horizon in (6, 24, 72, 168):
        df[f"feature_logret_{horizon}h"] = log_close.diff(horizon)
    for window in (24, 168):
        df[f"feature_vol_{window}h"] = ret_1h.rolling(window).std()
        df[f"feature_sma_gap_{window}h"] = df["close"] / df["close"].rolling(window).mean() - 1
    df["feature_rsi_14h"] = _rsi(df["close"]) / 100 - 0.5
    high_24 = df["high"].rolling(24).max()
    low_24 = df["low"].rolling(24).min()
    df["feature_range_pos_24h"] = (df["close"] - low_24) / (high_24 - low_24) - 0.5
    hours = df.index.hour.to_numpy()
    df["feature_hour_sin"] = np.sin(2 * np.pi * hours / 24)
    df["feature_hour_cos"] = np.cos(2 * np.pi * hours / 24)
    return df


def add_features(df: pd.DataFrame, feature_set: str = "baseline") -> pd.DataFrame:
    """Ajoute le jeu de features demandé puis supprime les lignes de warm-up incomplètes."""
    if feature_set == "baseline":
        out = add_baseline_features(df)
    elif feature_set == "extended":
        out = add_extended_features(df)
    else:
        raise ValueError(f"Unknown feature set {feature_set!r}; expected one of {FEATURE_SETS}")
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def mirror_prices(raw: pd.DataFrame) -> pd.DataFrame:
    """Série miroir P' = P0² / P : log-rendements opposés, volumes identiques, OHLC cohérents
    (le plus haut miroir correspond au plus bas réel). Transformation point par point : causale."""
    ref = float(raw["close"].iloc[0])
    out = raw.copy()
    out["open"] = ref**2 / raw["open"]
    out["close"] = ref**2 / raw["close"]
    out["high"] = ref**2 / raw["low"]
    out["low"] = ref**2 / raw["high"]
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Colonnes lues par TradingEnv comme observation (nom contenant « feature »)."""
    return [col for col in df.columns if "feature" in col]


@dataclass
class FeatureScaler:
    """Z-score par feature ; statistiques estimées sur le train uniquement (pas de fuite)."""

    clip: float = 5.0
    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> FeatureScaler:
        for col in feature_columns(df):
            self.mean[col] = float(df[col].mean())
            # Écart-type nul (feature constante) : on évite la division par zéro.
            self.std[col] = float(df[col].std()) or 1.0
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.mean:
            raise RuntimeError("FeatureScaler must be fitted before transform")
        df = df.copy()
        for col in self.mean:
            df[col] = ((df[col] - self.mean[col]) / self.std[col]).clip(-self.clip, self.clip)
        return df

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"clip": self.clip, "mean": self.mean, "std": self.std}, indent=2))

    @classmethod
    def load(cls, path: Path) -> FeatureScaler:
        return cls(**json.loads(path.read_text()))
