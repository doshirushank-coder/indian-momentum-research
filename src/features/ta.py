"""TradingView-equivalent moving averages and ATR (docs/indicators/moving_averages.md).

Each value at bar t uses bars up to and including t only. Inputs are pandas Series in date order for one
instrument; NaN until enough bars exist (TradingView seeds with the SMA of the first N values).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=n).mean()


def _seeded_recursive(x: pd.Series, n: int, alpha: float) -> pd.Series:
    """y = alpha*x + (1-alpha)*y_prev, seeded with SMA of the first n valid values (ta.ema / ta.rma)."""
    values = x.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    valid = np.flatnonzero(~np.isnan(values))
    if len(valid) < n:
        return pd.Series(out, index=x.index)
    start = valid[n - 1]
    out[start] = values[valid[:n]].mean()
    prev = out[start]
    for i in range(start + 1, len(values)):
        if not np.isnan(values[i]):
            prev = alpha * values[i] + (1 - alpha) * prev
        out[i] = prev
    return pd.Series(out, index=x.index)


def ema(x: pd.Series, n: int) -> pd.Series:
    return _seeded_recursive(x, n, 2.0 / (n + 1))


def rma(x: pd.Series, n: int) -> pd.Series:
    """Wilder's moving average (ta.rma), used by ATR."""
    return _seeded_recursive(x, n, 1.0 / n)


def wma(x: pd.Series, n: int) -> pd.Series:
    weights = np.arange(1, n + 1, dtype=float)
    return x.rolling(n, min_periods=n).apply(lambda w: np.dot(w, weights) / weights.sum(), raw=True)


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev = close.shift()
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    tr.iloc[0] = high.iloc[0] - low.iloc[0]          # first bar: high − low (TradingView)
    return tr


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    return rma(true_range(high, low, close), n)
