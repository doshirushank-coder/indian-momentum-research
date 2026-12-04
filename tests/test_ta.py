import numpy as np
import pandas as pd
import pytest

from src.features.ta import atr, ema, rma, sma, true_range, wma

X = pd.Series([1.0, 2, 3, 4, 5, 6, 7, 8])


def test_sma_and_ema_seed_then_recursion():
    assert sma(X, 3).tolist()[2:4] == [2.0, 3.0]
    e = ema(X, 3)
    assert np.isnan(e.iloc[1]) and e.iloc[2] == 2.0                  # seeded with SMA of the first 3
    assert e.iloc[3] == pytest.approx(0.5 * 4 + 0.5 * 2.0)            # alpha = 2/(3+1)


def test_wma_weights_latest_most():
    assert wma(X, 3).iloc[2] == pytest.approx((3 * 3 + 2 * 2 + 1 * 1) / 6)


def test_atr_wilder_with_first_bar_high_minus_low():
    high = pd.Series([10.0, 11, 12, 11]); low = pd.Series([9.0, 9.5, 10, 9]); close = pd.Series([9.5, 10.5, 11.5, 9.5])
    tr = true_range(high, low, close)
    assert tr.tolist() == [1.0, 1.5, 2.0, 2.5]
    a = atr(high, low, close, 2)
    assert a.iloc[1] == pytest.approx(1.25) and a.iloc[2] == pytest.approx((1.25 + 2.0) / 2)
    assert rma(pd.Series([2.0, 4.0, 6.0]), 2).iloc[2] == pytest.approx((3.0 + 6.0) / 2)


def test_no_lookahead_appending_bars_keeps_past_values():
    longer = pd.concat([X, pd.Series([100.0, -50.0])], ignore_index=True)
    for f in (lambda s: ema(s, 3), lambda s: wma(s, 3), lambda s: sma(s, 3)):
        pd.testing.assert_series_equal(f(X), f(longer).iloc[:len(X)])
