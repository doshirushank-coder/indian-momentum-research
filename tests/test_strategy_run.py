import pandas as pd
import pytest

from src.backtest.strategy_run import stats, yearly_returns


def test_yearly_returns_chain_to_the_total():
    idx = pd.to_datetime(["2020-01-02", "2020-12-31", "2021-06-30", "2021-12-31", "2022-03-31"])
    eq = pd.Series([100.0, 120.0, 90.0, 150.0, 165.0], index=idx)
    yr = yearly_returns(eq, 100.0)
    assert yr.tolist() == pytest.approx([0.2, 150 / 120 - 1, 165 / 150 - 1])
    assert (1 + yr).prod() == pytest.approx(165 / 100)


def test_stats_on_a_steady_series():
    idx = pd.bdate_range("2020-01-01", periods=253)
    import numpy as np
    s = stats(pd.Series(100 * 1.001 ** np.arange(253), index=idx))
    assert s["max_drawdown"] == 0 and s["cagr"] > 0
