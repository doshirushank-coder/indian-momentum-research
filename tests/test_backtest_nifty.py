"""Offline price-index benchmark reconciliation; requires the optional the daily download file."""
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtest import run_backtest
from src.config import RESEARCH_CUTOFF, research_only


def test_nifty50_buy_and_hold():
    path = Path(__file__).resolve().parents[1] / "data/raw/day/NSE_NIFTY 50.parquet"
    if not path.is_file():
        pytest.skip("Local the daily download NIFTY 50 daily benchmark unavailable")
    end = pd.Timestamp(RESEARCH_CUTOFF + timedelta(days=1), tz="Asia/Kolkata")
    prices = research_only(pd.read_parquet(path, columns=["date", "open", "close"],
                                          filters=[("date", "<", end)]))
    prices = prices.set_index("date").sort_index()
    opens = prices[["open"]].rename(columns={"open": "NIFTY 50"})
    closes = prices[["close"]].rename(columns={"close": "NIFTY 50"})
    targets = pd.DataFrame(15, index=opens.index, columns=opens.columns)
    run = run_backtest(opens, closes, targets, targets > 0, initial_cash=100_000)

    # Static 15-unit synthetic price-index position. Buy at the second open,
    # pay delivery costs once, then carry the units and the residual INR cash.
    fill_value = 15 * prices.open.iloc[1] * 1.0005
    charges = fill_value * (.001 + .00015 + 1.18 * (.0000307 + .000001 + 1e-9))
    cash = 100_000 - fill_value - charges
    expected = cash + 15 * prices.close
    expected.iloc[0] = 100_000
    np.testing.assert_allclose(run.bars.equity, expected, rtol=1e-12, atol=1e-8)
    assert run.metrics["total_return"] == pytest.approx(expected.iloc[-1] / 100_000 - 1)
    assert len(run.fills) == 1 and run.fills.date.iloc[0] == prices.index[1]
    assert run.trades.empty
