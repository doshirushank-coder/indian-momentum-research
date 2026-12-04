"""The price-only rerun dividend entitlement, replay compatibility and fixed-choice refit parity."""
import json

import numpy as np
import pandas as pd
import pytest

from src.backtest import ml_holdout as h, ml_portfolio as p
from src.models import fixed_refit as refit


def test_ex_date_cash_and_default_replays(tmp_path, monkeypatch):
    days = pd.date_range(p.local_day("2024-04-01"), periods=3)
    names = ("sold", "held", "new")
    bars = {}
    signals = {}
    prices = tmp_path / "adjusted/day"
    prices.mkdir(parents=True)
    for isin, prior_close, yield_today in zip(names, (110., 105., 100.), (.03, .05, .12)):
        values = np.full((len(days), len(p.DAY_FIELDS)), np.nan)
        values[:, [p.OP, p.HI, p.LO, p.CL]] = (100., 101., 99., 100.)
        values[1, [p.HI, p.CL]] = prior_close
        if isin == "sold":
            values[-1, [p.OP, p.HI, p.LO, p.CL]] = (140., 141., 139., 140.)
        values[:, [p.BUY, p.SELL]] = 1.
        bars[isin] = values
        signal_day = days[1] if isin == "new" else days[0]
        plan = p.Plan(isin, "sector", signal_day, 1., 100., 90., np.nan, 10., 130., -1, True, True, True)
        signals.setdefault(signal_day, []).append(plan)
        pd.DataFrame({"date": days, "dividend_yield": [np.nan, .2, yield_today]}).to_parquet(
            prices / f"{isin}.parquet", index=False)

    monkeypatch.setattr(p, "DATA", tmp_path)
    monkeypatch.setattr(p, "calendar", lambda *_: days)
    monkeypatch.setattr(p, "predictions", lambda *_: None)
    monkeypatch.setattr(p, "prepare", lambda *_: (bars.copy(), signals))
    monkeypatch.setattr(h, "gate_prepare", lambda *_: (bars.copy(), signals))
    scores = pd.DataFrame({"date": days})
    for replay in (lambda **kw: p.replay(days[0], days[-1], "breadth", **kw),
                   lambda **kw: h.simulate(days, scores, 60, p.INITIAL_CASH, **kw),
                   lambda **kw: h.simulate(days, None, None, p.INITIAL_CASH, **kw)):
        daily, trades = replay(dividends=True)
        old_daily, old_trades = replay()
        explicit_daily, explicit_trades = replay(dividends=False)
        pd.testing.assert_frame_equal(old_daily, explicit_daily)
        pd.testing.assert_frame_equal(old_trades, explicit_trades)
        assert "dividends_received" not in old_daily and "dividends_received" not in old_trades
        assert trades["isin"].tolist() == ["sold"]
        sale = trades.iloc[0]
        assert sale.reason == "target at open" and sale.exit == days[-1]
        assert daily.positions.tolist() == [0, 2, 2]
        qty = sale.qty  # Both overnight positions had the same allocation and opening price.
        expected = qty * (110. * .03 + 105. * .05)
        np.testing.assert_allclose(daily.dividends_received, [0., 0., expected])
        assert sale.dividends_received == pytest.approx(qty * 110. * .03)
        assert sale.pnl == pytest.approx(sale.sell_credit - sale.buy_debit + sale.dividends_received)
        # The new holding opened and closed the day at 100. Its cost cancels in equity.
        assert daily.equity.iloc[-1] - old_daily.equity.iloc[-1] == pytest.approx(expected)
        new_qty = int((old_daily.equity.iloc[1] + qty * (140. - 110. + 100. - 105.) + expected)
                      / 10 // 100.)
        assert daily.cash.iloc[-1] == pytest.approx(daily.cash.iloc[1] + sale.sell_credit + expected - new_qty * 100.)


def test_fixed_2024_predictions(tmp_path):
    source = refit.final_model.DEFAULT_ROOT / refit.WALK_FORWARD
    fold = "2024-01-01"
    refit.walk_forward(source, [2024], tmp_path)
    expected = pd.read_parquet(source / fold / "predictions.parquet")
    actual = pd.read_parquet(tmp_path / fold / "predictions.parquet")
    assert actual.columns.tolist() == expected.columns.tolist()
    keys = ["isin", "date"]
    expected, actual = (df.set_index(keys).sort_index() for df in (expected, actual))
    pd.testing.assert_index_equal(actual.index, expected.index)
    np.testing.assert_allclose(actual[["p", "score"]], expected[["p", "score"]], atol=1e-9, rtol=0)
    meta = json.loads((tmp_path / fold / "fold.json").read_text())
    original = json.loads((source / fold / "fold.json").read_text())
    for field in (*refit.CHOICE_FIELDS, "training_rows", "held_rows", "method", "fold"):
        assert meta[field] == original[field]
