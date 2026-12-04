import numpy as np
import pandas as pd
import pytest

from src.backtest import run_backtest
from src.config import RESEARCH_CUTOFF


def panel(values, columns=("A",), dates=None):
    if dates is None:
        dates = pd.bdate_range("2020-12-29", periods=len(values))
    return pd.DataFrame(values, index=dates, columns=columns)


def test_next_open_gaps_costs_partial_exit_and_year_boundary():
    # The overnight gap from 10 to 100 is before entry; the gap to 90 is held.
    opens = panel([10, 100, 110, 90])
    closes = panel([10, 108, 105, 200])
    targets = panel([10, 6, 0, 50])
    venues = panel(["NSE", "BSE", "NSE", "NSE"])
    result = run_backtest(opens, closes, targets, opens > 0, exchange=venues, initial_cash=2000)
    fills = result.fills
    assert list(fills["shares"]) == [10, -4, -6]
    assert list(fills["position"]) == [10, 6, 0]
    assert list(fills["date"].dt.date) == list(opens.index[1:].date)
    np.testing.assert_allclose(fills["fill_price"], [100.05, 109.945, 89.955])

    # Manual contract values. The BSE purchase has stamp duty and no DP charge.
    buy = 1000.50
    buy_taxable = buy * (0.0000375 + 0.000001)
    fees_in = buy * (0.001 + 0.00015) + 1.18 * buy_taxable
    for i, value in enumerate((buy, 439.78, 539.73)):
        exchange_fee = value * (0.0000375 if i == 0 else 0.0000307)
        ipft = 0 if i == 0 else value * 1e-9
        sebi = value / 1e6
        assert fills.loc[i, ["brokerage", "stt", "exchange_fee", "sebi", "ipft",
                             "gst", "stamp", "dp", "slippage"]].astype(float).tolist() == pytest.approx([
            0, value / 1000, exchange_fee, sebi, ipft, 0.18 * (exchange_fee + sebi + ipft),
            0.00015 * value if i == 0 else 0, 0 if i == 0 else 15.34, [0.5, .22, .27][i],
        ])
    def sale_proceeds(value):
        return value * (1 - .001 - 1.18 * (.0000307 + .000001 + 1e-9)) - 15.34

    cash = 2000 - buy - fees_in
    cash_after_partial = cash + sale_proceeds(439.78)
    ending = cash_after_partial + sale_proceeds(539.73)
    equity = [2000, cash + 1080, cash_after_partial + 630, ending]
    np.testing.assert_allclose(result.bars["equity"], equity)
    assert result.trades["net_pnl"].tolist() == pytest.approx([ending - 2000])
    assert result.metrics["win_rate"] == 0
    assert result.metrics["number_of_trades"] == 1
    assert result.metrics["number_of_fills"] == 3
    assert result.metrics["turnover"] == pytest.approx(buy/2000 + 439.78/equity[1] + 539.73/equity[2])
    assert result.by_year.loc[2020, "number_of_trades"] == 0
    assert result.by_year.loc[2021, "number_of_trades"] == 1
    assert result.by_year.loc[2021, "total_return"] == pytest.approx(ending / equity[2] - 1)


def test_future_changes_leave_prefix_unchanged_and_current_close_cannot_change_fills():
    opens = panel([100, 101, 99, 103, 105])
    closes = panel([99, 102, 97, 104, 101])
    def simulate(o, c):
        return run_backtest(o, c, (c < 100).astype(int), o > 0, initial_cash=1000)

    original = simulate(opens, closes)
    changed_o, changed_c = opens.copy(), closes.copy()
    changed_o.iloc[3:] *= 2
    changed_c.iloc[2:] *= 2
    changed = simulate(changed_o, changed_c)
    boundary = original.bars.index[2]
    for attr in ("fills", "positions", "bars"):
        left, right = getattr(original, attr), getattr(changed, attr)
        if attr == "fills":
            pd.testing.assert_frame_equal(left[left.date <= boundary], right[right.date <= boundary])
        elif attr == "positions":
            pd.testing.assert_frame_equal(left.loc[:boundary], right.loc[:boundary])
        else:
            pd.testing.assert_frame_equal(left.iloc[:2], right.iloc[:2])


def test_membership_and_missing_opens_with_staggered_histories():
    cols = ("OLD", "NEW")
    opens = panel([[10, None], [10, None], [None, 30], [12, 31], [None, 32]], cols)
    closes = panel([[10, None], [10, None], [11, 30], [12, 31], [None, 32]], cols)
    universe = panel([[1, 0], [1, 0], [0, 1], [0, 1], [0, 1]], cols).astype(bool)
    targets = panel([[1, 2]] * 5, cols)
    result = run_backtest(opens, closes, targets, universe[["NEW", "OLD"]], initial_cash=100)
    np.testing.assert_equal(result.positions.to_numpy(), [[0, 0], [1, 0], [1, 0], [0, 2], [0, 2]])
    assert result.fills["instrument"].tolist() == ["OLD", "OLD", "NEW"]
    assert result.trades["instrument"].tolist() == ["OLD"]


def test_inputs_filtered_before_alignment_and_trading_by_kolkata_date():
    cutoff = pd.Timestamp(RESEARCH_CUTOFF, tz="Asia/Kolkata")
    dates = pd.date_range(end=cutoff + pd.Timedelta(days=1), periods=4).tz_convert("UTC")
    prices = panel([100, 101, 102, -1], dates=dates)
    targets = panel([1, 1, 0, -9], dates=dates)
    venues = panel(["NSE", "NSE", "NSE", "invalid"], dates=dates)
    run = run_backtest(prices, prices, targets, (prices > 0).iloc[:-1],
                       initial_cash=1000, exchange=venues)
    assert run.bars.index[-1] == cutoff
    assert len(run.fills) == 1
    assert run.positions.iloc[-1, 0] == 1
    assert run.trades.empty


def test_flat_or_single_bar_results():
    price = panel([10])
    r = run_backtest(price, price, price, price > 0, initial_cash=100)
    assert r.trades.empty and r.fills.empty
    assert r.metrics[["turnover", "number_of_trades", "total_cost", "max_drawdown"]].eq(0).all()
    assert r.metrics[["cagr", "win_rate", "volatility", "sharpe", "sortino"]].isna().all()


def test_invalid_inputs_refuse_unfunded_or_unvalued_positions():
    price = panel([10, 10])
    target = panel([1, 1])
    eligible = price > 0
    with pytest.raises(ValueError, match="Insufficient cash"):
        run_backtest(price, price, target, eligible, initial_cash=10)
    with pytest.raises(ValueError, match="Missing close for held A"):
        run_backtest(price, panel([10, None]), target, eligible, initial_cash=20)
    with pytest.raises(ValueError, match="matching research dates"):
        run_backtest(price, price, target.iloc[:1], eligible, initial_cash=20)
    with pytest.raises(ValueError, match="whole share"):
        run_backtest(price, price, target * .5, eligible, initial_cash=20)
    with pytest.raises(ValueError, match="exchange tariff"):
        run_backtest(price, price, target, eligible, initial_cash=20, exchange="unknown")


def test_weekly_risk_metrics_from_hand_calculated_returns():
    # Entry at 100, then weekly closing marks 110, 88, 132 on one held share.
    dates = pd.date_range("2019-01-04", periods=4, freq="W-FRI")
    op = panel([100] * 4, dates=dates)
    close = panel([100, 110, 88, 132], dates=dates)
    r = run_backtest(op, close, op * .01, op > 0, initial_cash=200, interval="week")
    spent = 100.05 * (1 + .001 + .00015 + 1.18 * (.0000307 + .000001 + 1e-9))
    nav = [200, 310 - spent, 288 - spent, 332 - spent]
    returns = [nav[i] / nav[i-1] - 1 for i in (1, 2, 3)]
    mean = sum(returns) / 3
    vol = (sum((x - mean)**2 for x in returns) / 2 * 52)**.5
    downside = (-returns[1]) * (52 / 3)**.5
    expected = {
        "cagr": (nav[-1]/200)**(365.25/21) - 1, "volatility": vol,
        "sharpe": mean * 52 / vol, "sortino": mean * 52 / downside,
        "max_drawdown": nav[2]/nav[1] - 1, "turnover": 100.05/200,
        "number_of_trades": 0, "number_of_fills": 1,
        "total_return": nav[-1]/200 - 1, "total_cost": spent - 100,
    }
    for name, value in expected.items():
        assert r.metrics[name] == pytest.approx(value)
        assert r.by_year.loc[2019, name] == pytest.approx(value)


def test_win_rate_counts_completed_positions_and_costs_can_reverse_a_gain():
    # Two closed trades and a third still open. A ₹1 gross gain loses after fees.
    opens = panel([100, 100, 101, 90, 130, 90])
    targets = panel([1, 0, 1, 0, 1, 0])
    run = run_backtest(opens, opens, targets, opens > 0, initial_cash=200)
    assert len(run.trades) == 2
    assert run.trades.net_pnl.iloc[0] < 0 < run.trades.net_pnl.iloc[1]
    assert run.metrics["win_rate"] == .5
    assert run.metrics["number_of_trades"] == 2
    assert run.metrics["number_of_fills"] == 5
    assert run.by_year.loc[2020, "win_rate"] == 0
    assert run.by_year.loc[2021, "win_rate"] == 1


def test_configured_brokerage_is_taxable_and_slippage_changes_execution(tmp_path):
    from src.backtest.costs import DEFAULT_COSTS

    config = tmp_path / "costs.toml"
    config.write_text(DEFAULT_COSTS.read_text().replace("brokerage = 0.0", "brokerage = 0.002")
                      .replace("slippage_bps = 5.0", "slippage_bps = 10.0"))
    prices = panel([100, 100])
    run = run_backtest(prices, prices, panel([1, 0]), prices > 0, initial_cash=200,
                       cost_config=config)
    fill = run.fills.iloc[0]
    assert fill.fill_price == pytest.approx(100.1)
    assert fill.brokerage == pytest.approx(.2002)
    assert fill.gst == pytest.approx(.18 * 100.1 * (.002 + .0000307 + .000001 + 1e-9))


def test_long_only_delivery_costs_and_cash_when_no_signal():
    """docs/methodology.md: long-only, no shorts; no signal = cash; delivery (CNC) costs with STT on buy AND sell."""
    prices = panel([100.0, 100.0, 110.0, 110.0, 110.0])
    # Short targets are refused.
    with pytest.raises(ValueError, match="nonnegative"):
        run_backtest(prices, prices, panel([0, -10, 0, 0, 0]), prices > 0, initial_cash=10_000)
    # No signal at all: no fills, no costs, equity stays in cash.
    flat = run_backtest(prices, prices, panel([0, 0, 0, 0, 0]), prices > 0, initial_cash=10_000)
    assert flat.fills.empty and flat.bars.equity.eq(10_000).all() and flat.bars.cash.eq(10_000).all()
    # Buy 10 at day 1's open, sell at day 3's open: STT 0.1% is charged on both sides (delivery),
    # stamp only on the buy, DP only on the sell.
    run = run_backtest(prices, prices, panel([10, 10, 0, 0, 0]), prices > 0, initial_cash=10_000)
    buy, sell = run.fills.iloc[0], run.fills.iloc[1]
    assert buy.shares == 10 and sell.shares == -10
    assert buy.stt == pytest.approx(buy.value * 0.001) and sell.stt == pytest.approx(sell.value * 0.001)
    assert buy.stamp > 0 and sell.stamp == 0 and buy.dp == 0 and sell.dp > 0
    assert run.positions.iloc[-1, 0] == 0 and run.bars.cash.iloc[-1] == run.bars.equity.iloc[-1]


def test_suspension_holds_position_and_strategy_decides_after_resumption():
    """User rule 2026-11-27: hold through a break; after it the strategy's targets decide."""
    opens = panel([10, 11, 12, np.nan, np.nan, 4, 5, 6])
    closes = panel([10, 12, 12, np.nan, np.nan, 4, 5, 6])
    tradable = panel([True, True, True, False, False, True, True, True])   # break: bars 3-4
    universe = panel([True] * 8)
    # Strategy keeps wanting 10 shares: held through the break, no sell-and-rebuy afterwards.
    keep = run_backtest(opens, closes, panel([10] * 8), universe, trading_eligible=tradable, initial_cash=1000)
    assert keep.positions.A.tolist() == [0, 10, 10, 10, 10, 10, 10, 10]
    assert keep.fills.shares.tolist() == [10]
    assert keep.bars.equity.iloc[2:5].nunique() == 1      # marked at the last tradable close (12)
    # Strategy exits by its own rule (target 0 from the resumption close): sells at the next open.
    exit_ = run_backtest(opens, closes, panel([10, 10, 10, 10, 10, 0, 0, 0]), universe,
                         trading_eligible=tradable, initial_cash=1000)
    assert [d.date() for d in exit_.fills.date] == [opens.index[1].date(), opens.index[6].date()]
    assert exit_.fills.open.tolist() == [11, 5]
    # A target set during the break cannot fill until trading resumes.
    late = run_backtest(opens, closes, panel([0, 0, 0, 10, 10, 10, 10, 10]), universe,
                        trading_eligible=tradable, initial_cash=1000)
    assert [d.date() for d in late.fills.date] == [opens.index[5].date()] and late.fills.open.tolist() == [4]
