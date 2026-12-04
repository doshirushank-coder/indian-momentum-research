"""Hand-calculated the label grid paths. Session zero is the signal, session one the entry."""
import numpy as np
import pandas as pd
import pytest

from src.backtest.costs import DEFAULT_COSTS, price_fills
from src.config import ML_STUDY_CUTOFF
from src.models import labels as l


@pytest.fixture
def bars():
    dates = pd.bdate_range("2020-01-02", periods=64, tz=l.ZONE)
    d = pd.DataFrame({"date": dates, "open": 100., "high": 101., "low": 99., "close": 100.,
                      "exchange": "NSE", "series": "EQ", "bad_price": False, "atr_14": 2.,
                      "ema_21": 99., "wma_50": 97., "ema_50": 95., "ema_100": 94.,
                      "pivot_in_forecast_window": False})
    for i in (1, 2, 3):
        d[f"pp_m_R{i}"] = 104. + 2*i
        d[f"ppf_m_R{i}"] = 114. + 2*i
    return d


def candidate(bars, rider=None, signal=0):
    return dict(isin="A", date=bars.date[signal], close=bars.close[signal],
                entry_date=bars.date[signal+1], entry_open=bars.open[signal+1], rider_name=rider)


def run(bars, rider=None, **kwargs):
    c = pd.DataFrame([candidate(bars, rider)])
    return l.stock_labels(c, bars, pd.DatetimeIndex(bars.date), l.study_settings(), **kwargs).to_pylist()[0]


def fields(row, pair):
    return tuple(row[f"{pair}__{f}"] for f in ("outcome", "hit", "exit_reason", "sessions", "r"))


def check(row, pair, expected, realized):
    *actual, r = fields(row, pair)
    assert tuple(actual) == expected
    assert r == pytest.approx(realized, rel=2e-6, abs=1e-7)


def net_r(entry, sale, risk, buy_venue="NSE", sell_venue="NSE"):
    def fills(shares):
        return price_fills(pd.DataFrame({"open": [entry, sale], "shares": [shares, -shares],
                                         "exchange": [buy_venue, sell_venue]}), DEFAULT_COSTS).cash_flow
    q = np.floor(1_000_000 / -fills(1).iloc[0])
    buy, sell = fills(q)
    return (sell / -buy - 1) / risk


@pytest.mark.parametrize("day,ohlc,outcome,reason,sale", [
    (1, (100, 104, 99, 101), l.TARGET, l.TARGET_TOUCH, 104),
    (1, (100, 101, 98, 99), l.STOP, l.STOP_TOUCH, 98),
    (1, (100, 105, 97, 101), l.STOP, l.STOP_TOUCH, 98),
    (2, (94, 105, 92, 103), l.STOP, l.STOP_OPEN, 94),
    (2, (108, 110, 96, 101), l.TARGET, l.TARGET_OPEN, 108),
    (1, (96, 108, 95, 101), l.STOP, l.STOP_OPEN, 96),
])
def test_standing_orders_and_gaps(bars, day, ohlc, outcome, reason, sale):
    bars.loc[day, l.OHLC] = ohlc
    check(run(bars), "atr1__atr2", (outcome, int(outcome == l.TARGET), reason, day),
          net_r(bars.open[1], sale, .02))


@pytest.mark.parametrize("next_open,outcome,reason", [(107., l.EMA50, l.EMA_OPEN), (94., l.STOP, l.STOP_OPEN)])
def test_ema50_close_exit_and_open_priority(bars, next_open, outcome, reason):
    # Equal close survives, next close strictly below EMA50 queues the sale.
    bars.loc[1:2, "ema_50"] = [100., 101.]
    bars.loc[3, l.OHLC] = (next_open, 108., 93., 99.)
    check(run(bars), "atr1__atr2", (outcome, 0, reason, 3), net_r(100., next_open, .02))


@pytest.mark.parametrize("rider,expected_level,avg", [
    (None, 97., "wma_50"), ("ema_21", 97., "wma_50"),
    ("wma_50", 95., "ema_50"), ("ema_50", 95., "ema_50"), ("ema_100", 94., "ema_100"),
])
def test_next_average_follows_t23_selection_and_close(bars, rider, expected_level, avg):
    bars.loc[0, "pp_m_R3"] = 125.
    bars.loc[1:2, "low"] = 93.  # wicks below average, above 8% floor
    bars.loc[2, avg] = 101.     # selected average rises
    bars.loc[2, "close"] = 97.5  # close below the average AND below the 1 x ATR floor (98): review §14
    bars.loc[3, l.OHLC] = (96., 101., 94., 99.)
    reason = l.EMA_OPEN if avg == "ema_50" else l.NEXT_AVG
    check(run(bars, rider), "next_avg__R3", (l.EMA50 if avg == "ema_50" else l.STOP, 0, reason, 3),
          net_r(100., 96., (100-expected_level)/100))


def test_highest_breached_close_level_and_pending_across_suspension(bars):
    bars.loc[1, ["wma_50", "ema_50"]] = [102., 101.]
    bars.loc[2, ["bad_price", "open"]] = [True, 60.]
    bars.loc[3, l.OHLC] = (105., 108., 104., 106.)
    row = run(bars, "ema_21")
    # review §14: the next-average exit level is never closer than 1 x ATR (98), so the 100 close only breaks EMA50
    check(row, "next_avg__atr4", (l.EMA50, 0, l.EMA_OPEN, 3), net_r(100., 105., .03))
    check(row, "atr1__atr4", (l.EMA50, 0, l.EMA_OPEN, 3), net_r(100., 105., .02))


def test_rr_at_close_inclusive_and_uses_forecast_window(bars):
    bars.loc[0, ["pp_m_R1", "ppf_m_R1", "ppf_m_R2", "ppf_m_R3"]] = [130., 103.99, 104., np.nan]
    bars.loc[0, "pivot_in_forecast_window"] = True
    bars.loc[1, l.OHLC] = (101., 106., 99., 100.)
    bars.loc[1:, ["atr_14", "ppf_m_R2"]] = [50., 200.]
    row = run(bars)
    assert fields(row, "atr1__R1") == fields(row, "atr1__R3") == (None,) * 5
    check(row, "atr1__R2", (l.TARGET, 1, l.TARGET_TOUCH, 1), net_r(101., 104., .02))
    bars.loc[0, "pivot_in_forecast_window"] = False
    assert fields(run(bars), "atr1__R1")[0] == l.TIMEOUT


def test_one_atr_above_the_eight_percent_cap_means_no_trade(bars):
    bars.loc[0, ["atr_14", "wma_50", "pp_m_R2"]] = [10., 80., 116.]      # 1 ATR = 10% > 8% max loss
    row = run(bars)
    for pair in ["atr1__R2", "atr2.5__R2", "next_avg__R2"]:
        assert fields(row, pair) == (None,) * 5


def test_eight_percent_floor_and_capped_risk(bars):
    bars.loc[0, ["atr_14", "wma_50", "pp_m_R2"]] = [3.5, 80., 116.]
    bars.loc[1, l.OHLC] = (103., 104., 92., 96.)
    row = run(bars)
    for pair in ["atr2.5__R2", "next_avg__R2"]:
        check(row, pair, (l.STOP, 0, l.STOP_TOUCH, 1), net_r(103., 92., .08))


def test_timeout_at_sixtieth_close_and_forward_returns(bars):
    bars.loc[1, l.OHLC] = (100.5, 101., 99., 100.)
    bars.loc[20, ["close", "high"]] = [102., 103.]
    bars.loc[60, ["close", "high", "ema_50"]] = [103., 103., 104.]
    bars.loc[61, l.OHLC] = (90., 140., 80., 120.)
    row = run(bars)
    check(row, "atr1__atr2", (l.TIMEOUT, 0, l.LIMIT, 60), net_r(100.5, 103., .02))
    assert [row["forward_20"], row["forward_60"]] == pytest.approx([102/100.5-1, 103/100.5-1])
    assert run(bars.iloc[:61]) == row  # nothing after the last session affects any field


def test_cutoff_empty_per_window_and_parquet_pushdown(bars, tmp_path):
    cutoff = bars.date[20].date()
    bars.loc[1, "high"] = 110.
    row = run(bars, cutoff=cutoff)
    assert fields(row, "atr1__atr2") == (None,) * 5
    assert row["forward_60"] is None and row["forward_20"] == 0.
    bars.loc[21:, l.OHLC] = 900.
    assert run(bars, cutoff=cutoff) == row
    path = tmp_path / "bars.parquet"
    bars.to_parquet(path)
    bounded = l._read(path, ["date", "close"], cutoff)
    assert len(bounded) == 21 and bounded.date.max().date() == cutoff
    assert cutoff < ML_STUDY_CUTOFF


def test_bad_endpoint_does_not_move_horizon_or_erase_an_earlier_exit(bars):
    bars.loc[20, "bad_price"] = True
    bars.loc[60, "bad_price"] = True
    bars.loc[2, "high"] = 105.
    row = run(bars)
    assert row["forward_20"] is row["forward_60"] is None
    assert fields(row, "atr1__atr2")[:4] == (l.TARGET, 1, l.TARGET_TOUCH, 2)
    assert fields(row, "atr1__atr4") == (None,) * 5


def test_fill_venue_and_t7_dp(bars):
    bars.loc[1, ["exchange", "series"]] = ["BSE", "XT"]
    bars.loc[2, "high"] = 105.
    check(run(bars), "atr1__atr2", (l.TARGET, 1, l.TARGET_TOUCH, 2),
          net_r(100., 104., .02, "BSE_X_XT_Z_ZP", "NSE"))


def test_multiple_signals_missing_session_and_zero_risk(bars):
    c = pd.DataFrame([candidate(bars, signal=i) for i in (0, 1, 2)])
    bars.loc[0, "wma_50"] = np.nextafter(100., 0.)  # equal to close within averaging roundoff
    sessions = pd.DatetimeIndex(bars.date.drop(2))
    rows = l.stock_labels(c, bars, sessions, l.study_settings()).to_pylist()
    # review §14: an average at the close is widened to 1 x ATR (98), so the pair is valid (no zero-risk trade)
    assert fields(rows[0], "next_avg__R3")[:4] == (l.TIMEOUT, 0, l.LIMIT, 60)
    assert fields(rows[0], "atr1__atr2")[:4] == (l.TIMEOUT, 0, l.LIMIT, 60)
    for row in rows[1:]:
        assert all(v is None for k, v in row.items() if k not in l.KEY)


def test_entry_opening_at_or_above_the_target_is_no_trade(bars):
    # decided 2026-12-01: the target (104) is gone before the buy, so the pair is not traded
    bars.loc[1, l.OHLC] = (107., 110., 95., 101.)
    assert fields(run(bars), "atr1__atr2") == (None,) * 5
    assert fields(run(bars), "atr1__atr5")[0] is not None          # a higher target (110) is still tradeable


def test_stocks_that_barely_move_get_no_labels(bars):
    bars["atr_pct_50"] = 0.01                                       # 1% < 1.25% minimum
    row = run(bars)
    assert all(row[k] is None for k in row if k.endswith(("__outcome", "__r")))
    bars["atr_pct_50"] = 0.02
    assert run(bars)["atr1__atr2__outcome"] is not None
