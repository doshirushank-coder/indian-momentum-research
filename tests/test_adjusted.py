import numpy as np
import pandas as pd

from src.config import RESEARCH_CUTOFF
from src.data.adjusted import adjusted_daily, build, read_share_events
from src.data.quality import weekly_bars
from src.data.stitch import OHLC, TZ

ISIN = "INE000A01010"


def candles(dates, closes, returns, excluded=None, volume=100):
    close = np.array(closes, dtype=float)
    return pd.DataFrame({
        "date": pd.DatetimeIndex(dates, tz=TZ), "isin": ISIN,
        "open": close * 0.95, "high": close * 1.1, "low": close * 0.9, "close": close,
        "volume": volume, "clean_return": returns,
        "excluded_return": excluded if excluded is not None else False,
        "bad_price": False, "price_link_unverified": False, "volume_warmup": False,
    })


def test_chain_uses_clean_returns_and_preserves_candle_shape():
    bars = candles(pd.date_range("2020-04-01", periods=5), [100, 121, 30, 50, 99],
                   [0.75, 0.10, -0.50, np.nan, -0.10], [False, False, True, False, False])
    before = bars.copy()
    daily = adjusted_daily(bars.iloc[::-1])
    np.testing.assert_allclose(daily.close.pct_change().iloc[1:], [0.10, 0, 0, -0.10])
    assert daily.close.iloc[-1] == bars.close.iloc[-1]
    factors = daily.share_factor * daily.price_factor
    np.testing.assert_allclose(daily[OHLC], bars[OHLC].mul(factors, axis=0))
    assert daily.high.ge(daily[["open", "close"]].max(axis=1)).all()
    assert daily.low.le(daily[["open", "close"]].min(axis=1)).all()
    pd.testing.assert_series_equal(daily.volume, bars.volume.astype(float))
    pd.testing.assert_frame_equal(bars, before)


def test_volume_adjusts_only_for_excluded_share_actions_and_conserves_share_value(tmp_path):
    bars = candles(pd.date_range("2020-04-01", periods=6), [100, 50, 25, 20, 20, 100],
                   [np.nan, np.nan, 0, np.nan, np.nan, np.nan],
                   [False, True, False, True, True, True], volume=[100, 200, 200, 200, 200, 40])
    path = tmp_path / "calendar_matches.csv"
    actions = [
        (1, "Bonus 1:1", 0.5),
        (1, "BON 1:1", 0.5),  # Same terms in the supplement.
        (2, "Split", 0.5),  # A usable the data cleaning return must not trigger a second conversion.
        (3, "Rights issue", 0.8),  # A generic factor does not establish a share-unit change.
        (5, "Consolidation 5 for 1", 5.0),
    ]
    pd.DataFrame(
        [(ISIN, bars.date[i], bars.date[i], subject, factor) for i, subject, factor in actions],
        columns=["isin", "date", "ex_date", "subject", "terms_factor"],
    ).to_csv(path, index=False)

    daily = adjusted_daily(bars, read_share_events(path)[ISIN])
    np.testing.assert_allclose(daily.share_factor, [2.5, 5, 5, 5, 5, 1])
    np.testing.assert_allclose(daily.volume, [40] * 6)
    np.testing.assert_allclose(daily.price_factor, [0.4, 0.4, 0.8, 1, 1, 1])
    value = daily.close * daily.volume
    np.testing.assert_allclose(value, bars.close * bars.volume * daily.price_factor)
    assert value.iat[4] == bars.close.iat[4] * bars.volume.iat[4]
    assert daily.price_factor.iat[0] == daily.price_factor.iat[1]


def test_combined_terms_count_once_and_use_t5_observation_date(tmp_path):
    path = tmp_path / "calendar_matches.csv"
    path.write_text(
        "isin,date,ex_date,subject,terms_factor\n"
        f"{ISIN},2020-04-06 00:00:00+05:30,2020-04-01 00:00:00+05:30,Bonus,0.5\n"
        f"{ISIN},2020-04-06 00:00:00+05:30,2020-04-01 00:00:00+05:30,Split,0.2\n"
        f"{ISIN},2020-04-06 00:00:00+05:30,2020-04-01 00:00:00+05:30,BON 1:1/FVSPLIT,0.1\n"
    )
    assert read_share_events(path) == {ISIN: {pd.Timestamp("2020-04-06", tz=TZ): 0.1}}


def test_bad_candles_keep_the_chain_and_are_flagged():
    bars = candles(["2020-04-01", "2020-04-02", "2020-04-03"], [100, 0, 110],
                   [np.nan, np.nan, np.nan])
    bars.loc[1, "bad_price"] = True
    daily = adjusted_daily(bars)
    assert daily.close.tolist() == [110, 110, 110]
    assert daily.loc[1, OHLC].tolist() == [110, 110, 110, 110]
    assert daily.bad_price.tolist() == [False, True, False]
    assert pd.isna(daily.price_factor.iat[1])
    assert weekly_bars(daily).bad_price.tolist() == [True]


def test_weekly_build_uses_adjusted_bars_and_completed_friday_buckets(tmp_path):
    bars = candles(["2020-04-07", "2020-04-09", "2020-04-15"], [100, 55, 60],
                   [np.nan, 0.10, 60 / 55 - 1], volume=[20, 30, 40])
    source = tmp_path / "clean" / "day"
    source.mkdir(parents=True)
    filename = f"{ISIN}.parquet"
    bars.to_parquet(source / filename, index=False)
    calendar = tmp_path / "calendar_matches.csv"
    calendar.write_text("isin,date,ex_date,subject,terms_factor\n")
    output = tmp_path / "adjusted"
    report = tmp_path / "results" / "report.md"
    build(source, output, calendar, report)

    daily = pd.read_parquet(output / "day" / filename)
    weekly = pd.read_parquet(output / "week" / filename)
    assert daily.close.iat[-1] == 60
    assert weekly.date.dt.day.tolist() == [9, 15]  # Good Friday and a one-candle week.
    assert weekly.week_ending.dt.day.tolist() == [10, 17]
    assert weekly.sessions.tolist() == [2, 1]
    np.testing.assert_allclose(weekly[[*OHLC, "volume"]],
                               [[47.5, 60.5, 45, 55, 50], [57, 66, 54, 60, 40]])
    assert weekly_bars(daily, asof="2020-04-15").date.dt.day.tolist() == [9]
    assert "Built all **1 ISINs**" in report.read_text()
    pd.testing.assert_frame_equal(pd.read_parquet(source / filename), bars)


def test_holdout_cannot_change_research_adjustments():
    cutoff = pd.Timestamp(RESEARCH_CUTOFF)
    dates = cutoff + pd.to_timedelta([-1, 0, 1], unit="D")
    bars = candles(dates, [50, 60, 1_000], [np.nan, 0.2, np.nan], [False, False, True])
    future_action = {bars.date.iat[-1]: 4.0}
    pd.testing.assert_frame_equal(adjusted_daily(bars, future_action), adjusted_daily(bars.iloc[:2]))
    assert adjusted_daily(bars.iloc[[1]]).close.tolist() == [60]


def test_later_share_event_changes_levels_but_preserves_prefix_returns():
    bars = candles(["2020-04-01", "2020-04-02", "2020-04-03"], [100, 110, 55],
                   [np.nan, 0.1, np.nan], [False, False, True])
    prefix = adjusted_daily(bars.iloc[:2])
    full = adjusted_daily(bars, {bars.date.iat[2]: 0.5}).iloc[:2]
    np.testing.assert_allclose(full.close, prefix.close * 0.5)
    np.testing.assert_allclose(full.volume, prefix.volume * 2)
    np.testing.assert_allclose(full.close.pct_change(), prefix.close.pct_change())
    np.testing.assert_allclose(full.close * full.volume, prefix.close * prefix.volume)
