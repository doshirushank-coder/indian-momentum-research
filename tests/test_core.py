from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.config import RESEARCH_CUTOFF
from src.features.core import _cross_age, build, compute_core, load_config, native_traded_value


def candles(dates, close, volume=None):
    close = np.asarray(close, dtype=float)
    return pd.DataFrame({
        "date": dates,
        "isin": "INE_TEST",
        "high": close + 1,
        "low": close - 1,
        "close": close,
        "volume": np.arange(len(dates)) + 100 if volume is None else volume,
        "bad_price": False,
        "volume_warmup": False,
    })


def short_config():
    return replace(
        load_config(), ema_lengths=[2, 3], wma_lengths=[3], sma_lengths=[3],
        atr_length=2, extension_sma_length=3, volume_lengths=[2, 3],
        relative_volume_length=2, traded_value_days=3, high_weeks=1,
        stack=["ema_2", "wma_3", "ema_3"], cross=["wma_3", "ema_3"],
    )


def test_core_formulas_and_distinct_native_value():
    cfg = short_config()
    dates = pd.date_range("2024-01-01", periods=6, freq="2D", tz="Asia/Kolkata")
    adjusted = candles(dates, [10, 12, 13, 14, 16, 15], [4, 6, 8, 10, 12, 4])
    native = candles(dates, [100, 120, 130, 140, 160, 150], [10, 20, 30, 40, 50, 60])
    out = compute_core(adjusted, native_traded_value(native, cfg), cfg)

    assert out.ema_3.iloc[:2].isna().all()
    assert out.ma_stack_separate.iloc[:2].isna().all()
    assert out.ema_2.iloc[1] == 11
    assert out.ema_3.iloc[2] == pytest.approx(35 / 3)
    assert out.ema_3.iloc[3] == pytest.approx((35 / 3 + 14) / 2)
    assert out.wma_3.iloc[2] == pytest.approx((10 + 2 * 12 + 3 * 13) / 6)
    assert out.sma_3.iloc[2] == pytest.approx(35 / 3)
    assert out.ma_stack_separate.iloc[2]
    assert not out.ma_stack_separate.iloc[-1]
    assert out.atr_2.iloc[1] == pytest.approx((2 + 3) / 2)
    assert out.atr_2.iloc[2] == pytest.approx((2.5 + 2) / 2)
    assert out.atr_pct.iloc[2] == pytest.approx(2.25 / 13)
    assert out.extension_atr.iloc[2] == pytest.approx((13 - 35 / 3) / 2.25)
    assert out.vol_sma_2.iloc[2] == 7
    assert out.vol_sma_3.iloc[2] == 6
    assert out.rel_volume.iloc[2] == pytest.approx(8 / 7)
    assert out.avg_traded_value.iloc[2] == pytest.approx((1000 + 2400 + 3900) / 3)
    assert out.distance_52w_high.iloc[:4].isna().all()
    assert out.distance_52w_high.iloc[4] == 0
    assert out.distance_52w_high.iloc[5] == pytest.approx(1 - 15 / 16)


def test_cross_both_directions_ties_and_observation_age():
    left = pd.Series([np.nan, 11, 10, 10, 11, 11, 9, 9, 10, 9, 10 + 1e-14, 10])
    right = pd.Series(10.0, index=left.index)
    expected = pd.Series([None, None, None, None, 0, 1, 0, 1, 2, 0, 1, 2], dtype="Int32")
    pd.testing.assert_series_equal(_cross_age(left, right), expected)


def test_52_week_high_uses_calendar_and_closes():
    dates = pd.to_datetime(["2022-01-03", "2023-01-02", "2023-03-08", "2023-03-09"])
    bars = candles(dates, [100, 30, 10, 20])
    bars.loc[1, "high"] = 500
    cfg = load_config()
    out = compute_core(bars, native_traded_value(bars, cfg), cfg)
    assert out.distance_52w_high.iloc[1] == 0
    assert out.distance_52w_high.iloc[2] == pytest.approx(1 - 10 / 30)
    assert out.distance_52w_high.iloc[3] == pytest.approx(1 - 20 / 30)


def test_warmup_masks_all_volume_indicators_and_invalid_native_row_is_skipped():
    cfg = short_config()
    dates = pd.date_range("2024-01-01", periods=7, tz="Asia/Kolkata")
    bars = candles(dates, [10] * 7, [0, 0, 0, 0, 20, 20, 20])
    bars.loc[4:5, "volume_warmup"] = True
    native = bars.copy()
    native.loc[5, ["bad_price", "volume"]] = [True, 10000]
    traded_value = native_traded_value(native, cfg)
    assert (bars["isin"][5], dates[5]) not in traded_value
    out = compute_core(bars, traded_value, cfg)
    volume_columns = ["vol_sma_2", "vol_sma_3", "rel_volume", "avg_traded_value"]
    assert out.loc[4:5, volume_columns].isna().all().all()
    assert out.loc[4:5, "atr_2"].eq(2).all()
    assert pd.isna(out.rel_volume.iloc[3])
    assert out.avg_traded_value.iloc[3] == 0
    assert out.avg_traded_value.iloc[6] == pytest.approx(400 / 3)


@pytest.mark.parametrize("weekly", [False, True], ids=["daily", "weekly"])
def test_every_feature_is_unchanged_when_future_bars_are_appended(weekly):
    cfg = load_config()
    days = pd.date_range("2012-01-01", periods=4200, freq="D", tz="Asia/Kolkata")
    x = np.arange(len(days))
    daily = candles(days, 100 + x / 50 + np.sin(x / 140) * 50)
    split = 3900
    prefix = daily.iloc[:split]
    # Include a large future price and volume change within the research period.
    daily.loc[split:, ["close", "high", "low", "volume"]] *= 10

    def timeframe(frame):
        if not weekly:
            return frame
        fridays = frame.date + pd.to_timedelta((4 - frame.date.dt.day_of_week) % 7, unit="D")
        return (frame.assign(week_ending=fridays).groupby("week_ending").agg(
            date=("date", "last"), isin=("isin", "last"), close=("close", "last"),
            high=("high", "max"), low=("low", "min"), volume=("volume", "sum"),
            bad_price=("bad_price", "any"), volume_warmup=("volume_warmup", "any"),
        ).reset_index().loc[lambda f: f.week_ending <= frame.date.iloc[-1]])

    before = compute_core(timeframe(prefix), native_traded_value(prefix, cfg), cfg)
    after = compute_core(timeframe(daily), native_traded_value(daily, cfg), cfg)
    for col in before.drop(columns=["bad_price", "volume_warmup"]):
        assert before[col].notna().any(), col
    pd.testing.assert_frame_equal(before, after.iloc[:len(before)])


def test_t12_rebasing_preserves_ratios_and_signals():
    cfg = short_config()
    dates = pd.date_range("2024-01-01", periods=14, tz="Asia/Kolkata")
    bars = candles(dates, [10, 10, 10, 11, 12, 13, 14, 15, 14, 12, 10, 9, 11, 12])
    native = native_traded_value(bars, cfg)
    before = compute_core(bars, native, cfg)
    rebased = bars.assign(
        high=bars.high / 3, low=bars.low / 3, close=bars.close / 3, volume=bars.volume * 3,
    )
    after = compute_core(rebased, native, cfg)

    price_levels = ["ema_2", "ema_3", "wma_3", "sma_3", "atr_2"]
    volume_levels = ["vol_sma_2", "vol_sma_3"]
    pd.testing.assert_frame_equal(before[price_levels] / 3, after[price_levels])
    pd.testing.assert_frame_equal(before[volume_levels] * 3, after[volume_levels])
    stable = before.columns.difference(price_levels + volume_levels)
    pd.testing.assert_frame_equal(before[stable], after[stable])


def test_cutoff_filters_daily_native_and_the_weekly_bucket():
    cfg = short_config()
    cutoff = pd.Timestamp(RESEARCH_CUTOFF, tz="Asia/Kolkata")
    dates = pd.date_range(cutoff - pd.Timedelta(days=7), periods=9)
    daily = candles(dates, np.arange(9) + 10)
    native = native_traded_value(daily, cfg)
    assert native.index.get_level_values("date").max() == cutoff
    assert compute_core(daily, native, cfg).date.max() == cutoff
    week = daily.iloc[[-8, -2]].assign(week_ending=[cutoff - pd.Timedelta(days=1), dates[-1]])
    out = compute_core(week, native, cfg)
    assert out.date.tolist() == [dates[1]]
    assert "week_ending" in out


def test_build_writes_both_timeframes_and_samples_daily_liquidity(tmp_path):
    dates = pd.date_range("2024-01-01", periods=5, tz="Asia/Kolkata")
    native = candles(dates, [10., 20., 30., 40., 50.], [10, 10, 10, 10, 10])
    adjusted = candles(dates, [1., 2., 3., 4., 5.], [10, 10, 10, 10, 10])
    weekly = adjusted.iloc[[-2]].assign(week_ending=dates[-1])
    name = "INE_TEST.parquet"
    for df, dirpath in ((native, "clean_bars/day"), (adjusted, "adjusted/day"), (weekly, "adjusted/week")):
        directory = tmp_path / dirpath
        directory.mkdir(parents=True)
        df.to_parquet(directory / name, index=False)

    output = tmp_path / "features/core"
    arguments = (tmp_path / "adjusted", tmp_path / "clean_bars/day", output, short_config())
    counts = build(*arguments)
    assert counts == {"day": {"files": 1, "rows": 5}, "week": {"files": 1, "rows": 1}}
    assert build(*arguments) == counts
    week = pd.read_parquet(output / "week" / name)
    assert week.iloc[0].avg_traded_value == 300
    assert week.iloc[0].week_ending == dates[-1]
    day = pd.read_parquet(output / "day" / name)
    assert day.iloc[-1].avg_traded_value == 400
    assert day.iloc[-1].ema_3 == 4

    native.iloc[1:].to_parquet(tmp_path / "clean_bars/day" / name, index=False)
    with pytest.raises(ValueError, match="daily keys differ"):
        build(*arguments)
