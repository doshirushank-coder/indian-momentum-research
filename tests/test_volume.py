from dataclasses import replace

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.config import RESEARCH_CUTOFF
from src.features.volume import base_start, build, compute_volume_features, load_settings


def candles(closes, volumes, start="2020-01-01"):
    return pd.DataFrame({
        "date": pd.date_range(start, periods=len(closes), freq="D", tz="Asia/Kolkata"),
        "high": closes,
        "low": closes,
        "close": closes,
        "volume": volumes,
        "volume_warmup": False,
        "bad_price": False,
    })


def test_standard_pocket_pivot_uses_previous_ten_sessions_and_strict_volume():
    bars = candles([100, 98] + [98] * 8 + [97, 99, 100], [50, 30] + [100] * 8 + [10, 30, 11])
    out = compute_volume_features(bars)
    assert pd.isna(out.pp_signal.iloc[10])
    assert out.pp_signal.iloc[11:].tolist() == [False, True]
    # An optional SMA filter rejects the last pivot here because SMA(1) equals the close.
    cfg = replace(load_settings(), pocket_pivot_close_sma_days=1)
    assert not compute_volume_features(bars, cfg).pp_signal.iloc[-1]
    cfg = replace(load_settings(), volume_average_days=2, pocket_pivot_min_vol_vs_avg=1.0)
    assert not compute_volume_features(bars, cfg).pp_signal.iloc[-1]


def test_current_bar_relative_volume_and_up_down_metrics():
    cfg = replace(load_settings(), up_down_days=3, relative_volume_days=3, volume_average_days=4)
    bars = candles([100, 110, 100, 100, 101, 102, 103], [10, 30, 20, 100, 10, 20, 30])
    out = compute_volume_features(bars, cfg)
    assert pd.isna(out.up_day_count.iloc[2])
    assert out.up_day_count.iloc[3:].tolist() == [1, 1, 2, 3]
    assert out.up_down_volume_ratio.iloc[3] == 30 / 20
    assert out.up_down_volume_ratio.iloc[4] == 10 / 20
    assert pd.isna(out.up_down_volume_ratio.iloc[5])
    assert out.relative_volume.iloc[3] == pytest.approx(100 / ((30 + 20 + 100) / 3))
    assert out.vol_vs_avg50.iloc[3] == pytest.approx(100 / ((10 + 30 + 20 + 100) / 4))


def test_dry_red_and_strong_red_windows_follow_each_rows_known_base():
    cfg = replace(load_settings(), relative_volume_days=3, strong_red_days=(2, 3))
    bars = candles([100, 100, 99, 98, 99, 100], [10, 10, 40, 1, 10, 10])
    dates = bars.date.dt.tz_localize(None)
    bars["base_start"] = [pd.NaT, pd.NaT, dates[2], dates[2], dates[3], dates[4]]
    out = compute_volume_features(bars, cfg)
    assert out.relative_volume.iloc[2] == 2.0
    assert out.strong_red_day.iloc[2:].tolist() == [True, False, False, False]
    assert out.dry_up_red_day.iloc[2:].tolist() == [False, True, False, False]
    assert out.strong_red_last_2.iloc[2:].tolist() == [True, True, False, False]
    assert out.strong_red_last_3.iloc[2:].tolist() == [True, True, True, False]
    assert out.strong_red_in_base.iloc[2:].tolist() == [True, True, False, False]
    assert out.dry_up_in_base.iloc[2:].tolist() == [False, True, True, False]
    assert out.strong_red_in_base.iloc[:2].isna().all()
    assert compute_volume_features(bars.drop(columns="base_start"), cfg).dry_up_in_base.isna().all()
    bars.loc[2, "base_start"] = dates[3]
    with pytest.raises(ValueError, match="base_start"):
        compute_volume_features(bars, cfg)


def test_volume_records_require_strict_high_and_expire_from_year_window():
    cfg = replace(load_settings(), year_days=3)
    out = compute_volume_features(candles([100] * 6, [10, 5, 8, 8, 9, 11]), cfg)
    assert out.volume_high_year.iloc[:2].isna().all()
    assert out.volume_high_year.iloc[2:].tolist() == [False, False, True, True]
    assert pd.isna(out.volume_high_ever.iloc[0])
    assert out.volume_high_ever.iloc[1:].tolist() == [False, False, False, False, True]


def test_shakeout_uses_todays_wma_and_strict_crossings():
    cfg = replace(load_settings(), shakeout_wma_days=2)
    bars = candles([100, 103, 106, 106], [10] * 4)
    bars["low"] = [100, 101, 105, 100]
    out = compute_volume_features(bars, cfg)
    # WMA on rows 1–3 is 102, 105, 106 respectively.
    assert pd.isna(out.shakeout_day.iloc[0])
    assert out.shakeout_day.iloc[1:].tolist() == [True, False, False]


def test_fake_breakout_uses_atr_percent_and_inclusive_volume_limit():
    cfg = replace(load_settings(), atr_days=3, relative_volume_days=3)
    bars = candles([100, 100, 103], [10, 10, 20])
    out = compute_volume_features(bars, cfg)
    # ATR is (0 + 0 + 3)/3 = 1, close return is 3%, relative volume is 1.5.
    assert out.relative_volume.iloc[-1] == 1.5
    assert out.fake_breakout_day.iloc[-1]
    bars.loc[2, "volume"] = 21
    assert not compute_volume_features(bars, cfg).fake_breakout_day.iloc[-1]
    bars.loc[2, ["volume", "high"]] = [20, 110]
    assert not compute_volume_features(bars, cfg).fake_breakout_day.iloc[-1]


def test_switch_warmup_masks_volume_but_preserves_price_only_shakeout():
    cfg = replace(load_settings(), pocket_pivot_days=2, relative_volume_days=2, volume_average_days=2,
                  up_down_days=2, year_days=3, shakeout_wma_days=2, atr_days=2, strong_red_days=(2,))
    bars = candles([100, 99, 100, 98, 101, 103], [10, 20, 30, 50, 15, 80])
    bars["low"] -= 3
    bars.loc[2:4, "volume_warmup"] = True
    bars["base_start"] = bars.date.iloc[1]
    bars.loc[0, "base_start"] = pd.NaT
    out = compute_volume_features(bars, cfg)
    assert out.drop(columns=["date", "shakeout_day", "in_base"]).iloc[2:5].isna().all().all()
    assert out.shakeout_day.iloc[4]
    assert out.relative_volume.iloc[5] == pytest.approx(80 / ((15 + 80) / 2))
    assert out.pp_signal.iloc[5]
    assert pd.isna(out.strong_red_last_2.iloc[5])


def test_zero_volume_never_emits_a_volume_event_and_bad_close_has_no_direction():
    cfg = replace(load_settings(), relative_volume_days=2, up_down_days=2)
    zero = compute_volume_features(candles([100, 101, 99, 100], [0] * 4), cfg)
    assert zero.drop(columns=["date", "shakeout_day", "in_base"]).isna().all().all()
    bars = candles([100, 101, 90, 95, 96], [10, 10, 100, 10, 10])
    bars.loc[2, "bad_price"] = True
    out = compute_volume_features(bars, cfg)
    assert out.strong_red_day.iloc[2:4].isna().all()
    assert not out.strong_red_day.iloc[4]


def test_appended_future_bars_leave_every_earlier_feature_unchanged():
    cfg = replace(load_settings(), pocket_pivot_days=2, volume_average_days=2, relative_volume_days=2,
                  up_down_days=2, year_days=3, shakeout_wma_days=2, atr_days=2, strong_red_days=(2, 3))
    bars = candles([100, 99, 101, 98, 150, 90, 90, 300], [10, 20, 60, 5, 30, 150, 5, 500])
    bars["low"] -= 1
    bars["base_start"] = bars.date.shift(2)
    full = compute_volume_features(bars, cfg)
    assert not full.drop(columns="date").iloc[:5].isna().all().any()
    for end in range(1, len(bars)):
        prefix = compute_volume_features(bars.iloc[:end], cfg)
        assert_frame_equal(prefix, full.iloc[:end])


def test_parquet_build_filters_cutoff_sorts_and_preserves_source(tmp_path):
    cutoff = pd.Timestamp(RESEARCH_CUTOFF)
    bars = candles([100, 101, 500], [10, 20, 1_000], cutoff - pd.Timedelta(days=1))
    inputs = tmp_path / "input"
    outputs = tmp_path / "output"
    inputs.mkdir()
    path = inputs / "INE000A01001.parquet"
    bars.iloc[::-1].to_parquet(path, index=False)
    original = path.read_bytes()
    assert build(inputs, outputs) == (1, 2)
    result = pd.read_parquet(outputs / path.name)
    expected = compute_volume_features(bars.iloc[:2])
    assert_frame_equal(result, expected)
    assert build(inputs, outputs) == (1, 2)
    assert_frame_equal(pd.read_parquet(outputs / path.name), expected)
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="separate directory"):
        build(inputs, inputs)


def test_parquet_build_uses_optional_base_start(tmp_path):
    cfg = replace(load_settings(), relative_volume_days=3)
    bars = candles([100, 100, 99, 98, 100], [10, 10, 40, 1, 10])
    bars["base_start"] = bars.date.iloc[2]
    bars.loc[:1, "base_start"] = pd.NaT
    inputs = tmp_path / "input"
    outputs = tmp_path / "output"
    inputs.mkdir()
    name = "INE000A01001.parquet"
    bars.to_parquet(inputs / name, index=False)
    assert build(inputs, outputs, cfg) == (1, len(bars))
    out = pd.read_parquet(outputs / name)
    assert out.strong_red_in_base.iloc[2:].tolist() == [True, True, True]
    assert out.dry_up_in_base.iloc[2:].tolist() == [False, True, True]


def test_base_starts_at_the_swing_top_needs_eight_bars_and_closes_within_12pct():
    # rise to a top of 110 (bar 4), then drift sideways within 12% below it; then a close 13% below the top
    closes = [100, 103, 106, 108, 110, 104, 101, 100, 99, 102, 103, 101, 100, 95.7]
    bars = candles(closes, [10] * len(closes))
    s = base_start(bars, lookback=40, min_bars=8, max_depth=0.12)
    top = bars.date.iloc[4]
    assert s.iloc[:11].isna().all()                  # bars 4..10: fewer than 8 bars since the top (bar 11 is the 8th)
    assert (s.iloc[11:13] == top).all()
    assert pd.isna(s.iloc[13])                       # 95.7 < 0.88 x 110 = 96.8: no longer a base
    # point in time: values on day t do not change when later bars are removed
    for t in range(len(bars)):
        part = base_start(bars.iloc[:t + 1], 40, 8, 0.12)
        assert part.iloc[-1] is s.iloc[t] or part.iloc[-1] == s.iloc[t] or (pd.isna(part.iloc[-1]) and pd.isna(s.iloc[t]))
    # a top older than the lookback is forgotten; the latest equal high is the top
    flat = candles([100] * 50, [10] * 50)
    assert base_start(flat, 40, 8, 0.12).iloc[-1] == flat.date.iloc[-1] or pd.isna(base_start(flat, 40, 8, 0.12).iloc[-1])


def test_volume_features_use_the_configured_base():
    closes = [100, 103, 106, 108, 110, 104, 101, 100, 99, 102, 103, 101, 100]
    vols = [10, 10, 10, 10, 10, 50, 10, 10, 2, 10, 10, 10, 10]           # strong red at bar 5, quiet red at bar 8
    bars = candles(closes, vols)
    cfg = replace(load_settings(), relative_volume_days=3, base_lookback=40, base_min_bars=8, base_max_depth=0.12)
    out = compute_volume_features(bars, cfg)
    assert out.in_base.tolist() == [False] * 11 + [True, True]
    assert out.strong_red_in_base.iloc[11:].tolist() == [True, True]
    assert out.dry_up_in_base.iloc[11:].tolist() == [True, True]
    assert out.strong_red_in_base.iloc[:11].isna().all()              # no base -> unknown, not False
