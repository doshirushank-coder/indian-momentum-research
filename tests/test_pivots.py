from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from src.config import RESEARCH_CUTOFF
from src.features.pivots import LEVELS, build, load_forecast_calendar, monthly_pivots


def candles(rows):
    return pd.DataFrame(rows, columns=["date", "high", "low", "close"]).assign(
        date=lambda frame: pd.to_datetime(frame.date)
    )


def forecast_calendar(early=(), late=()):
    return pd.Series({pd.Timestamp(date): flag
                      for dates, flag in ((early, False), (late, True))
                      for date in dates}, dtype="boolean")


def test_monthly_levels_and_forecasts_follow_tradingview_equations():
    bars = candles([
        ("2024-01-02", 120, 105, 116),
        ("2024-01-31", 119, 90, 108),
        ("2024-02-01", 109, 101, 105),
        ("2024-02-29", 121, 100, 115),
        ("2024-03-01", 118, 112, 116),
    ])
    result = monthly_pivots(bars, forecast_calendar())
    confirmed = ["pp_m_" + name for name in LEVELS]
    forecast = ["ppf_m_" + name for name in LEVELS]
    assert result.loc[:1, confirmed].isna().all().all()
    expected_february = [106, 122, 136, 152, 168, 184, 92, 76, 62, 48, 34]   # TradingView built-in
    np.testing.assert_allclose(result.loc[2:3, confirmed].to_numpy(),
                               [expected_february, expected_february])
    expected_first_february = [105, 109, 113, 117, 121, 125, 101, 97, 93, 89, 85]
    np.testing.assert_allclose(result.loc[[2], forecast].to_numpy(), [expected_first_february])
    np.testing.assert_array_equal(result.loc[4, confirmed].to_numpy(dtype=float),
                                  result.loc[3, forecast].to_numpy(dtype=float))


def test_regimes_and_contraction_streaks_switch_to_forecast_at_month_end():
    bars = candles([
        ("2024-01-02", 140, 60, 100),
        ("2024-02-01", 130, 70, 100),
        ("2024-03-01", 120, 80, 100),
        ("2024-03-28", 120, 80, 100),
        ("2024-04-01", 110, 90, 100),
        ("2024-04-29", 125, 75, 100),
        ("2024-05-01", 125, 75, 100),
        ("2024-05-31", 126, 75, 125),
        ("2024-07-31", 105, 95, 100),
        ("2024-08-01", 104, 96, 100),
    ])
    calendar = forecast_calendar(early=["2024-03-01", "2024-04-01", "2024-05-01", "2024-08-01"],
                                 late=["2024-03-28", "2024-04-29", "2024-05-31"])
    result = monthly_pivots(bars, calendar)

    assert pd.isna(result.loc[1, "pp_m_regime"])
    assert result.loc[1, "ppf_m_contraction_streak"] == 1
    assert result.loc[2:7, "entry_pivot_regime"].tolist() == [
        "contraction", "contraction", "contraction", "expansion", "expansion", "mixed"
    ]
    assert result.loc[2:7, "entry_pivot_contraction_streak"].tolist() == [1, 2, 2, 0, 0, 0]
    assert result.loc[4, "ppf_m_contraction_streak"] == 3
    assert result.loc[6, "ppf_m_regime"] == "mixed"  # equal R5 and S5
    assert result.loc[5, "pivot_expansion"]
    assert result.loc[7, "pivot_mixed"]
    assert result.loc[8:9, "pp_m_regime"].isna().all()
    assert result.loc[8, ["pp_m_R5", "entry_pivot_regime", "pivot_expansion"]].isna().all()
    assert result.loc[9, "ppf_m_contraction_streak"] == 1


def test_appending_future_candles_preserves_every_feature_in_a_fixed_price_basis():
    bars = candles([
        ("2024-01-03", 110, 90, 100),
        ("2024-02-17", 115, 85, 102),
        ("2024-03-20", 99, 91, 95),
        ("2024-03-21", 130, 80, 123),
        ("2024-04-30", 300, 50, 75),
    ])
    calendar = forecast_calendar(early=["2024-01-03", "2024-02-17"],
                                 late=["2024-03-20", "2024-03-21", "2024-04-30"])
    all_features = monthly_pivots(bars, calendar)
    for end in range(1, len(bars)):
        prefix = monthly_pivots(bars.iloc[:end], calendar)
        pd.testing.assert_frame_equal(prefix, all_features.iloc[:end])


def test_schedule_includes_announced_holiday_and_only_uses_revisions_when_known(tmp_path):
    config = tmp_path / "pivots.toml"
    config.write_text(
        """
forecast_window_sessions = 7
[calendar.2024]
known_on = 2023-12-01
holidays = [2024-01-26]
"""
    )
    baseline = load_forecast_calendar(config)
    assert not baseline.loc["2024-01-19"]
    assert baseline.loc["2024-01-22"]
    original = config.read_text()
    config.write_text(
        original.replace("[calendar.2024]", """
[[revisions]]
day = 2024-01-27
known_on = 2024-01-23
session = true
[calendar.2024]""")
    )
    special = load_forecast_calendar(config)
    pd.testing.assert_series_equal(baseline.loc[:"2024-01-22"], special.loc[:"2024-01-22"])
    assert special.loc["2024-01-23"]
    config.write_text(config.read_text().replace("2024-01-23", "2024-01-19"))
    earlier = load_forecast_calendar(config)
    assert not earlier.loc["2024-01-22"]
    assert earlier.loc["2024-01-23"]


def test_production_schedule_includes_live_weekend_sessions_and_holidays():
    calendar = load_forecast_calendar()

    # The announced Saturday session pushed April 2012's first forecast date
    # from Friday the 20th to Monday the 23rd.
    assert not calendar.loc["2012-04-20"]
    assert calendar.loc["2012-04-23"]
    assert calendar.loc["2012-04-28"]

    # The April 2014 election holiday moved the boundary in the other direction.
    assert not calendar.loc["2014-04-17"]
    assert calendar.loc["2014-04-21"]

    # The November 2026 holiday was known before the research cutoff.
    assert not calendar.loc["2026-11-18"]
    assert calendar.loc["2026-11-19"]


def test_cutoff_uses_kolkata_date_and_build_keeps_inputs_intact(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    config = tmp_path / "pivots.toml"
    config.write_text("forecast_window_sessions = 7\n[calendar]\n")
    cutoff = pd.Timestamp(RESEARCH_CUTOFF, tz="Asia/Kolkata")
    bars = candles([
        (cutoff - timedelta(days=1), 15, 9, 12),
        (cutoff, 18, 10, 15),
        (cutoff + timedelta(days=1), 15000, 0, 10),
    ])
    bars["date"] = bars.date.dt.tz_convert("UTC")
    source = input_dir / "INE123A01016.parquet"
    bars.to_parquet(source, index=False)
    saved = source.read_bytes()
    assert build(input_dir, output_dir, config) == (1, 2)
    result = pd.read_parquet(output_dir / source.name)
    assert result.date.tolist() == [cutoff - timedelta(days=1), cutoff]
    in_month = result.date.dt.month.eq(cutoff.month)
    expected_low = bars.loc[in_month[in_month].index, "low"].min()
    assert result.ppf_m_P.iloc[-1] == (18 + expected_low + 15) / 3
    assert result.pivot_in_forecast_window.isna().all()
    assert source.read_bytes() == saved


def test_duplicate_local_session_is_rejected_and_empty_input_is_supported():
    bars = candles([("2024-01-01", 11, 9, 10), ("2024-01-01", 11, 9, 10)])
    with pytest.raises(ValueError, match="one candle per Kolkata date"):
        monthly_pivots(bars, forecast_calendar())
    assert monthly_pivots(bars.iloc[:0], forecast_calendar()).empty


def test_traditional_levels_match_tradingview_builtin():
    import pandas as pd
    from src.features.pivots import traditional_pivots
    lv = traditional_pivots(pd.DataFrame({"high": [120.0], "low": [80.0], "close": [110.0]})).iloc[0]
    p = (120 + 80 + 110) / 3
    assert lv.R3 == pytest.approx(120 + 2 * (p - 80)) and lv.S3 == pytest.approx(80 - 2 * (120 - p))
    assert lv.R4 == pytest.approx(3 * p + (120 - 3 * 80)) and lv.S4 == pytest.approx(3 * p - (3 * 120 - 80))
    assert lv.R5 == pytest.approx(4 * p + (120 - 4 * 80)) and lv.S5 == pytest.approx(4 * p - (4 * 120 - 80))
    assert lv.R1 == pytest.approx(2 * p - 80) and lv.R2 == pytest.approx(p + 40)
