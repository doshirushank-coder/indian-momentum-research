import numpy as np
import pandas as pd
import pytest

from src.features import channel, core, pivots
from src.features.channel_batch import lower_lines
from src.models import candidates as c


STUDY = c.study_settings()
TUNED = channel.settings(section="channel_tuned")
SUPPORTS = STUDY["candidates"]["supports"]


def bars(n=100):
    x = np.arange(n)
    return pd.DataFrame({
        "date": pd.bdate_range("2012-01-02", periods=n, tz=c.ZONE),
        "open": 100.5, "close": 100., "low": 99., "high": 101., "bad_price": False,
        "ema_21": 84., "ema_50": 85., "ema_100": 80., "wma_50": 86.,
        "sma_200": 50 + x * 0.01, "distance_52w_high": 0.01, "atr_14": 2.,
        "pp_m_P": 78., "ppf_m_P": 75., "pivot_in_forecast_window": False,
    })


def run(d, days, sessions=None, cutoff=c.ML_STUDY_CUTOFF):
    if sessions is None:
        sessions = pd.DatetimeIndex(d.date)
    return c.stock_candidates(d, days, sessions, STUDY, TUNED, "SYNTHETIC", cutoff)


@pytest.mark.parametrize("support", SUPPORTS)
def test_one_support_can_qualify_independently(support):
    d = bars()
    if support == "pivot_P":
        d["pp_m_P"] = 100.
    elif support == "rider":
        # Four confirmed low swings respect EMA100 alone.
        d["ema_100"] = 99.
        d.loc[[55, 65, 75, 85], "low"] = 97.
    elif support == "channel_lower":
        x = np.arange(len(d))
        d["close"] = 100 + x * 0.5 + 3 * np.sin(2*np.pi*x/14)
        d["high"], d["low"] = d.close + 0.8, d.close - 0.8
        d["atr_14"] = 5.
    else:
        d[support] = 99.
    days = d.date.iloc[60:-1] if support == "channel_lower" else d.date.iloc[[-2]]
    out = run(d, days)
    assert len(out) > 0
    assert out[f"near_{support}"].all()
    assert not out[[f"near_{s}" for s in SUPPORTS if s != support]].any().any()
    if support == "rider":
        assert out.rider_name.item() == "ema_100"
        assert out.rider.item() == 99.


def test_stage_two_day_without_a_nearby_support_returns_no_rows():
    d = bars()
    day = d.date.iloc[[-2]]
    assert c.stage_two(d, STUDY["stage2"]).loc[day.index].all()
    assert run(d, day).empty


def test_plan_pivots_and_all_overlapping_supports():
    d = bars()
    d["ema_21"] = d["wma_50"] = 100.
    d.loc[70:71, "ppf_m_P"] = 100.
    d.loc[71, "pivot_in_forecast_window"] = True
    out = run(d, d.date[70:72])
    assert out.near_pivot_P.tolist() == [False, True]
    assert out.near_ema_21.all() and out.near_wma_50.all()
    assert out.pivot_P.tolist() == [78., 100.]


def test_band_inclusive_relative_to_level_and_positive():
    levels = pd.DataFrame({"x": [100., 100., 100., 100., 0., np.nan]})
    close = pd.Series([100., 103., 99.99, 103.01, 0., 100.])
    assert c.support_flags(close, levels, 0.03).x.tolist() == [True, True, False, False, False, False]


def test_stage_two_strict_trends_inclusive_high_and_full_history():
    d = bars()
    j = 50
    d.loc[j, "distance_52w_high"] = .25
    gate = lambda: c.stage_two(d, STUDY["stage2"])
    assert gate().iloc[j] and not gate().iloc[:20].any()
    for col, value in (("close", d.sma_200[j]), ("ema_50", d.sma_200[j]),
                       ("sma_200", d.sma_200[j-20]), ("distance_52w_high", .25001),
                       ("distance_52w_high", np.nan)):
        before = d.loc[j, col]
        d.loc[j, col] = value
        assert not gate().iloc[j]
        d.loc[j, col] = before


def test_episode_gaps_and_next_market_open_at_cutoff():
    d = bars()
    d["ema_21"] = 100.
    calendar = pd.DatetimeIndex(d.date)
    days = d.date.iloc[[40, 41, 46, 52, 54, 58, 61, 62]]
    d.loc[55, "bad_price"] = True
    d = d.drop(index=59)
    out = run(d, days, calendar, cutoff=calendar[62].date())
    np.testing.assert_array_equal(out.date, calendar[[40, 41, 46, 52, 61]])
    np.testing.assert_array_equal(out.entry_date, calendar[[41, 42, 47, 53, 62]])
    assert out.entry_open.eq(100.5).all()
    assert out.episode_first.tolist() == [True, False, False, True, True]
    assert out.episode_id.nunique() == 3


def test_size_intervals_are_inclusive_and_expire():
    d = bars(10)
    rows = d[["date"]].assign(isin="X")
    periods = pd.DataFrame({"isin": ["X", "X"], "effective_from": d.date.dt.date.iloc[[1, 6]],
                            "effective_to": d.date.dt.date.iloc[[3, 8]].to_list(), "group": ["a", "b"]})
    groups = c.size_groups(rows, periods).size_group.tolist()
    assert groups == ["unknown", "a", "a", "a", "unknown", "unknown", "b", "b", "b", "unknown"]


def test_rebuilding_all_features_after_truncation_preserves_rows():
    n = 510
    d = bars(n)[["date", "bad_price"]]
    x = np.arange(n)
    close = 100 + .27*x + 5*np.sin(x*.26) + np.sin(x*.41)
    d = d.assign(isin="SYNTHETIC", volume_warmup=False, open=close-.22, high=close+1.1,
                 low=close-1.3, close=close, volume=1000.)
    forecast = pivots.load_forecast_calendar()
    def build(frame):
        idx = pd.MultiIndex.from_frame(frame[core.KEYS])
        features = core.compute_core(frame, pd.Series(1e5, index=idx), core.load_config())
        levels = pivots.monthly_pivots(frame, forecast)
        cols = ["date", *c.AVERAGES, "sma_200", "atr_14", "distance_52w_high"]
        enriched = frame.merge(features[cols], on="date").merge(levels[["date", *c.PIVOT]], on="date")
        return run(enriched, frame.date.iloc[275:])
    prefix = d.iloc[:440]
    short, full = build(prefix), build(d)
    assert len(short) > 50
    pd.testing.assert_frame_equal(short, full[full.entry_date <= prefix.date.iloc[-1]].reset_index(drop=True))


@pytest.mark.parametrize("kind", ["geometric", "tied", "decline"])
def test_batched_channel_matches_scalar_t21_on_each_prefix(kind):
    rng = np.random.default_rng(59)
    x = np.arange(650)
    close = np.exp(4.5 + .001*x + .045*np.sin(x/11) + rng.normal(0, .013, len(x)))
    if kind == "tied":
        close = np.round(100 + .2*x + 4*np.sin(x/3))
    elif kind == "decline":
        close = close[::-1]
    high, low, atr = close*1.011, close*.983, close*.045
    ends = np.array([18, 39, 52, 85, 99, 228, 310, 348, 399, 400, 412, 498, 600, 649])
    expected = []
    for t in ends:
        fits = {}
        for scale in ("log", "linear"):
            fit = channel.fit_channel(high[:t+1], low[:t+1], close[t], atr[t], TUNED, scale == "log")
            if fit and fit["valid"]:
                fits[scale] = fit
        expected.append(fits.get(channel.choose_scale(fits, TUNED), {}).get("lower", np.nan))
    actual = lower_lines(high, low, close, atr, ends, TUNED)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
