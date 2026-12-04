import numpy as np
import pandas as pd
import pytest

from src.features import channel, core, index_momentum, patterns, pivots, volume
from src.models import factors as f
from src.models.candidates import support_flags

STUDY = f.study_settings()
TUNED = channel.settings(section="channel_tuned")


def candles(close):
    close = np.asarray(close, float)
    return pd.DataFrame({"date": pd.bdate_range("2017-01-02", periods=len(close), tz=f.ZONE),
                         "isin": "A", "open": close, "close": close, "high": close * 1.005, "low": close * .995,
                         "volume": 100., "volume_warmup": False, "bad_price": False})


def stock_table(bars, endpoints):
    # Rebuild all backward-looking source features from this prefix, including forecast pivots.
    cc = core.load_config()
    core_data = core.compute_core(bars, core.native_traded_value(bars, cc), cc)
    cal = pd.Series(bars.date.dt.day.ge(22).array, index=bars.date.dt.tz_localize(None))
    cfg = volume.load_settings()
    bases = volume.base_start(bars, cfg.base_lookback, cfg.base_min_bars, cfg.base_max_depth)
    d = bars.join(core_data.drop(columns=core.METADATA)).join(
        pivots.monthly_pivots(bars, cal).drop(columns="date")).join(
        volume.compute_volume_features(bars.assign(base_start=bases)).drop(columns="date"))
    rows = d.loc[endpoints, ["isin", "date", *channel.RIDERS]].copy()
    rows["size_group"] = "mid"
    rows["rider_name"] = "ema_50"
    rows["rider"] = rows.ema_50
    rows["pivot_P"] = d.pp_m_P.where(~d.pivot_in_forecast_window, d.ppf_m_P)
    # Independent the channel fit scalar fits provide the candidate build lower line and check all batch outputs.
    expected = []
    for t in endpoints:
        fits = {}
        for scale in ("linear", "log"):
            fit = channel.fit_channel(d.high.iloc[:t+1].to_numpy(), d.low.iloc[:t+1].to_numpy(),
                                      d.close[t], d.atr_14[t], TUNED, scale == "log")
            if fit and fit["valid"]:
                fits[scale] = fit
        scale = channel.choose_scale(fits, TUNED)
        expected.append(dict(fits.get(scale, {}), scale=scale))
    rows["channel_lower"] = [fit.get("lower", np.nan) for fit in expected]
    rows = rows.join(support_flags(d.loc[endpoints, "close"], rows[f.SUPPORTS], .03).add_prefix("near_"))
    out = f.stock_factors(d, rows, STUDY, TUNED, volume.load_settings())
    for i, (fit, t) in enumerate(zip(expected, endpoints, strict=True)):
        if fit["scale"]:
            assert out.channel_scale[i] == fit["scale"]
            assert out.channel_travel[i] == pytest.approx(fit["travel"])
            assert out.channel_position[i] == pytest.approx(fit["position"])
            assert out.channel_width_atr[i] == pytest.approx((fit["upper"] - fit["lower"]) / d.atr_14[t])
            slope = np.expm1(fit["slope"]) if fit["scale"] == "log" else fit["slope"] / d.close[t]
            assert out.channel_slope_pct[i] == pytest.approx(100 * slope)
    return out


def test_all_stock_factors_survive_truncation_at_signal_close():
    x = np.arange(450)
    bars = candles(120 + .35*x + 3*np.sin(x*.48))
    bars.loc[330, "volume"] = 600
    endpoints = [275, 330, 390, 412]
    full = stock_table(bars, endpoints)
    assert full.channel_valid.any() and full.base_length.notna().any()
    for i, t in enumerate(endpoints):
        prefix = stock_table(bars.iloc[:t+1], endpoints[:i+1])
        pd.testing.assert_frame_equal(full.iloc[:i+1], prefix, check_dtype=False)


def test_rider_touches_include_exact_t21_band_edges_only_after_confirmation():
    bars = candles(np.full(60, 110.))
    for name in [*channel.RIDERS, "ema_100"]:
        bars[name] = 100.
    bars["low"] = 108.
    bars.loc[[10, 25, 40], "low"] = [96., 104.5, 96.]
    ends = np.array([40, 43])
    names = pd.Series(["ema_21", "ema_21"])
    counts = f.rider_touches(bars, ends, names, TUNED)
    assert counts.tolist() == [2, 3]
    for i, end in enumerate(ends):
        assert f.rider_touches(bars.iloc[:end+1], ends[i:i+1], names.iloc[:1], TUNED)[0] == counts[i]


def pattern_examples():
    rng = np.random.default_rng(30)
    noise = 100*np.exp(np.cumsum(rng.normal(.001, .02, 320)))
    flag = [100]*30 + list(np.linspace(100, 130, 9)[1:]) + [128, 126, 125, 126, 124, 125, 126, 125]
    db = list(np.linspace(130, 100, 20)) + list(np.linspace(100, 112, 12)[1:])
    db += list(np.linspace(112, 101, 12)[1:]) + list(np.linspace(101, 111, 12)[1:]) + [114, 115]
    ihs = list(np.linspace(130, 100, 15)) + list(np.linspace(100, 110, 8)[1:])
    ihs += list(np.linspace(110, 92, 9)[1:]) + list(np.linspace(92, 111, 10)[1:])
    ihs += list(np.linspace(111, 101, 8)[1:]) + list(np.linspace(101, 110, 6)[1:]) + [113, 115, 116]
    wave = []
    for top in (120, 120, 120, 120, 118, 115, 112, 109):
        wave += list(np.linspace(100, top, 8)) + list(np.linspace(top, 100, 8)[1:])
    return [noise, flag, db, ihs, wave]


def test_all_pattern_factors_survive_truncation_with_observed_strengths():
    observed = set()
    for close in pattern_examples():
        bars = candles([close[0]] * 65 + list(close))
        # Supply enough ATR history for the reviewed volatility gate.
        bars["low"] = bars.close * .99
        bars["high"] = bars.close * 1.01
        calendar = pd.DatetimeIndex(bars.date)
        full = f.pattern_factors(bars, calendar, STUDY)
        observed.update(full.dropna(axis=1, how="all").columns)
        observed_dates = np.flatnonzero(full[[*f.PATTERN_GROUPS]].any(axis=1))
        for t in sorted({len(bars)//2, len(bars)-3, *observed_dates[-1:]}):
            part = f.pattern_factors(bars.iloc[:t+1], calendar[:t+1], STUDY)
            pd.testing.assert_frame_equal(full.iloc[:t+1], part)
    assert observed == set(full)


def test_latest_event_strength_expires_after_n_market_sessions_including_suspensions():
    sessions = np.array([10, 11, 13, 15, 16, 35])
    event = [False, True, True, False, False, False]
    assert f.recent_observation(event, sessions, 2).tolist() == [-1, 1, 2, 2, -1, -1]


def test_patterns_only_refreshes_disk_table_from_ohlc_and_preserves_other_factors(tmp_path, monkeypatch):
    bars = candles([100.] * 130)
    # Equal closing prices have no strict swing highs. Only opens establish this resistance.
    bars["high"] = 128.
    bars["low"] = 98.
    bars.loc[[70, 86, 102], "open"] = 120.
    bars.to_parquet(tmp_path / "A.parquet", index=False)
    bars[["date"]].to_parquet(tmp_path / "universe.parquet", index=False)
    keys = bars.loc[[119, 99, 129], f.KEY].reset_index(drop=True)
    candidates = tmp_path / "candidates.parquet"
    keys.to_parquet(candidates, index=False)
    for name, path in (("OUTPUT", tmp_path / "factors.parquet"), ("REPORT", tmp_path / "dictionary.md"),
                       ("DATA", tmp_path), ("CANDIDATES", candidates)):
        monkeypatch.setattr(f, name, path)
    monkeypatch.setattr(channel, "ADJUSTED", tmp_path)
    pattern = f.pattern_factors(bars, pd.DatetimeIndex(bars.date), STUDY)
    expected = keys.merge(pattern, on="date", validate="one_to_one")
    assert expected.resistance_active.tolist() == [True, False, True]
    assert expected.res_level_vs_close.iloc[0] == pytest.approx(1.2)
    base = keys.assign(**{name: [1., np.nan, 3.] for name in f.dictionary(STUDY)
                          if name not in expected})
    old_pattern = expected.assign(res_level_vs_close=-10.)
    f.publish(base, old_pattern, f.OUTPUT, f.REPORT)
    f.build(workers=1, patterns_only=True)
    saved = f.read(f.OUTPUT, None)
    pd.testing.assert_frame_equal(saved[base.columns], base)
    pd.testing.assert_frame_equal(saved[expected.columns], expected)
    rate = next(line for line in f.REPORT.read_text().splitlines() if "`res_level_vs_close`" in line)
    assert rate.endswith("| 1 | 33.3333% |")


def test_gate_applies_to_active_patterns_events_and_carried_strengths():
    bars = candles(pattern_examples()[0])
    calendar = pd.DatetimeIndex(bars.date)
    assert f.pattern_factors(bars, calendar, STUDY).base_active.any()
    strict = {**STUDY, "patterns": {**STUDY["patterns"], "min_atr_pct": 1.}}
    result = f.pattern_factors(bars, calendar, strict)
    flags = [*f.PATTERN_GROUPS, "flag_event", "resistance_event", "falling_resistance_event"]
    assert not result[flags].any().any()
    assert result[[c for group in f.PATTERN_GROUPS.values() for c in group]].isna().all().all()
    assert not result.fake_breakout_red.any()


def test_tilted_double_bottom_publishes_signed_tilt_and_line_alignment_at_breakout():
    close = np.r_[np.full(75, 120.), np.linspace(120, 100, 17)[1:], np.linspace(100, 125, 12)[1:],
                  np.linspace(125, 105, 12)[1:], np.linspace(105, 130, 13)[1:]]
    bars = candles(close)
    bars["high"], bars["low"] = bars.close * 1.01, bars.close * .99
    cal = pd.DatetimeIndex(bars.date)
    full = f.pattern_factors(bars, cal, STUDY)
    first, second, middle, breakout = 90, 112, 101, 123
    gap = second - first
    prior = bars.high.iloc[first-gap:first+1].idxmax()
    atr = patterns.atr(bars.high, bars.low, bars.close, 14)[second]
    rise = bars.low[second] - bars.low[first]
    top_slope = (bars.high[middle] - bars.high[prior]) / (middle - prior)
    assert rise / bars.low[first] > .03
    assert full.db_tilt_atr[breakout] == pytest.approx(rise / atr)
    assert full.db_align_atr[breakout] == pytest.approx(abs(rise - gap * top_slope) / atr)
    assert pd.isna(full.db_tilt_atr[breakout - 1])
    for day in (breakout - 1, breakout):
        prefix = f.pattern_factors(bars.iloc[:day+1], cal[:day+1], STUDY)
        pd.testing.assert_frame_equal(prefix, full.iloc[:day+1])


def test_fake_breakout_red_is_observed_on_sessions_one_to_three_only():
    bars = candles([100, 110, 109, 108, 107, 106, 105, 104])
    det = patterns.detect(bars)
    det["rvol"] = [1, 2, 2, 1.99, 2, 3, 2, 2]
    det["base_event"] = [False, True, False, False, False, False, False, False]
    sessions = np.arange(len(bars))
    eligible = pd.Series(True, index=bars.index)
    after, _ = f.fake_breakouts(bars, det, sessions, STUDY["factors"], eligible)
    assert after.tolist() == [False, False, True, False, True, False, False, False]
    sessions[2:] += 3  # a suspension uses up the window
    assert not f.fake_breakouts(bars, det, sessions, STUDY["factors"], eligible)[0].any()


def test_heavy_flag_and_post_breakout_volume_are_stable_at_each_observation_close():
    flag = [100.] * 65 + pattern_examples()[1]
    breakout = len(flag)
    bars = candles(flag + [136, 127, 126, 127, 126, 128, 129, 130])
    bars["low"], bars["high"] = bars.close * .99, bars.close * 1.01
    bars.loc[[breakout - 4, breakout + 1], "volume"] = 1000
    calendar = pd.DatetimeIndex(bars.date)
    full = f.pattern_factors(bars, calendar, STUDY)
    assert full.flag_heavy_red[breakout - 4] and not full.fake_breakout_red[breakout]
    assert full.fake_breakout_red[breakout + 1] and full.fake_breakout_red_recent[breakout + 6]
    assert not full.fake_breakout_red_recent[breakout + 7]
    for end in (breakout - 4, breakout, breakout + 1, breakout + 6):
        prefix = f.pattern_factors(bars.iloc[:end+1], calendar[:end+1], STUDY)
        pd.testing.assert_frame_equal(full.iloc[:end+1], prefix)


def test_heavy_red_inside_flag_excludes_pole_day_and_carries_only_that_flags_history():
    bars = candles([90, 101, 100, 99, 98, 97, 96])
    det = patterns.detect(bars)
    det["rvol"] = [1, 1, 3, 1.9, 2, 1, 1]
    det["flag"] = [False, False, False, True, True, True, False]
    det["flag_top_idx"] = [-1, -1, -1, 2, 2, 4, -1]
    eligible = pd.Series(True, index=bars.index)
    _, red = f.fake_breakouts(bars, det, np.arange(len(bars)), STUDY["factors"], eligible)
    assert red.iloc[3:6].tolist() == [False, True, False]
    assert red[~det.flag].isna().all()
    bars.loc[4, "volume_warmup"] = True
    assert pd.isna(f.fake_breakouts(bars, det, np.arange(len(bars)), STUDY["factors"], eligible)[1][4])


def test_refined_red_requires_more_than_one_atr_and_masks_exchange_warmup():
    x = np.arange(360)
    bars = candles(120 + .4*x + 2*np.sin(x*.5))
    bars.loc[[300, 315, 330], "volume"] = 1000
    for t, drop in [(300, .02), (315, 3.), (330, 3.)]:
        bars.loc[t, ["close", "high", "low"]] = bars.close[t-1] - drop
    bars.loc[330, "volume_warmup"] = True
    result = stock_table(bars, [300, 315, 330])
    assert result.strong_red_day.iloc[:2].all()
    assert result.strong_red_atr.iloc[:2].tolist() == [False, True]
    assert pd.isna(result.strong_red_atr.iloc[2])
    prefix = stock_table(bars.iloc[:316], [300, 315])
    pd.testing.assert_frame_equal(prefix, result.iloc[:2], check_dtype=False)


def test_breadth_uses_daily_t9_and_sector_label_including_non_candidates_and_missing_values():
    days = pd.bdate_range("2020-01-01", periods=2, tz=f.ZONE)
    ids = list("ABCDE")
    panel = pd.DataFrame({"date": np.repeat(days, 5), "isin": ids*2})
    membership = panel.assign(in_universe=[True, True, True, True, False, True, False, True, False, True])
    observations = panel.assign(close=[11, 10, 9, np.nan, 18]*2, ema_50=10,
                                rs_rating=[81, 80, np.nan, 99, 90]*2,
                                rs_new_high=[True, False, True, None, True]*2)
    labels = pd.Series({"A": "Autos", "B": "Autos", "C": "Banks", "D": "Banks", "E": "Autos"})
    full = f.breadth(membership, observations, labels, 80)
    first = full[full.date == days[0]]
    assert (first.breadth_above_ema50_pct == 25).all()
    assert (first.breadth_rs_high_pct == 50).all()
    assert first.sector_rs_above_80_pct.tolist() == [50]*4
    last = full[full.date == days[1]]
    assert last.breadth_above_ema50_pct.iloc[0] == pytest.approx(200/3)
    assert last.sector_rs_above_80_pct.iloc[0] == 100
    assert pd.isna(last.sector_rs_above_80_pct.iloc[1])
    truncated = f.breadth(membership.iloc[:5], observations.iloc[:5], labels, 80)
    pd.testing.assert_frame_equal(first, truncated)


def test_market_index_and_short_horizon_ranks_are_close_time_observations():
    x = np.arange(160)
    names = ["A", "B", "C"]
    stocks = [candles(100 + x*rate).assign(isin=name) for name, rate in zip(names, [1, 2, 2])]
    sectors = pd.DataFrame({"industry": ["Autos", "ICT", "ICT"], "sector_index": ["autos", None, None]}, index=names)

    def evaluate(n):
        returns = pd.concat([f.return_inputs(b.iloc[:n]) for b in stocks], ignore_index=True)
        ranks = f.return_ranks(returns)
        dates = pd.DatetimeIndex(stocks[0].date[:n])
        indices = pd.concat([index_momentum.index_flags(pd.Series(close[:n], index=dates)).assign(index=name)
                             for name, close in [("autos", 100+x), ("NIFTY 100", 500-x)]]).reset_index()
        market = f.index_factors(ranks.assign(size_group="large"), sectors, indices)
        return market.merge(ranks, on=f.KEY).sort_values(f.KEY, ignore_index=True)

    full = evaluate(160)
    for t in (65, 133):
        part = evaluate(t)
        pd.testing.assert_frame_equal(full[full.date.isin(part.date)].reset_index(drop=True), part)
    last = full[full.date == stocks[0].date.iloc[-1]]
    assert last.rs_rank_1m.tolist() == last.rs_rank_3m.tolist() == [1, 99, 99]
    assert last.sector_in_momentum.iloc[0] and last.sector_in_momentum.iloc[1:].isna().all()
    assert not last.size_in_momentum.any()


def test_parquet_read_caps_even_explicit_later_end(tmp_path):
    limit = pd.Timestamp(f.ML_STUDY_CUTOFF, tz=f.ZONE)
    data = pd.DataFrame({"date": [limit, limit + pd.Timedelta(days=1)], "close": [100, 999]})
    path = tmp_path / "bars.parquet"
    data.to_parquet(path)
    assert f.read(path, ["date", "close"], limit + pd.Timedelta(days=20)).close.tolist() == [100]


def test_joins_reject_mismatches_and_reorder_by_both_keys():
    rows = pd.DataFrame({"isin": ["A", "B"], "date": [1, 1]})
    features = rows.assign(value=[2, 3]).iloc[::-1]
    assert f.join_exact(rows, features).value.tolist() == [2, 3]
    for bad in (features.iloc[:1], features.assign(isin="A"), features.assign(date=2)):
        with pytest.raises(ValueError):
            f.join_exact(rows, bad)
