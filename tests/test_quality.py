import numpy as np
import pandas as pd
import pytest

from src.config import load
from src.data.quality import clean_asof, clean_daily, trading_eligibility, weekly_bars
from src.data.quality_actions import normalize, price_factor
from src.data.validate_daily import validate

CFG = load()["quality"]
TZ = "Asia/Kolkata"


def candles(closes, dates=None, volumes=None):
    dates = pd.date_range("2020-01-06", periods=len(closes)) if dates is None else pd.to_datetime(dates)
    return pd.DataFrame(dict(date=dates.tz_localize(TZ), isin="INE123456789", symbol="ABC",
                             exchange="NSE", source="kite_nse", price_basis="kite_adjusted",
                             identity_isin=pd.NA, is_sme=False, volume_warmup=False,
                             price_link_unverified=False, bse_scale_asof=np.nan,
                             open=closes, high=closes, low=closes, close=closes,
                             volume=100 if volumes is None else volumes))


def test_weekly_actual_holiday_close_single_day_and_saturday_special_session():
    bars = candles([10, 11, 12, 13], ["2020-04-06","2020-04-09","2020-04-11","2020-04-24"],
                   [10, 20, 40, 50])
    bars.loc[0, "high"] = 20
    bars.loc[1, "low"] = 8
    daily = clean_daily(bars, CFG).daily
    week = weekly_bars(daily)
    assert week.date.dt.day.tolist() == [9, 11, 24]
    assert week.week_ending.dt.day.tolist() == [10, 17, 24]
    assert week[["open","high","low","close","volume"]].values.tolist() == [
        [10,20,8,11,30], [12,12,12,12,40], [13,13,13,13,50]]
    assert weekly_bars(daily, "2020-04-15").date.dt.day.tolist() == [9]


def test_bad_prices_rounding_staleness_and_dated_sme_check():
    bars = candles([0, 0.1, 0.05, 0.1, 2, 2, 2, 2, 2], volumes=[3, 0, 4, 5, 6, 6, 6, 6, 6])
    bars.loc[1, "low"] = 0
    bars.loc[0, "exchange"] = "BSE"
    bars.loc[1, "is_sme"] = True
    daily = clean_daily(bars, CFG, listing="2020-01-09").daily
    assert len(daily) == len(bars)
    assert daily.zero_ohlc.tolist() == [True] + [False]*8
    assert daily.partly_zero_ohlc.sum() == daily.zero_volume.sum() == 1
    assert daily.bad_price.sum() == 2
    assert daily.adjusted_close_below_one.sum() == 4
    assert daily.extreme_jump[3] and daily.clean_return[3] == 1
    assert daily.stale_price.tolist() == [False]*8 + [True]
    assert daily.pre_listing_sme[1] and daily.pre_listing_error[2] and not daily.pre_listing_error[0]
    assert clean_daily(bars, CFG, listing="2020-01-09", main_listing=False).daily.pre_listing_error[1]


def test_reverting_candle_removed_on_confirmation_only_with_independent_evidence():
    bars = candles([100, 10, 102, 500, 101], volumes=[100, 0, 90, 500, 80])
    full = clean_daily(bars, CFG)
    assert full.daily.close.tolist() == [100, 102, 500, 101]
    assert full.removed[["date", "confirmed_date"]].values.tolist() == [[bars.date[1], bars.date[2]]]
    assert full.daily.reverting_candle.sum() == 1
    before = clean_asof(bars, bars.date[1], CFG)
    assert before.close.tolist() == [100, 10]
    bars.loc[2:, "close"] = 999
    pd.testing.assert_frame_equal(before, clean_asof(bars, bars.date[1], CFG))


def test_restructure_compounds_exact_units_and_keeps_uncertain_return_missing():
    bars = candles([10, 10, 101, 100, 25, 26, 200], volumes=[1000, 1000, 100, 100, 400, 400, 0])
    acts = pd.DataFrame(dict(isin=[bars["isin"][0]]*3, symbol="ABC", date=bars.date.iloc[[2,4,6]],
                             subject=["consolidation","split","rights"], factor=[10, .25, np.nan], url="source"))
    full = clean_daily(bars, CFG, actions=acts)
    assert full.daily.history_price_factor.tolist() == [2.5, 2.5, .25, .25, 1, 1, 1]
    assert full.daily.clean_return[2] == pytest.approx(.01)
    assert np.isnan(full.daily.clean_return[6])
    assert [e["action"] for e in full.events] == ["rescale", "rescale", "exclude_return"]
    assert full.events[0]["similar_factor"]
    assert full.daily.corporate_action_jump.sum() == 3
    np.testing.assert_allclose(full.daily.close*full.daily.volume, bars.close*bars.volume)
    prefix = clean_asof(bars, bars.date[1], CFG, actions=acts)
    assert prefix.close.tolist() == [10, 10]
    bars.loc[0, "price_basis"] = "unadjusted"
    assert clean_daily(bars, CFG, actions=acts).daily.history_price_factor[0] == 1


def test_gap_mask_uses_open_interval_and_strict_elapsed_threshold():
    bars = candles([1, 2, 3], ["2020-01-01","2020-03-01","2020-05-01"])
    daily = clean_daily(bars, CFG).daily
    assert daily.break_start.tolist() == [False, True, False]
    assert daily.break_end.tolist() == [False, False, True]
    assert daily.break_length_days.dropna().tolist() == [61]
    breaks = pd.DataFrame(dict(isin=[bars["isin"][0]], break_start=[bars.date[1]], break_end=[bars.date[2]]))
    dates = pd.to_datetime(["2020-03-01","2020-04-01","2020-05-01"])
    mask = trading_eligibility(dates, [bars["isin"][0], "other"], breaks)
    assert mask.iloc[:,0].tolist() == [True, False, True] and mask.other.all()
    with pytest.raises(ValueError, match="full session"):
        trading_eligibility(dates[[0,2]], [bars["isin"][0]], breaks)


@pytest.mark.parametrize("when", ["2020-01-06", "2020-01-07 09:15"])
def test_standing_validator_fails_on_duplicate_and_nonmidnight(tmp_path, when):
    bars = candles([1, 2])
    path = tmp_path / "stock.parquet"
    bars.to_parquet(path, index=False)
    assert validate(tmp_path) == dict(files=1, rows=2)
    bars.loc[1,"date"] = pd.Timestamp(when, tz=TZ)
    bars.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="stock.parquet"):
        validate(tmp_path)


def test_action_terms_and_mixed_basis_boundary():
    assert price_factor("Face Value Split From Rs.10/- To Re.1/- and Bonus 1:1") == .05
    assert price_factor("Rights 1:4") is None and price_factor("Bonus unclear") is None
    bars = candles([10, 18])
    bars.loc[1, "price_link_unverified"] = True
    daily = clean_daily(bars, CFG).daily
    assert daily.extreme_jump[1] and np.isnan(daily.clean_return[1])
    records = pd.DataFrame([dict(isin="INE123456789", symbol="ABC", subject="Bonus 2:1",
                                 date="02-Jan-2020", url="exchange")])
    assert normalize(records).iloc[0].factor == pytest.approx(1/3)


def test_sub3_flagged_actions_correct_history_or_exclude_only_the_event():
    bars = candles([90, 100, 51, 52, 45, 44, 43, 43, 40])
    # The fourth action has a quiet ex-session on an already-adjusted series.
    actions = pd.DataFrame(dict(
        isin=bars["isin"].iat[0], symbol="ABC", date=bars.date.iloc[[2, 4, 5, 7]],
        subject=["Bonus 1:1", "Split 2:1", "Rights issue", "Bonus 1:1"],
        url="exchange", factor=[.5, .5, np.nan, .5]))
    # A documented action with no unit terms still needs an actual flagged jump.
    bars.loc[5:, ["open", "high", "low", "close"]] = [[38]*4, [37]*4, [37]*4, [36]*4]
    original = bars.copy()
    result = clean_daily(bars, CFG, actions=actions)
    assert [e["action"] for e in result.events] == ["rescale", "exclude_return", "exclude_return"]
    assert all(not e["large_move"] for e in result.events)
    assert result.daily.excluded_return.tolist() == [False]*4 + [True, True] + [False]*3
    np.testing.assert_allclose(result.daily.clean_return.iloc[[2, 3, 6, 7]],
                               [.02, 52/51-1, 37/38-1, 0])
    assert result.daily.clean_return.iloc[[4, 5]].isna().all()
    np.testing.assert_allclose(result.daily[["open", "high", "low", "close"]].iloc[:2],
                               original[["open", "high", "low", "close"]].iloc[:2] * .5)
    assert result.daily.volume.tolist() == [200, 200] + [100]*7
    assert clean_asof(bars, bars.date.iat[1], CFG, actions=actions).close.tolist() == [90, 100]
    pd.testing.assert_frame_equal(bars, original)


def test_compound_sub3_actions_use_combined_terms_once_and_respect_boundary():
    bars = candles([95, 100, 41, 43])
    bars.loc[0, "exchange"] = "BSE"
    actions = pd.DataFrame(dict(isin=bars["isin"].iat[0], symbol="ABC", date=bars.date.iat[2],
                                subject=["Split 2:1", "Bonus 1:4"], url="exchange", factor=[.5, .8]))
    result = clean_daily(bars, CFG, actions=actions)
    assert len(result.events) == 1 and len(result.actions) == 2
    assert result.daily.history_price_factor.tolist() == [1, .4, 1, 1]
    assert result.daily.clean_return.iat[2] == pytest.approx(.025)
    bars.loc[2, "price_basis"] = "unadjusted"
    assert clean_daily(bars, CFG, actions=actions).daily.excluded_return.iat[2]


def level_fixture():
    dates = pd.bdate_range("2014-12-23", periods=14)
    i = dates.get_loc("2015-01-01")
    prices = np.r_[np.repeat(50., i), np.repeat(102., len(dates)-i)]
    bars = candles(prices, dates)
    bars.loc[0, "source"] = "bhav_nse_main"
    refs = pd.DataFrame({"archive_close": np.where(prices == 50, 100., 102.),
                         "archive_volume": 100., "bse_close": np.where(prices == 50, 80., 81.6)},
                        index=bars.date)
    return bars, refs, i


@pytest.mark.parametrize("reciprocal_volume", [False, True])
def test_level_break_uses_both_feeds_real_market_return_and_own_volume(reciprocal_volume):
    bars, refs, i = level_fixture()
    if reciprocal_volume:
        bars.loc[:i-1, "volume"] = 200
    result = clean_daily(bars, CFG, level_references=refs)
    event, = result.levels
    assert event["action"] == "rescale" and event["applied_factor"] == 2
    assert event["volume_multiplier"] == (.5 if reciprocal_volume else 1)
    assert result.daily.clean_return.iat[i] == pytest.approx(.02)
    assert result.daily.history_price_factor.tolist() == [1] + [2]*(i-1) + [1]*(len(bars)-i)
    assert result.daily.volume.iloc[1:].eq(100).all()
    for days_after in (0, CFG["level_pairs"] - 2):
        # A full reference table cannot leak subsequent confirmations.
        prefix = clean_asof(bars, bars.date.iat[i+days_after], CFG, level_references=refs)
        assert prefix.excluded_return.iat[i] and prefix.history_price_factor.eq(1).all()
    confirmed = clean_asof(bars, bars.date.iat[i+CFG["level_pairs"]-1], CFG, level_references=refs)
    assert confirmed.clean_return.iat[i] == pytest.approx(.02)


@pytest.mark.parametrize("problem", ["no_bse", "contradiction", "unstable", "missing_event", "switch"])
def test_unconfirmed_level_break_keeps_quotes_and_excludes_return(problem):
    bars, refs, i = level_fixture()
    if problem == "no_bse":
        refs["bse_close"] = np.nan
    elif problem == "contradiction":
        refs.loc[bars.date.iloc[i:], "bse_close"] *= 2
    elif problem == "unstable":
        refs.loc[bars.date.iat[i+1], "archive_close"] *= 1.1
    elif problem == "missing_event":
        refs = refs.drop(bars.date.iat[i])
    else:
        bars.loc[i-1, ["source", "exchange"]] = ["kite_bse", "BSE"]
    result = clean_daily(bars, CFG, level_references=refs)
    assert result.levels[0]["action"] == "exclude_return"
    assert result.daily.history_price_factor.eq(1).all()
    assert result.daily.close.tolist() == bars.close.tolist()
    assert np.isnan(result.daily.clean_return.iat[i]) and result.daily.clean_return.iat[i+1] == 0


def test_exact_twenty_percent_real_move_is_logged_outside_level_screen():
    bars, refs, i = level_fixture()
    bars.loc[i:, ["open", "high", "low", "close"]] = 60.
    refs.loc[bars.date.iloc[i:], ["archive_close", "bse_close"]] = [120., 96.]
    result = clean_daily(bars, CFG, level_references=refs)
    assert result.levels[0]["action"] == "keep_return"
    assert result.levels[0]["archive_close_return"] == pytest.approx(.20)
    assert result.daily.clean_return.iat[i] == pytest.approx(.20)


def test_split_uses_face_values_from_its_clause_and_includes_tolerance_boundary():
    assert price_factor("Dividend - Rs 1.50 / Face Value Split - From Rs 10 To Rs 5") == .5
    bars = candles([100., 42.5])
    act = pd.DataFrame([dict(isin=bars["isin"].iat[0], symbol="ABC", date=bars.date.iat[1],
                             subject="Bonus 1:1", factor=.5, url="source")])
    assert clean_daily(bars, CFG, actions=act).events[0]["action"] == "rescale"


def test_level_reader_pairs_predecessor_isin_and_traded_bse_dates(tmp_path):
    from src.data.quality_levels import read_level_references

    bars, refs, i = level_fixture()
    bars["identity_isin"] = "predecessor"
    archive = refs.reset_index().rename(columns={"archive_close": "close", "archive_volume": "volume"})
    archive["isin"] = "predecessor"
    other = archive.assign(isin=bars["isin"].iat[0], close=999.)
    (tmp_path / "processed").mkdir()
    pd.concat([archive, other]).to_parquet(tmp_path / "processed/nse_sessions.parquet")
    bse = archive.assign(close=archive.bse_close)
    bse.loc[0, "volume"] = 0
    (tmp_path / "raw/day").mkdir(parents=True)
    bse.to_parquet(tmp_path / "raw/day/BSE_ABC.parquet")
    got = read_level_references(tmp_path, bars.iloc[:i+1], "ABC", 14)
    assert got.index.max() == bars.date.iat[i]
    assert got.archive_close.tolist() == refs.archive_close.iloc[:i+1].tolist()
    assert np.isnan(got.bse_close.iat[0]) and got.bse_close.iat[i] == refs.bse_close.iat[i]
