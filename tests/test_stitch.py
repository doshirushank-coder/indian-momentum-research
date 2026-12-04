from dataclasses import replace

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.config import RESEARCH_CUTOFF, load
from src.data.stitch import Settings, TZ, build, listing_dates, prices_asof, stitch, volume_feature

ISIN = "INE002A01018"
DATES = pd.bdate_range("2018-01-01", periods=90, tz=TZ)
CFG = Settings(**load()["stitch"])


def quotes(source, dates, price=100.0, volume=10, symbol="EXAMPLE"):
    return pd.DataFrame(dict(isin=ISIN, date=dates, symbol=symbol, source=source, open=price,
                             high=price, low=price, close=price, volume=volume))


def test_bse_first_warmup_uses_nse_sessions_and_volume_stays_continuous():
    nse_dates = DATES[5:].delete(3)
    bse = quotes("kite_bse", DATES, 80, 12)
    nse = quotes("kite_nse", nse_dates, 120, 34)
    candles = pd.concat([bse, nse]).sample(frac=1, random_state=1)
    out, report = stitch(candles, CFG, DATES[6])
    assert out.date.tolist() == [*DATES[:5], *nse_dates]
    assert out.loc[out.is_switch_day, "date"].tolist() == [DATES[5]]
    assert out.loc[out.volume_warmup, "date"].tolist() == nse_dates[:60].tolist()
    assert out.volume.tolist() == [12] * 5 + [34] * len(nse_dates)
    assert out.volume_nse.isna().sum() == 5
    assert out.volume_bse.eq(12).all()
    assert out.source.tolist() == ["kite_bse"] * 5 + ["kite_nse"] * len(nse_dates)
    assert out.close.tolist() == [80] * 5 + [120] * len(nse_dates)
    assert report["listing_check"] == "mismatch"
    assert report["pre_nse_years"] == pytest.approx(7 / 365.2425)
    assert report["price_gap_flag"]
    assert out.volume.rolling(6).sum().iloc[5] == 5 * 12 + 34
    values = out.volume.rolling(2).mean()
    masked = volume_feature(values, out)
    assert masked[out.volume_warmup].isna().all()
    pd.testing.assert_series_equal(values[~out.volume_warmup], masked[~out.volume_warmup])
    asof = prices_asof(out, nse_dates[19])
    assert asof.iloc[:5]["open"].eq(120).all()
    assert asof.iloc[:5].volume.eq(12).all()
    assert not asof.price_link_unverified.any()
    assert prices_asof(out, nse_dates[18]).iloc[:5].close.eq(80).all()
    assert report["switch_calibration"] == "stable"


@pytest.mark.parametrize("sources", [["kite_nse"], ["kite_bse"], ["kite_bse", "kite_nse"]])
def test_single_exchange_and_dual_from_day_one(sources):
    out, report = stitch(pd.concat([quotes(s, DATES) for s in sources]), CFG)
    assert not out.is_switch_day.any() and not out.volume_warmup.any()
    assert out.source.eq("kite_nse" if "kite_nse" in sources else "kite_bse").all()
    assert not report["price_gap_flag"]
    assert report["switch_calibration"] == "no_switch"
    assert out.is_sme.isna().all()


@pytest.mark.parametrize("old,switch", [("bhav_bse_sme", True), ("bhav_nse_sme", False)])
def test_migration_by_isin_across_symbol_change(old, switch):
    # Archive identifies the historical board and symbol even if Kite has that day's price.
    old_bars = quotes(old, DATES[:3], 50, 70, symbol="OLD_CODE")
    board = quotes("bhav_nse", DATES[3:6], 75, 42, symbol="NEW_CODE")
    kite = quotes("kite_nse", DATES[3:6], 62, 40, symbol="RENAMED")
    out, report = stitch(pd.concat([old_bars, board, kite]), CFG)
    assert out.is_sme.tolist() == [True] * 3 + [False] * 3
    assert out.symbol.tolist() == ["OLD_CODE"] * 3 + ["NEW_CODE"] * 3
    assert out.source.tolist() == [old] * 3 + ["kite_nse"] * 3
    assert out.volume.tolist() == [70] * 3 + [40] * 3
    assert out.close.tolist() == [50] * 3 + [62] * 3
    assert out.migration_date.iloc[:3].isna().all()
    assert out.migration_date.iloc[3:].eq(DATES[3]).all()
    assert report["pre_main_sme_years"] == pytest.approx(3 / 365.2425)
    assert out.volume_warmup.sum() == (3 if switch else 0)
    assert out.is_switch_day.sum() == int(switch)
    assert out.price_link_unverified.tolist() == [False, False, False, True, False, False]
    assert not report["price_gap_flag"]


def test_median_and_single_day_gap_unstable_missing_overlap_and_config():
    bse = quotes("kite_bse", DATES)
    nse = quotes("kite_nse", DATES[3:])
    nse.iloc[1, nse.columns.get_loc("close")] = 110
    out, info = stitch(pd.concat([bse, nse]), replace(CFG, volume_warmup_sessions=2))
    assert info["median_abs_gap"] == 0 and info["price_gap_flag"]
    assert info["switch_calibration"] == "unstable" and out.bse_scale_asof.isna().all()
    assert out.volume_warmup.sum() == 2
    _, info = stitch(pd.concat([bse.iloc[:3], nse]), CFG)
    assert info["switch_calibration"] == "insufficient_overlap" and info["kite_pairs"] == 0
    exact = quotes("kite_nse", DATES, 100.5)
    exact.loc[0, "close"] = 105
    _, info = stitch(pd.concat([bse, exact]), CFG)
    assert not info["price_gap_flag"]
    _, info = stitch(pd.concat([bse, quotes("kite_nse", DATES, 101)]), CFG)
    assert info["price_gap_flag"] and info["max_abs_gap"] < CFG.single_day_gap


def test_prefix_invariance_for_future_prices_volume_segments_and_holdout():
    candles = pd.concat([quotes("kite_bse", DATES), quotes("kite_nse", DATES[4:]),
                         quotes("bhav_nse_sme", DATES[4:30]), quotes("bhav_nse", DATES[30:])])
    full, _ = stitch(candles, CFG)
    for t in [DATES[2], DATES[4], DATES[10], DATES[24], DATES[30]]:
        short, _ = stitch(candles[candles.date <= t], CFG)
        assert_frame_equal(full[full.date <= t], short)
        assert_frame_equal(prices_asof(full, t), prices_asof(short, t))
    day = pd.Timestamp(RESEARCH_CUTOFF, tz=TZ) + pd.Timedelta(days=1)
    after = quotes("kite_nse", [day], 1e9)
    filtered, _ = stitch(pd.concat([candles, after]), CFG)
    assert_frame_equal(filtered, full)


def test_build_offline_keeps_archived_isins_and_prefers_kite_within_exchange(tmp_path):
    data, results = tmp_path / "data", tmp_path / "results"
    for folder in ["raw/day", "raw/bhavcopy_day", "processed", "processed/extra"]:
        (data / folder).mkdir(parents=True)
    pd.DataFrame([dict(isin=ISIN, nse_symbol="N", bse_symbol="B", chosen_symbol="N", chosen_exchange="NSE")]).to_parquet(
        data / "processed/securities.parquet")
    cols = ["date", "open", "high", "low", "close", "volume"]
    quotes("kite_nse", DATES[2:5])[cols].to_parquet(data / "raw/day/NSE_N.parquet")
    quotes("kite_bse", DATES[:1])[cols].to_parquet(data / "raw/day/BSE_B.parquet")
    quotes("bhav_bse_sme", DATES[:2], symbol="OLD").to_parquet(data / f"processed/extra/{ISIN}.parquet")
    quotes("bhav_nse", DATES[2:5]).to_parquet(data / f"raw/bhavcopy_day/{ISIN}.parquet")
    old = "INE001A01036"
    quotes("bhav_nse", DATES[1:3], symbol="N").assign(isin=old).to_parquet(data / f"raw/bhavcopy_day/{old}.parquet")
    listing = tmp_path / "nse.csv"
    listing.write_text(f" ISIN NUMBER, DATE OF LISTING\n{ISIN},03-JAN-2018\n")
    audit = build(data, results, archives=[data / "processed/extra"], listings=[listing])
    assert set(audit["isin"]) == {ISIN, old}
    out = pd.read_parquet(data / f"processed/day/{ISIN}.parquet")
    assert out.source.tolist() == ["kite_bse", "bhav_bse_sme", "kite_nse", "kite_nse", "kite_nse"]
    assert out.is_sme.tolist() == [True, True, False, False, False]
    assert out.isin_conflict_with.dropna().tolist() == [old]
    assert audit.set_index("isin").loc[ISIN, "listing_check"] == "match"
    assert (results / "stitch_by_isin.csv").is_file()
    # A conflicting second archive quote aborts before replacing working outputs.
    extra = data / "processed/extra" / f"{old}.parquet"
    quotes("bhav_nse", DATES[1:2], price=1, symbol="N").assign(isin=old).to_parquet(extra)
    with pytest.raises(ValueError, match="Ambiguous"):
        build(data, results, archives=[data / "processed/extra"])
    assert_frame_equal(pd.read_parquet(data / f"processed/day/{ISIN}.parquet"), out)


def test_normalized_iso_listing_date_preserves_month_and_day(tmp_path):
    path = tmp_path / "listing.csv"
    path.write_text(f"isin,listing_date\n{ISIN},2020-07-01\n")
    assert listing_dates([path])[ISIN] == pd.Timestamp("2020-07-01")


def test_holdout_only_security_has_auditable_zero_rows_and_no_file(tmp_path):
    for directory in ["raw/day", "raw/bhavcopy_day", "processed"]:
        (tmp_path / directory).mkdir(parents=True)
    pd.DataFrame([dict(isin=ISIN, nse_symbol="A", bse_symbol=None,
                       chosen_symbol="A", chosen_exchange="NSE")]).to_parquet(
        tmp_path / "processed/securities.parquet")
    after = pd.Timestamp(RESEARCH_CUTOFF, tz=TZ) + pd.Timedelta(days=1)
    quotes("kite_nse", [after]).to_parquet(tmp_path / "raw/day/NSE_A.parquet")
    audit = build(tmp_path, tmp_path / "results")
    assert audit.rows.tolist() == [0] and audit.pre_nse_years.isna().all()
    assert not list((tmp_path / "processed/day").glob("*.parquet"))


def test_build_uses_dated_nse_evidence_for_segment_identity_listing_and_supersedes_old_isin(tmp_path):
    data, results = tmp_path / "data", tmp_path / "results"
    for folder in ["raw/day", "raw/bhavcopy_day", "raw/reference", "processed"]:
        (data / folder).mkdir(parents=True)
    old, other, sme_isin, bse_sme = "INE001A01036", "INE009A01021", "INE003A01019", "INE004A01017"
    pd.DataFrame([
        dict(isin=ISIN, nse_symbol="N", bse_symbol=None, chosen_symbol="N", chosen_exchange="NSE", is_sme=False),
        dict(isin=sme_isin, nse_symbol="S", bse_symbol=None, chosen_symbol="S", chosen_exchange="NSE", is_sme=False),
        dict(isin=bse_sme, nse_symbol=None, bse_symbol="BS", chosen_symbol="BS", chosen_exchange="BSE", is_sme=True),
    ]).to_parquet(data / "processed/securities.parquet")
    cols = ["date", "open", "high", "low", "close", "volume"]
    moves = [100, 101, 99, 102, 104, 103, 105, 107, 106, 108, 110, 109]
    kite = pd.concat([quotes("kite_nse", DATES[i:i + 1], price=p) for i, p in enumerate(moves)])
    kite[cols].to_parquet(data / "raw/day/NSE_N.parquet")
    quotes("kite_nse", DATES[:4])[cols].to_parquet(data / "raw/day/NSE_S.parquet")
    quotes("kite_bse", DATES[:3])[cols].to_parquet(data / "raw/day/BSE_BS.parquet")
    # Old ISIN: same symbol N, same moves at an unadjusted 2x price level (days 0-5).
    oldbars = pd.concat([quotes("bhav_nse", DATES[i:i + 1], price=2 * p, symbol="N") for i, p in enumerate(moves[:6])])
    oldbars.assign(isin=old).to_parquet(data / f"raw/bhavcopy_day/{old}.parquet")
    sessions = pd.concat([
        oldbars.assign(isin=old, series="EQ"),
        # A different company used symbol N on days 6-9: prices unrelated to Kite's.
        pd.concat([quotes("bhav_nse", DATES[i:i + 1], price=p, symbol="N") for i, p in zip(range(6, 10), [50, 60, 45, 70])]).assign(isin=other, series="EQ"),
        quotes("bhav_nse", DATES[10:12], symbol="N").assign(series="EQ"),
        quotes("bhav_nse_sme", DATES[:2], symbol="S").assign(isin=sme_isin, series="SM"),
        quotes("bhav_nse", DATES[2:4], symbol="S").assign(isin=sme_isin, series="EQ"),
    ])[["date", "isin", "symbol", "series", "close", "volume"]].assign(isin_inferred=False, source="bhav_nse")
    sessions.to_parquet(data / "processed/nse_sessions.parquet")
    (data / "raw/reference/nse_equity_2026-11-26.csv").write_text(
        f"SYMBOL, ISIN NUMBER, DATE OF LISTING\nN,{ISIN},05-MAY-2005\nS,{sme_isin},03-JAN-2018\n")

    audit = build(data, results).set_index("isin")
    out = pd.read_parquet(data / f"processed/day/{ISIN}.parquet")
    # Four days of another company is too short to judge, so it stays unverified.
    assert out.identity.tolist() == ["old_isin"] * 6 + ["unverified"] * 4 + ["confirmed"] * 2
    assert out.identity_isin.tolist()[:10] == [old] * 6 + [other] * 4
    assert audit.loc[ISIN, "listing_check"] == "listed_before_history"
    superseded = pd.read_parquet(data / f"processed/day/{old}.parquet")
    assert superseded.superseded_by.tolist() == [ISIN] * 6
    sme = pd.read_parquet(data / f"processed/day/{sme_isin}.parquet")
    assert sme.is_sme.tolist() == [True, True, False, False]
    assert sme.segment_source.tolist() == ["nse_bhavcopy"] * 4
    assert audit.loc[sme_isin, "migration_date"] == DATES[2].date()
    assert audit.loc[sme_isin, "listing_check"] == "mismatch" and audit.loc[sme_isin, "listing_gap_days"] == -2
    bse = pd.read_parquet(data / f"processed/day/{bse_sme}.parquet")
    assert bse.is_sme.all() and bse.segment_source.eq("current_bse_sme").all()


def test_same_security_check_handles_kite_rounding_and_rejects_another_company():
    import numpy as np
    from src.data.stitch import _same_security
    idx = pd.bdate_range("2012-01-02", periods=120, tz=TZ)
    rng = np.random.default_rng(1)
    raw = pd.Series(700 * np.cumprod(1 + rng.normal(0, 0.01, len(idx))), idx)
    # Kite back-adjusts ~100x and rounds to 0.1, so small moves vanish; the ratio still holds.
    kite = (raw / 100).round(1)
    assert _same_security(kite, raw)
    other = pd.Series(700 * np.cumprod(1 + rng.normal(0, 0.01, len(idx))), idx)
    assert _same_security(kite, other) is False
    assert _same_security(kite.iloc[:4], raw.iloc[:4]) is None


def test_kite_nse_candles_before_first_archive_evidence_are_dropped_and_bse_fills(tmp_path):
    data, results = tmp_path / "data", tmp_path / "results"
    for folder in ["raw/day", "raw/bhavcopy_day", "processed"]:
        (data / folder).mkdir(parents=True)
    pd.DataFrame([dict(isin=ISIN, nse_symbol="N", bse_symbol="B", chosen_symbol="N", chosen_exchange="NSE",
                       is_sme=False)]).to_parquet(data / "processed/securities.parquet")
    cols = ["date", "open", "high", "low", "close", "volume"]
    # Kite NSE claims 10 sessions at a wrong ~100x level; NSE's archive shows the stock only from day 5.
    nse = pd.concat([quotes("kite_nse", DATES[:5], price=750.0), quotes("kite_nse", DATES[5:10], price=7.5)])
    nse[cols].to_parquet(data / "raw/day/NSE_N.parquet")
    quotes("kite_bse", DATES[:10], price=7.5)[cols].to_parquet(data / "raw/day/BSE_B.parquet")
    quotes("bhav_nse", DATES[5:10], price=7.5, symbol="N").assign(series="EQ", isin_inferred=False)[
        ["date", "isin", "symbol", "series", "close", "volume", "isin_inferred", "source"]].to_parquet(
        data / "processed/nse_sessions.parquet")
    audit = build(data, results).set_index("isin")
    out = pd.read_parquet(data / f"processed/day/{ISIN}.parquet")
    assert out.exchange.tolist() == ["BSE"] * 5 + ["NSE"] * 5
    assert out.close.eq(7.5).all()
    assert out.loc[out.is_switch_day, "date"].tolist() == [DATES[5]]
    assert audit.loc[ISIN, "pre_listing_kite_rows_dropped"] == 5


def test_independent_check_regressions_renamed_predecessor_sme_fill_and_predecessor_segment(tmp_path):
    """the author's the exchange stitching check: (1) a predecessor under another symbol, same issuer code, is not pre-listing;
    (2) SME trades Kite lacks come from NSE bhavcopy; (3) predecessor rows take its dated segment."""
    import numpy as np
    data, results = tmp_path / "data", tmp_path / "results"
    for folder in ["raw/day", "raw/bhavcopy_day", "processed"]:
        (data / folder).mkdir(parents=True)
    pred, sme_isin = "INE002A01026", "INE003A01019"
    pd.DataFrame([
        dict(isin=ISIN, nse_symbol="NEWNAME", bse_symbol="B", chosen_symbol="NEWNAME", chosen_exchange="NSE", is_sme=False),
        dict(isin=sme_isin, nse_symbol="S", bse_symbol=None, chosen_symbol="S", chosen_exchange="NSE", is_sme=False),
    ]).to_parquet(data / "processed/securities.parquet")
    cols = ["date", "open", "high", "low", "close", "volume"]
    rng = np.random.default_rng(3)
    prices = 100 * np.cumprod(1 + rng.normal(0, 0.02, 90))
    kite = pd.concat([quotes("kite_nse", DATES[i:i + 1], price=round(p / 10, 1)) for i, p in enumerate(prices)])
    kite[cols].to_parquet(data / "raw/day/NSE_NEWNAME.parquet")
    quotes("kite_bse", DATES, price=10.0)[cols].to_parquet(data / "raw/day/BSE_B.parquet")
    quotes("kite_nse", DATES[3:6])[cols].to_parquet(data / "raw/day/NSE_S.parquet")  # Kite lacks SME days 0-2
    old = pd.concat([quotes("bhav_nse", DATES[i:i + 1], price=p, symbol="OLDNAME") for i, p in enumerate(prices[:60])])
    old.assign(isin=pred).to_parquet(data / f"raw/bhavcopy_day/{pred}.parquet")
    sessions = pd.concat([
        old.assign(isin=pred, series="EQ"),
        quotes("bhav_nse", DATES[60:], symbol="NEWNAME").assign(series="EQ"),
        quotes("bhav_nse_sme", DATES[:3], price=50.0, symbol="S").assign(isin=sme_isin, series="SM"),
        quotes("bhav_nse", DATES[3:6], symbol="S").assign(isin=sme_isin, series="EQ"),
    ])[["date", "isin", "symbol", "series", *["open", "high", "low", "close"], "volume"]].assign(
        isin_inferred=False, source="bhav_nse")
    sessions.to_parquet(data / "processed/nse_sessions.parquet")
    audit = build(data, results).set_index("isin")
    out = pd.read_parquet(data / f"processed/day/{ISIN}.parquet")
    assert out.exchange.eq("NSE").all() and not out.is_switch_day.any()            # (1)
    assert audit.loc[ISIN, "pre_listing_kite_rows_dropped"] == 0
    assert out.identity.tolist() == ["old_isin"] * 60 + ["confirmed"] * 30
    assert out.identity_isin.iloc[:60].eq(pred).all()
    assert out.is_sme.eq(False).all()                                                 # (3)
    sme = pd.read_parquet(data / f"processed/day/{sme_isin}.parquet")
    assert sme.source.tolist() == ["bhav_nse_sme"] * 3 + ["kite_nse"] * 3            # (2)
    assert sme.is_sme.tolist() == [True] * 3 + [False] * 3
    assert sme.close.tolist()[:3] == [50.0] * 3


def test_noncurrent_predecessor_sme_rows_keep_superseded_marker(tmp_path):
    """the author round 3 (OSWALSEEDS): SME rows of an old ISIN appear in the delisted-stock recovery and nse_sessions; the SME fill
    must not add an unmarked copy that wins the de-duplication."""
    import numpy as np
    data, results = tmp_path / "data", tmp_path / "results"
    for folder in ["raw/day", "raw/bhavcopy_day", "processed"]:
        (data / folder).mkdir(parents=True)
    pred = "INE002A01026"
    pd.DataFrame([dict(isin=ISIN, nse_symbol="NEW", bse_symbol=None, chosen_symbol="NEW",
                       chosen_exchange="NSE", is_sme=False)]).to_parquet(data / "processed/securities.parquet")
    cols = ["date", "open", "high", "low", "close", "volume"]
    prices = 100 * np.cumprod(1 + np.random.default_rng(5).normal(0, 0.02, 90))
    pd.concat([quotes("kite_nse", DATES[i:i + 1], price=round(p / 6, 2)) for i, p in enumerate(prices)])[cols].to_parquet(
        data / "raw/day/NSE_NEW.parquet")
    old = pd.concat([quotes("bhav_nse_sme", DATES[i:i + 1], price=p, symbol="OLD") for i, p in enumerate(prices[:60])])
    old.assign(isin=pred, series="SM").to_parquet(data / f"raw/bhavcopy_day/{pred}.parquet")
    pd.concat([old.assign(isin=pred, series="SM"), quotes("bhav_nse", DATES[60:], symbol="NEW").assign(series="EQ")])[
        ["date", "isin", "symbol", "series", "open", "high", "low", "close", "volume"]].assign(
        isin_inferred=False, source="bhav_nse").to_parquet(data / "processed/nse_sessions.parquet")
    build(data, results)
    predecessor = pd.read_parquet(data / f"processed/day/{pred}.parquet")
    assert len(predecessor) == 60 and predecessor.superseded_by.eq(ISIN).all()


def archive_build(tmp_path, dates, archive_days, ratios, kite_start, bse_days=None, first_sme=True):
    data, results = tmp_path / "data", tmp_path / "results"
    for folder in ["raw/day", "raw/bhavcopy_day", "processed"]:
        (data / folder).mkdir(parents=True)
    pd.DataFrame([dict(isin=ISIN, nse_symbol="N", bse_symbol="B", chosen_symbol="N",
                       chosen_exchange="NSE")]).to_parquet(data / "processed/securities.parquet")
    if bse_days is None:
        bse_days = dates
    quotes("kite_bse", bse_days, 80, 101).to_parquet(data / "raw/day/BSE_B.parquet")
    quotes("kite_nse", dates[kite_start:], 120, 37).to_parquet(data / "raw/day/NSE_N.parquet")
    ratios = pd.Series(ratios, dtype=float, index=range(len(archive_days)))
    archive = quotes("bhav_nse", archive_days, 80 * ratios, 13).assign(
        open=78 * ratios, high=84 * ratios, low=77 * ratios, series="EQ", isin_inferred=False)
    if first_sme:
        archive.loc[0, "series"] = "ST"
    # Another security establishes the exchange sessions, even on days B does not trade.
    calendar = quotes("bhav_nse", dates).assign(isin="INE001A01036", series="EQ", isin_inferred=False)
    pd.concat([calendar, archive, quotes("bhav_nse", dates[kite_start:]).assign(
        series="EQ", isin_inferred=False)]).to_parquet(data / "processed/nse_sessions.parquet")
    audit = build(data, results).iloc[0]
    return pd.read_parquet(data / f"processed/day/{ISIN}.parquet"), audit


@pytest.mark.parametrize("split", [False, True])
def test_own_isin_archive_prices_volume_and_kite_calibration(tmp_path, split):
    days = DATES[2:15].delete(7)
    factors = [2.35] * 6 + [1.175 if split else 2.35] * 6
    # Paired closes wander around each segment median. One archive day lacks a BSE pair.
    ratios = [f * d for f, d in zip(factors, [1, .99, 1.01, 1, 1, 1] * 2)]
    out, audit = archive_build(tmp_path, DATES, days, ratios, 15, DATES.delete(3))
    assert audit.archive_fill == "filled" and audit.archive_rows_filled == 12
    assert audit.archive_factor_segments == (2 if split else 1)
    assert audit.switch_date == days[0].date() and audit.switch_calibration == "stable"
    assert audit.switch_ratio == pytest.approx(1.5)
    filled = out[out.archive_factor.notna()]
    assert filled.date.tolist() == days.tolist()
    assert filled.archive_factor.tolist() == pytest.approx(factors)
    assert filled.source.tolist() == ["bhav_nse_sme"] + ["bhav_nse"] * 11
    assert filled.price_basis.eq("kite_bse_adjusted").all()
    assert filled.volume_nse.eq(13).all() and pd.isna(filled.volume_bse.iloc[1])
    assert filled.volume.tolist() == pytest.approx([13 * f for f in factors])
    for field, price in [("open", 78), ("high", 84), ("low", 77), ("close", 80)]:
        assert filled[field].tolist() == pytest.approx([price * r / f for r, f in zip(ratios, factors)])
    assert (filled.volume * filled.close).tolist() == pytest.approx([13 * 80 * r for r in ratios])
    assert DATES[9] not in set(out.date)
    early = prices_asof(out, days[3]).iloc[-1]
    assert early.close == pytest.approx(80 * ratios[3]) and early.volume == 13
    assert early.price_basis == "unadjusted" and pd.isna(early.archive_factor)
    assert prices_asof(out, DATES[33]).close.iloc[2] == pytest.approx(80)
    adjusted = prices_asof(out, DATES[34])
    assert adjusted.close.iloc[2] == pytest.approx(120)
    assert adjusted.close.iloc[0] == 120 and not adjusted.price_link_unverified.any()


@pytest.mark.parametrize("ratios,reason", [
    ([1] * 3, "Only 3"),
    ([1 + .025 * i for i in range(16)], "within tolerance"),
    ([2] * 8 + [1] * 3, "3 overlap pairs"),
])
def test_unstable_archive_period_preserves_previous_selection_and_lists_reason(tmp_path, ratios, reason):
    from src.data.stitch_report import write_report
    days = DATES[1:len(ratios) + 1]
    out, audit = archive_build(tmp_path, DATES, days, ratios, 20)
    assert audit.archive_fill == "unstable" and reason in audit.archive_fill_reason
    assert audit.archive_rows_filled == audit.archive_factor_segments == audit.bse_gap_rows == 0
    assert out.archive_factor.isna().all()
    # The pre-existing SME recovery still selects its original unadjusted candle.
    assert out.loc[out.date.eq(days[0]), "price_basis"].item() == "unadjusted"
    assert out.loc[out.date.isin(days[1:]), "exchange"].empty
    write_report(tmp_path / "data", tmp_path / "results")
    report = (tmp_path / "results/stitch_report.md").read_text()
    assert f"| {ISIN} | N | {audit.archive_fill_reason} |" in report


def test_archive_gap_counts_market_sessions_and_restarts_warmup(tmp_path):
    dates = pd.bdate_range("2018-01-01", periods=275, tz=TZ)
    # The first gap has 60 intervening sessions, the second has 61.
    archive = dates[3:12].append(dates[72:135])
    bse_days = dates.delete(list(range(140, 150)))
    out, audit = archive_build(tmp_path, dates, archive, 1.0, 196, bse_days)
    assert audit.archive_fill == "filled" and audit.bse_gap_rows == 51
    assert out[out.bse_in_nse_gap].date.tolist() == bse_days.intersection(dates[135:196]).tolist()
    assert not out.date.isin(dates[12:72]).any()
    assert out[out.is_switch_day].date.tolist() == [dates[3], dates[196]]
    assert out[out.volume_warmup].date.tolist() == [*archive[:60], *dates[196:256]]
    assert out.loc[out.bse_in_nse_gap, "volume"].eq(101).all()
    assert not prices_asof(out, dates[180]).bse_in_nse_gap.any()
    assert prices_asof(out, dates[215]).loc[lambda d: d.bse_in_nse_gap, "close"].eq(120).all()


def test_unresolved_step_keeps_bse_until_kite_nse(tmp_path):
    # A BSE holiday leaves an NSE trade between the old and new paired levels.
    days = DATES[2:15]
    out, audit = archive_build(tmp_path, DATES, days, [2] * 6 + [1] * 7, 15,
                               DATES.delete(8), first_sme=False)
    assert audit.archive_fill == "unstable" and "unpaired archive trades" in audit.archive_fill_reason
    assert audit.switch_date == DATES[15].date()
    assert out.loc[out.date.lt(DATES[15]), "source"].eq("kite_bse").all()
    assert out.loc[out.date.lt(DATES[15]), "volume"].eq(101).all()
    assert out.loc[out.date.ge(DATES[15]), "source"].eq("kite_nse").all()


def test_multiple_long_gaps_restart_at_archive_and_kite_without_initial_switch(tmp_path):
    dates = pd.bdate_range("2018-01-01", periods=310, tz=TZ)
    archive = dates[:10].append(dates[71:141])
    out, audit = archive_build(tmp_path, dates, archive, 2.0, 202)
    assert audit.switch_date is None and audit.first_nse == dates[0].date()
    assert out.loc[out.is_switch_day, "date"].tolist() == [dates[71], dates[202]]
    assert out.loc[out.volume_warmup, "date"].tolist() == [*dates[71:131], *dates[202:262]]
    assert out.loc[out.bse_in_nse_gap, "date"].tolist() == [*dates[10:71], *dates[141:202]]
    assert audit.switch_calibration == "stable"
    calibrated = prices_asof(out, dates[221])
    assert calibrated.close.eq(120).all() and not calibrated.price_link_unverified.any()
