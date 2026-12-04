from datetime import timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.config import RESEARCH_CUTOFF
from src.features import rs_rating as rs


def bars(raw, *, volume=None, adjusted=None, kite=None, benchmark=None):
    n = len(raw)
    return pd.DataFrame({
        "date": pd.bdate_range("2020-01-02", periods=n, tz=rs.TZ), "isin": "A",
        "symbol": "A", "exchange": "NSE", "raw_close": raw,
        "volume": np.ones(n) if volume is None else volume,
        "kite_close": np.full(n, np.nan) if kite is None else kite,
        "adj_close": raw if adjusted is None else adjusted,
        "benchmark": np.ones(n) if benchmark is None else benchmark,
    })


def test_weighted_horizons_first_real_trade_and_prefix_invariance():
    raw = 5 + np.arange(310) ** 1.25
    volume = np.ones(len(raw))
    volume[[0, 1, 52, 250]] = 0
    frame = bars(raw, volume=volume)
    cfg = rs.settings()
    out = rs.stock_features(frame, [], cfg)
    assert not set([0, 1, 52, 250]).intersection(out.index)
    for i in [2, 5, 65, 128, 191, 254, 302]:
        expected = sum(w * raw[i] / raw[max(2, i - n)]
                       for w, n in [(0.4, 63), (0.2, 126), (0.2, 189), (0.2, 252)])
        assert out.at[i, "rs_score"] == pytest.approx(expected)
    # Scale the entire adjusted history as a later back adjustment would.
    prefix = frame.iloc[:280].copy()
    prefix["adj_close"] *= 2
    short = rs.stock_features(prefix, [], cfg)
    long = rs.stock_features(frame, [(frame.date.iloc[285], 10, 1)], cfg)
    pd.testing.assert_frame_equal(short, long.loc[short.index])
    assert rs.stock_features(frame.assign(volume=0), [], cfg).empty


def test_action_terms_and_calendar_gaps():
    prices = bars([100., 42., 210., 140., 70.])
    dates = prices.date
    # The composite split and 1:4 bonus occurs during a holiday. The extra two
    # filings describe the very same terms. A fractional split and a right stay in.
    day = dates[0] + pd.Timedelta(hours=12)
    records = pd.DataFrame([
        (day, "Face value split Rs 10 to Rs 5 / Bonus 1:4", 0.4),
        (day, "Split Rs 10 to Rs 5", 0.5), (day, "Bonus 1:4", 0.8),
        (dates[2], "CONSOLIDATION RE2 TO RS10", np.nan),
        (dates[3], "Split from Rs 3 to Rs 2", 2/3),
        (dates[4], "Rights issue", 0.5),
    ], columns=["date", "subject", "factor"]).assign(isin="A")
    events = rs.action_factors(records)["A"]
    out = rs.stock_features(prices, events, rs.settings())
    assert out.rs_score.tolist() == pytest.approx([1, .84, .84, .56, .28])
    assert list(out.rs_uses_proxy) == [False] * 5


def test_reconstructed_and_missing_endpoints_use_distinct_bases():
    frame = bars([120., np.nan, 60., 18., np.nan], adjusted=[24, 24, 24, 24, 24],
                 kite=[24, 24, 24, 24, 24])
    frame.loc[4, "exchange"] = "BSE"
    events = [(frame.date[1], 2, 1), (frame.date[2], 1, .5)]
    out = rs.stock_features(frame, events, rs.settings())
    # Two archive endpoints take precedence. Between venues the adjusted prices estimate
    # remains separate even though both Kite closes are present.
    np.testing.assert_allclose(out.rs_score, [1, 1, 1, .3, np.nan], equal_nan=True)
    assert out.rs_score_estimated.tolist() == pytest.approx([1, 1, 1, .3, .5])
    assert out.rs_reconstructed.tolist() == [False, True, False, False, False]
    assert out.rs_uses_proxy.tolist() == [False, False, False, False, True]
    assert out.rs_score_adjusted.tolist() == pytest.approx([1] * 5)
    assert pd.isna(out.at[1, "rs_line"])


def test_fixed_table_inclusive_and_date_gated():
    cfg = rs.settings()
    limit = cfg["fixed_thresholds"][42]
    frame = bars([1, limit, limit - 1e-9, 100, .01])
    frame["date"] = pd.date_range(cfg["fixed_available_from"], periods=5, tz=rs.TZ) - pd.Timedelta(days=1)
    out = rs.stock_features(frame, [], cfg)
    assert pd.isna(out.rs_rating_fixed.iloc[0])
    assert out.rs_rating_fixed.iloc[1:].tolist() == [43, 42, 99, 1]


def test_cross_venue_conversion_uses_only_overlap_known_on_signal_day():
    frame = bars([np.nan, 120., np.nan, 240.], kite=[10., 12., 20., 24.],
                 adjusted=[1., 1., 1., 1.])
    frame.loc[2:, "exchange"] = "NSE"
    frame.loc[:1, "exchange"] = "BSE"
    out = rs.stock_features(frame, [], rs.settings())
    # The first BSE trade can be recovered as 100 using the second BSE bar.
    # There is no NSE scale until bar 3. Appending it cannot revise bar 2.
    assert pd.isna(out.rs_score[2]) and out.rs_uses_proxy[2]
    assert out.rs_score[3] == pytest.approx(2.4)
    assert out.rs_reconstructed[3] and not out.rs_uses_proxy[3]
    for n in (1, 2, 3):
        pd.testing.assert_frame_equal(rs.stock_features(frame.iloc[:n], [], rs.settings()), out.iloc[:n])


def test_rs_line_matches_40_bar_high_before_price_and_missing_benchmark():
    frame = bars([100.] + [90.] * 42, benchmark=[10.] + [11.] * 38 + [8., 8., 7., np.nan])
    out = rs.stock_features(frame, [], rs.settings())
    assert out.rs_new_high.iloc[:39].isna().all()
    assert out.rs_line[39] == 11.25
    assert out.rs_new_high.iloc[39:42].tolist() == [True, True, True]
    assert out.rs_new_high_before_price.iloc[39:42].tolist() == [True, False, False]
    assert pd.isna(out.rs_new_high[42])
    assert pd.isna(out.rs_new_high_before_price[42])


def test_ranks_match_inclusive_quantiles_with_ties_nulls_and_singletons():
    values = [1., 2., 2., 2., 5., 7., np.nan]
    scores = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-02"] * len(values) + ["2020-01-03"]),
        "isin": list("ABCDEFGH"), "rs_score": values + [1.],
        "rs_score_adjusted": values[::-1] + [np.nan], "rs_score_estimated": [1.] * 8,
    })
    with duckdb.connect() as db:
        db.register("scores", scores)
        result = rs._rank_year(db, 2020).to_pandas()
    for key in ["", "_adjusted", "_estimated"]:
        for _, group in result.groupby("date"):
            valid = group["rs_score" + key].dropna()
            assert (group["rs_population" + key] == len(valid)).all()
            for idx, value in group["rs_score" + key].items():
                actual = group.at[idx, "rs_rating" + key]
                if pd.isna(value):
                    assert pd.isna(actual)
                else:
                    limits = np.quantile(valid, np.arange(1, 100) / 100)
                    assert actual == max(1, sum(value >= limits))


def write_panel(tmp):
    days = pd.bdate_range("2020-01-02", periods=4, tz=rs.TZ)
    a, old, b, gone, ipo, bad = [f"INE000{x}01011" for x in "ABCDEF"]
    data, reports, cache = tmp / "data", tmp / "reports", tmp / "bse"
    for path in ["processed/day", "processed/adjusted/day", "raw/day"]:
        (data / path).mkdir(parents=True)
    reports.mkdir()
    cache.mkdir()
    stitched = pd.DataFrame([
        (0, a, "BSE", 10, 5, None), (0, b, "BSE", 10, 4, None),
        (1, old, "NSE", 20, 15, a), (1, a, "NSE", 20, 15, None),
        (1, b, "BSE", 15, 6, None), (2, a, "BSE", 90, 200, None),
        (2, b, "BSE", 15, 6, None), (3, a, "NSE", 1, 10, None),
    ], columns=["day", "isin", "exchange", "close", "volume", "superseded_by"])
    stitched["date"] = days[stitched.pop("day")]
    stitched["symbol"] = stitched["isin"]
    stitched["source"] = "kite_" + stitched.exchange.str.lower()
    stitched = stitched.assign(identity="confirmed", archive_factor=np.nan, bse_in_nse_gap=False)
    stitched.to_parquet(data / "processed/day/stocks.parquet", index=False)
    stitched.assign(bad_price=False).to_parquet(data / "processed/adjusted/day/stocks.parquet", index=False)
    nse = pd.DataFrame([
        (0, gone, "EQ", 100, 1), (1, gone, "EQ", 50, 1),
        (1, old, "EQ", 20, 15), (1, old, "BE", 888, 800),
        (1, ipo, "SM", 1000, 1), (1, bad, "EQ", np.nan, 1),
        (2, ipo, "SM", 9, 0), (3, a, "EQ", 1, 20),
    ], columns=["day", "isin", "series", "close", "volume"])
    nse["date"] = days[nse.pop("day")]
    nse.assign(symbol=nse["isin"]).to_parquet(data / "processed/nse_sessions.parquet", index=False)
    for i in range(3):
        bse = pd.DataFrame({"ISIN": [a, b, ipo, "INF000A01011", "INE000Z01011"],
                            "SctySrs": ["A", "M", "B", "A", "F"],
                            "TckrSymb": ["AA", "BB", "CC", "ETF", "BOND"],
                            "ClsPric": [10, 10 if i == 0 else 15, 2000, 123, 450]})
        if i:
            bse["TtlTradgVol"] = [10, 10 if i == 1 else 0, 5, 4, 9]
        bse.to_csv(cache / f"{days[i]:%Y%m%d}.csv", index=False)
    pd.DataFrame({"date": days, "close": [100, 101, 99, 98]}).to_parquet(
        data / "raw/day/NSE_NIFTY 500.parquet", index=False)
    for file in ["action_calendar.csv", "action_calendar_bc.csv"]:
        (reports / file).write_text("isin,date,subject,factor\n")
    (reports / "actions_checked.csv").write_text(
        f"isin,date,ex_date,subject,terms_factor\n{a},2020-01-07,2020-01-03,Split Rs 10 to Rs 1,0.1\n")
    return days, data, reports, cache, (a, old, b, gone, ipo, bad)


def test_real_entry_point_population_and_future_append(tmp_path):
    days, data, reports, cache, (a, old, b, gone, ipo, bad) = write_panel(tmp_path)
    def build_until(i):
        dest = rs.build(data, reports, tmp_path / f"out{i}.parquet",
                        bse_cache=cache, cutoff=days[i].date())
        return pd.read_parquet(dest)

    prefix = build_until(1)
    full = build_until(3)
    pd.testing.assert_frame_equal(prefix, full[full.date <= days[1]].reset_index(drop=True))
    today = prefix[prefix.date == days[1]].set_index("isin")
    # No liquidity or current listing filter. Deduplicate series, exchanges and
    # predecessor overlaps, keep missing scores in the count of trades.
    assert set(today.index) == {a, b, gone, ipo, bad}
    assert set(today.traded_population) == {5}
    assert set(today.rs_population) == {4}
    assert today.loc[[a, b, gone, ipo], "rs_rating"].tolist() == [99, 66, 1, 33]
    assert today.loc[[a, b, gone, ipo], "rs_score"].tolist() == pytest.approx([2, 1.5, .5, 1])
    assert pd.isna(today.at[bad, "rs_rating"])
    assert set(prefix.loc[prefix.date == days[0], "isin"]) == {a, b, gone}
    assert today.at[a, "exchange"] == "NSE"
    assert old not in full["isin"].values
    assert not (full.date == days[2]).any()  # no BSE after first NSE, zero-volume quotes excluded
    assert full.iloc[-1].rs_score == pytest.approx(1)  # delayed the data cleaning alias match first known today
    with pytest.raises(ValueError, match="after the research cutoff"):
        rs.build(data, reports, cutoff=RESEARCH_CUTOFF + timedelta(days=1))


def test_thin_population_days_get_no_rating():
    import numpy as np
    import pandas as pd
    from src.features.rs_rating import mask_thin_days
    days = pd.bdate_range("2017-03-20", periods=12, tz="Asia/Kolkata")
    rows = []
    for i, day in enumerate(days):
        n = 20 if i == 9 else 2000                       # day 9: an NSE holiday, 20 BSE stocks traded
        rows.append(pd.DataFrame({"date": day, "isin": [f"S{k}" for k in range(3)], "rs_population": n,
                                  "rs_rating": [10.0, 50.0, 90.0]}))
    out = mask_thin_days(pd.concat(rows, ignore_index=True), [])
    thin = out[out.date == days[9]]
    assert thin.rs_thin_day.all() and thin.rs_rating.isna().all()
    assert out[out.date != days[9]].rs_rating.notna().all() and not out[out.date != days[9]].rs_thin_day.any()
