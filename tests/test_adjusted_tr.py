"""The corporate-action adjustment acceptance examples use hand-computed native prices and actual Bc spellings."""
from datetime import timedelta
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from src.config import RESEARCH_CUTOFF
from src.data import adjusted_tr as tr
from src.data.adjusted import adjusted_daily
from src.data.stitch import OHLC, TZ

ISIN = "INE000A01010"


@pytest.mark.parametrize(("purpose", "expected"), [
    ("AGM/DIV-RE 0.70 PER SH", .7), ("DIV - RS 19.09 PER SH", 19.09),
    ("AGM/DIV-RS 31 PER SHARE", 31), ("INT DIV RS. 2.5 PER SHARE", 2.5),
    ("INT DIVD RS 0.26/- PR SH", .26), ("INT DIV-RE 0.50 PER SHARE", .5),
    ("INTDIV - RE 0.006 PER SH", .006), ("DIV RE.0.75/- PER SHARE", .75),
    ("AGM/DIV-RS.2/- PER SHARE", 2), ("SPL DIV-RS 2.50 PER SHARE", 2.5),
    ("1ST INT DIV-RS.13 PR SHR", 13), ("DIV- 6.75 SPLDV- 2.75", 9.5),
    ("AGM/DIV-RS-1.5/SPDV-RS 1", 2.5), ("INTDIV RS 20/SPLDV RS 35", 55),
    ("INT DIV-5.75+SPL DIV 1.25", 7), ("DIV- FIN RS.6+SPL RS.2", 8),
    ("INTDIV-RE 1/SPLDIV-RS 5", 6), ("AGM/DIV RS 2.50/BON 1:1", 2.5),
    ("INT DIV-RE 1 SPL DIV-RS 3", 4), ("AGM/DIV-FIN RE.1+SPL RE.1", 2),
    ("DIV: INT RS 5+SPCL RS 40", 45), ("AGM/DIV 4+INT DIV 4.50", 8.5),
    ("AGM/DIV- FIN 8.5+SPL 2.5", 11), ("INTDIV-RS15SPLDIV-RS35", 50),
    ("DIV-FIN 2+INT 2+SPL 2", 6), ("INT&SPLDIV- RS 3.57&RS 2", 5.57),
    ("DIV/SPDIV - RS 2 & RE 1", 3), ("AGM/DIV-FIN 15+INT 19.52", 34.52),
    ("AGM/DIV-FIN-RS3+SPLRS 2.5", 5.5), ("SPL DIV 12.50+FIN DIV 3.0", 15.5),
    ("DIV-RS125SPLDIV-RS240", 365), ("FIN RS 18+SPL RS 25", 43),
    ("DIV - 50% ON FACE VALUE RS 2", 1),
])
def test_purpose_amounts(purpose, expected):
    assert sum(v for _, v in tr.dividend_parts(purpose)) == pytest.approx(expected)


def stock(closes, dates=None, excluded=None):
    if dates is None:
        dates = pd.date_range("2020-04-06", periods=len(closes), tz=TZ)
    raw = pd.DataFrame({"date": dates, "close": np.array(closes, float), "isin": ISIN, "symbol": "ABC",
                        "exchange": "NSE", "identity": "confirmed", "identity_isin": None,
                        "price_basis": "native", "volume": 200,
                        "excluded_return": False if excluded is None else excluded,
                        "bad_price": False, "price_link_unverified": False, "volume_warmup": False})
    for col, ratio in [("open", .95), ("high", 1.1), ("low", .9)]:
        raw[col] = raw.close * ratio
    raw["clean_return"] = raw.close.pct_change().mask(raw.excluded_return)
    return raw


def event(raw, i, texts, previous, close, opening, face=None):
    day = raw.date.iat[i].date()
    quote = tr.Quote(ISIN, close, opening, day, "ex.zip")
    prior = tr.Quote(ISIN, previous, previous, raw.date.iat[i-1].date(), "prior.zip")
    return list(tr.event_rows(day, "ABC", {(t, "bc"): "bc_test.csv" for t in texts},
                              quote, prior, (face, "")))


def test_dividend_native_returns_anchor_week_and_shape():
    raw = stock([50, 52, 49.4, 50.7, 53])
    adj_bars = adjusted_daily(raw)
    # Native prior price 104, although the historical split-adjusted close is 52.
    notices = event(raw, 2, ["FIN DIV-RS 4", "SPL DIV-RE 1.20", "AGM/FIN DIV-RS 4"],
                    104, 98.8, 104)
    bars, audit = tr.adjust_stock(adj_bars, raw, notices)
    assert audit[0]["amount"] == pytest.approx(5.2)
    assert audit[0]["f"] == pytest.approx(.95)
    growth = bars.close.pct_change()
    assert growth.iat[2] == pytest.approx((98.8 + 5.2) / 104 - 1)
    assert growth.iat[2] == pytest.approx(98.8 / (104 * .95) - 1)
    np.testing.assert_allclose(growth.iloc[[1, 3, 4]], adj_bars.close.pct_change().iloc[[1, 3, 4]])
    np.testing.assert_allclose(bars[OHLC], adj_bars[OHLC].mul(bars.tr_factor, axis=0))
    assert bars.close.iat[-1] == raw.close.iat[-1]
    pd.testing.assert_series_equal(bars.volume, adj_bars.volume)
    week = tr.tr_weekly(bars).iloc[0]
    assert (week.high, week.low, week.close, week.volume) == (bars.high.max(), bars.low.min(), 53, 1000)
    assert (week.event, week.dividend, week.tr_factor) == ("dividend", 5.2, 1)


@pytest.mark.parametrize("excluded", [False, True])
def test_dividend_with_market_move_includes_cash(excluded):
    raw = stock([100, 98, 104], excluded=[False, excluded, False])
    rows = event(raw, 1, ["DIV - RS 5"], 100, 98, 100)
    daily, _ = tr.adjust_stock(adjusted_daily(raw), raw, rows)
    assert rows[0]["f"] == pytest.approx(98 / 103)
    assert daily.close.pct_change().iat[1] == pytest.approx(.03)


@pytest.mark.parametrize(("opening", "flagged"), [(84, True), (85.5, False), (87, False)])
def test_rights_premium_terp_and_open_crosscheck(opening, flagged):
    raw = stock([100, 93, 95], excluded=[False, True, False])
    assert tr.rights_terms("RIGHTS 2:5@ PREM RS 75", 10) == (2, 5, 85)
    rows = event(raw, 1, ["RIGHTS 1:4 @PRM RS 40"], 100, 93, opening, face=10)
    r, = rows
    assert (r["issue_price"], r["f"], r["open_factor"]) == (50, .9, opening/100)
    assert r["rights_difference"] == pytest.approx(opening/90 - 1)
    assert r["flagged_rights"] == flagged
    bars, _ = tr.adjust_stock(adjusted_daily(raw), raw, rows)
    assert bars.close.pct_change().iat[1] == pytest.approx(93/90 - 1)
    assert bars.volume.tolist() == [200]*3


@pytest.mark.parametrize("purpose", ["DEMERGER", "SCHEME OF ARRANGEMENT", "CAPITAL REDUCTION",
                                     "RIGHTS 2:5 @ PREM RS 75", "RIGHTS- 1NCD&2WRNTS:8EQSH"])
def test_determined_or_flat_on_excluded_date(purpose):
    raw = stock([100, 62, 65], excluded=[False, True, False])
    rows = event(raw, 1, [purpose], 100, 62, 60)
    r, = rows
    assert r["f"] == (.6 if purpose == "DEMERGER" else None)
    assert "ex.zip OPEN" in r["source"] and "prior.zip CLOSE" in r["source"]
    daily, audit = tr.adjust_stock(adjusted_daily(raw), raw, rows)
    assert daily.close.pct_change().iat[1] == pytest.approx(62/60 - 1 if purpose == "DEMERGER" else 0)
    assert audit[0]["status"] == ("applied" if purpose == "DEMERGER" else "retained the adjusted prices")
    assert daily.close.iat[-1] == 65


def test_share_event_volume_unexplained_bse_and_cutoff():
    dates = pd.date_range(end=RESEARCH_CUTOFF + timedelta(days=1), periods=7, tz=TZ)
    raw = stock([99, 100, 101, 51, 200, 202, 999], dates, [False, False, False, True, True, False, False])
    raw.loc[:1, "exchange"] = "BSE"
    adj_bars = adjusted_daily(raw, {dates[3]: .5})
    notices = [*event(raw, 1, ["DIV - RE 1"], 99, 100, 99),
               *event(raw, 6, ["DIV - RS 120"], 202, 999, 202)]
    daily, audit = tr.adjust_stock(adj_bars, raw, notices)
    assert daily.date.iat[-1].date() == RESEARCH_CUTOFF and daily.close.iat[-1] == 202
    assert daily.event.iloc[3:5].tolist() == ["share_event", "unexplained"]
    assert [r["status"] for r in audit] == ["no NSE-to-NSE return", "retained the adjusted prices", "retained the adjusted prices"]
    pd.testing.assert_frame_equal(adj_bars, daily[adj_bars.columns])
    np.testing.assert_allclose(daily.volume, [400, 400, 400, 200, 200, 200])


def test_percent_unknown_terms_and_multiple_filings():
    assert tr.dividend_parts("DIV - 50%") is None
    assert tr.dividend_parts("DIV - 50%", 10) == [("DIV", 5)]
    assert tr.dividend_parts("INTERIM DIVIDEND") is None
    assert tr.rights_terms("RIGHTS- 2:5@PREUM RS 39.50", 10) == (2, 5, 49.5)
    assert tr.rights_terms("RIGHTS@3:2 AT PAR", 2) == (3, 2, 2)
    assert tr.rights_terms("RIGHTS 2:5 @ PREM RS 75") is None
    assert tr._dividends([("FIN DIV-RS 2", "bc_a"), ("SPL DIV-RS 2", "bc_b"),
                          ("AGM/DIV-RS 2/SPLDIV-RS 2", "bc_b")], None) == 4


def test_two_archive_formats_point_in_time_mapping_and_bc_dates(tmp_path):
    # Old shares under the same ticker must not supply P for the new issuer.
    new_isin = "INE111A01010"
    files = []
    for day, prices, modern in [("2024-07-04", [(ISIN, 500, 490)], False),
                                ("2024-07-05", [(new_isin, 100, 95)], False),
                                ("2024-07-08", [(new_isin, 96, 93)], True)]:
        day = pd.Timestamp(day).date()
        path = tmp_path / f"{day}.csv.zip"
        cols = (["TckrSymb", "SctySrs", "ClsPric", "OpnPric", "TradDt", "ISIN"] if modern else
                ["SYMBOL", "SERIES", "CLOSE", "OPEN", "TIMESTAMP", "ISIN"])
        data = [["ABC", "EQ", c, p, day.isoformat() if modern else day.strftime("%d-%b-%Y"), isin]
                for isin, c, p in prices]
        with ZipFile(path, "w") as z:
            z.writestr("cm.csv", pd.DataFrame(data, columns=cols).to_csv(index=False))
        files.append((day, path))
    header = "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
    bc = []
    for i, d in enumerate(["08/07/2024", "2024-07-08"]):
        path = tmp_path / f"bc_{i}.csv"
        path.write_text(header + f"EQ,ABC,Company, Limited,,,,{d},,,FIN DIV-RS 2\n"
                        + f"BE,ABC,Company,,,,{d},,,FIN DIV-RS 2\n"
                        + f"EQ,ABC,Company,,,,{d},,,SPL DIV-RE 1\n"
                        + f"EQ,ABC,Company,,,,{RESEARCH_CUTOFF+timedelta(days=1)},,,DIV-RS 800\n")
        bc.append((files[0][0], path))
    for name in tr.CALENDARS:
        (tmp_path / name).write_text("isin,symbol,date,subject\n")
    table = tr.event_table(bc, files, tmp_path)
    r, = table.itertuples()
    assert (r.native_isin, r.P, r.native_open, r.amount) == (new_isin, 100, 93, 3)
    assert r.f == pytest.approx(96 / 99) and "bc_1.csv" in r.source


def test_partial_percent_payment_and_known_rupees_are_audited_separately():
    raw = stock([100, 92])
    rows = event(raw, 1, ["FIN DIV-RS 5 + SPL DIV 20%"], 100, 92, 100)
    assert [(r["status"], r["amount"]) for r in rows] == [
        ("percentage dividend missing face value", None), ("ready", 5)]
    daily, _ = tr.adjust_stock(adjusted_daily(raw), raw, rows)
    assert daily.close.pct_change().iat[1] == pytest.approx((92+5)/100 - 1)


def test_rescheduled_notice_does_not_apply_twice_or_erase_other_payments(tmp_path):
    header = "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
    files = []
    for i, (day, ex) in enumerate([("2024-05-01", "2024-05-02"), ("2024-05-02", "2024-05-07"),
                                   ("2024-05-07", "2024-05-07")]):
        file = tmp_path / f"bc_{i}.csv"
        file.write_text(header + f"EQ,ABC,Company,,,,{ex},,,FIN DIV-RS 2\n" +
                        "EQ,ABC,Company,,,,2024-05-02,,,SPL DIV-RE 1\n")
        files.append((pd.Timestamp(day).date(), file))
    for name in tr.CALENDARS:
        (tmp_path / name).write_text("isin,symbol,date,subject\n")
    by_key = tr.filings(files, tmp_path)
    raw = stock([100, 99], pd.date_range("2024-05-01", periods=2, tz=TZ))
    day = raw.date.iat[1].date()
    quote = tr.Quote(ISIN, 99, 100, day, "ex.zip")
    prior = tr.Quote(ISIN, 100, 100, raw.date.iat[0].date(), "prior.zip")
    rows = list(tr.event_rows(day, "ABC", by_key[day, "ABC"], quote, prior, (None, "")))
    assert [(r["amount"], r["status"]) for r in rows] == [(2, "superseded ex-date"), (1, "ready")]


def test_normal_capital_action_uses_native_basis_and_predecessor_identity():
    raw = stock([80, 85])
    raw["identity"] = "old_isin"
    raw["identity_isin"] = ISIN
    raw["isin"] = "INE000A01028"
    rows = event(raw, 1, ["DEMERGER"], 100, 90, 80)
    daily, audit = tr.adjust_stock(adjusted_daily(raw), raw, rows)
    assert daily.close.pct_change().iat[1] == pytest.approx(90 / 80 - 1)
    assert audit[0]["isin"] == "INE000A01028" and audit[0]["native_isin"] == ISIN


def test_resumable_build_reuses_complete_pairs_and_repairs_interrupted_publication(tmp_path, monkeypatch):
    source, adj_bars, output, results = [tmp_path / s for s in ("clean", "adjusted", "tr", "results")]
    source.mkdir()
    (adj_bars / "day").mkdir(parents=True)
    raw = stock([100, 96, 98, 99, 100])
    base = adjusted_daily(raw)
    filename = ISIN + ".parquet"
    raw.to_parquet(source / filename)
    base.to_parquet(adj_bars / "day" / filename)
    monkeypatch.setattr(tr.adjusted, "CLEAN_DAY", source)
    monkeypatch.setattr(tr.adjusted, "ADJUSTED", adj_bars)
    monkeypatch.setattr(tr, "OUTPUT", output)
    monkeypatch.setattr(tr, "RESULTS", results)
    monkeypatch.setattr(tr, "input_files", lambda: ([1], [1]))
    table = pd.DataFrame(event(raw, 1, ["DIV-RS 5"], 100, 96, 100))
    monkeypatch.setattr(tr, "catalog", lambda *_: ("test", table))
    tr.build()
    daily = output / "day" / filename
    weekly = output / "week" / filename
    before = (daily.stat().st_mtime_ns, weekly.stat().st_mtime_ns)
    ledger = (results / "corporate_action_events.csv").read_bytes()
    tr.build()
    assert before == (daily.stat().st_mtime_ns, weekly.stat().st_mtime_ns)
    weekly.unlink()
    tr.build()
    assert weekly.is_file() and (results / "corporate_action_events.csv").read_bytes() == ledger
    pd.testing.assert_frame_equal(pd.read_parquet(adj_bars / "day" / filename), base)
    assert pd.read_parquet(daily).close.pct_change().iat[1] == pytest.approx((96+5)/100 - 1)


def test_early_bhavcopy_inference_uses_first_identified_quote(tmp_path):
    archives = []
    for day_string, has_id in [("2011-06-21", False), ("2011-06-22", True)]:
        day = pd.Timestamp(day_string).date()
        path = tmp_path / f"{day}.csv.zip"
        cols = ["SYMBOL", "SERIES", "CLOSE", "OPEN", "TIMESTAMP"]
        data = ["ABC", "EQ" if has_id else "BE", 100, 98, day.strftime("%d-%b-%Y")]
        if has_id:
            cols.append("ISIN")
            data.append(ISIN)
        with ZipFile(path, "w") as z:
            z.writestr("cm.csv", pd.DataFrame([data], columns=cols).to_csv(index=False))
        archives.append((day, path))
    first, series, symbols = tr.initial_mapping(archives)
    assert first == archives[1][0]
    day, path = archives[0]
    q = tr.quotes(path, day, series, symbols)["ABC"]
    assert (q.isin, q.close, q.open, q.day) == (ISIN, 100, 98, day)


def test_distinct_regular_and_special_same_amount_in_same_snapshot():
    notices = [("DIV-RS 2", "bc_a"), ("SPL DIV-RS 2", "bc_a")]
    assert tr._dividends(notices, None) == 4


@pytest.fixture(scope="module")
def real_actions():
    # Consecutive native sessions around each event, including the last Bc notice.
    sessions = {"2020-05-12", "2020-05-13", "2023-07-19", "2023-07-20", "2025-04-04", "2025-04-07"}
    bc, archives = tr.input_files()
    archives = [(d, p) for d, p in archives if d.isoformat() in sessions]
    bc = [(d, p) for d, p in bc if d.isoformat() in sessions]
    if not archives and not tr.FACE_REFERENCE.exists():
        pytest.skip("Local NSE research archives are unavailable")
    assert len(archives) == len(sessions)
    return tr.event_table(bc, archives)


@pytest.mark.parametrize(("symbol", "day", "prior", "opening"), [
    ("RELIANCE", "2023-07-20", 2841.85, 2580),
    ("SIEMENS", "2025-04-07", 4928.15, 2450),
])
def test_real_demerger_open_over_native_prior(real_actions, symbol, day, prior, opening):
    rows = real_actions.query("symbol == @symbol and ex_date == @day and type == 'demerger'")
    record, = tr._records(rows)
    assert (record["P"], record["native_open"], record["method"]) == (prior, opening, "demerger OPEN")
    assert record["f"] == pytest.approx(opening / prior)
    assert real_event_return(record) == pytest.approx(record["native_close"] / opening - 1)


def test_real_reliance_2020_partly_paid_rights(real_actions):
    rows = real_actions.query("symbol == 'RELIANCE' and ex_date == '2020-05-13' and type == 'rights'")
    record, = tr._records(rows)
    assert "PARTLY PAID" in record["terms"] and "PREMIUM RS 1247" in record["terms"]
    assert (record["P"], record["face_value"], record["issue_price"], record["method"]) == (1479.25, 10, 1257, "TERP")
    terp = (15 * 1479.25 + 1257) / 16
    assert record["f"] == pytest.approx(terp / 1479.25)
    assert real_event_return(record) == pytest.approx(record["native_close"] / terp - 1)


def real_event_return(record):
    name = record["native_isin"] + ".parquet"
    endpoints = pd.to_datetime([record["prior_date"], record["ex_date"]]).tz_localize(TZ)
    raw, adj_bars = [pd.read_parquet(folder / name, filters=[("date", "in", endpoints)])
                for folder in [tr.adjusted.CLEAN_DAY, tr.adjusted.ADJUSTED / "day"]]
    assert len(adj_bars) == 2
    bars, (audit,) = tr.adjust_stock(adj_bars, raw, [record])
    actual = bars.close.iat[1] / bars.close.iat[0] - 1
    assert audit["event_return"] == pytest.approx(actual)
    return actual


def test_face_value_at_ex_date_across_isin_and_symbol_changes(tmp_path):
    reference = tmp_path / "equity.csv"
    reference.write_text("SYMBOL, ISIN NUMBER, FACE VALUE\nNEW,INE000A01036,5\n")
    header = "isin,symbol,date,subject\n"
    for name in tr.CALENDARS:
        (tmp_path / name).write_text(header)
    (tmp_path / "action_calendar.csv").write_text(
        header + "INE000A01010,OLD,2015-09-01,Face Value Split From Rs.10/- To Re.1/-\n"
        + "INE000A01036,NEW,2022-05-10,Consolidation of equity shares from Re 1 to Rs 5\n")
    faces = tr.face_history(tmp_path, reference)
    for day, expected in [("2015-08-31", 10), ("2015-09-01", 1), ("2020-05-13", 1), ("2022-05-10", 5)]:
        value, _ = tr.historical_face(ISIN, pd.Timestamp(day).date(), *faces)
        assert value == expected
        assert tr.rights_terms("RIGHTS 1:15 PARTLY PAID @ PREMIUM RS 25", value) == (1, 15, 25 + expected)
    assert tr.rights_terms("RIGHTS 1:15 @ RS 25", 10) == (1, 15, 25)
    mixed = tr.rights_terms("RIGHTS 4:25 FULLY PAID @ PREMIUM RS 500 / 2:25 PARTLY PAID @ PREMIUM RS 605", 10)
    assert tr.terp_factor(800, mixed) == pytest.approx((25*800 + 4*510 + 2*615) / (31*800))


def test_kite_already_adjusted_special_dividend_uses_native_endpoints():
    # MAJESCO 2020-12-23: Kite's series has no ex-date drop (already adjusted), native prices fall 985.65 -> 12.2 with a
    # ₹974 dividend. The day's total return must be (12.2 + 974) / 985.65 - 1, not Kite's return divided by f.
    raw = stock([8.4, 8.5, 8.9, 9.3])
    rows = event(raw, 2, ["INTDIV-RS 974 PER SH"], 985.65, 12.2, 12.2)
    daily, audit = tr.adjust_stock(adjusted_daily(raw), raw, rows)
    assert daily.close.pct_change().iat[2] == pytest.approx((12.2 + 974) / 985.65 - 1)
    assert audit[0]["status"] == "applied"


@pytest.mark.parametrize("excluded", [False, True])
def test_implausible_event_return_is_not_applied(excluded):
    # KARDA 2021-08-12: undocumented 10:1 split with a tiny dividend; native endpoints 201.05 -> 21.1.
    raw = stock([208, 201.05, 21.1, 21.5], excluded=[False, False, excluded, False])
    rows = event(raw, 2, ["DIV - RS 0.05 PER SH"], 201.05, 21.1, 21.1)
    adj_bars = adjusted_daily(raw)
    daily, audit = tr.adjust_stock(adj_bars, raw, rows)
    np.testing.assert_allclose(daily.close.pct_change().iloc[1:], adj_bars.close.pct_change().iloc[1:])
    assert audit[0]["status"] == ("retained the adjusted prices" if excluded else "implausible event return")


def test_stock_split_numbers_are_not_dividends():
    # DWARKESH 2017-08-10: "AGM/DIVRS10/STK SPT10 TO1" is a ₹10 dividend plus a 10 -> 1 split.
    assert tr.dividend_parts("AGM/DIVRS10/STK SPT10 TO1", 10) == [("DIV", 10.0)]


def test_rights_above_market_price_do_not_adjust():
    # OLIL 2026-02-26: 1:5 at ₹313 (FV 10 + premium 303) with a ₹300 close: TERP > P, so no adjustment.
    raw = stock([300, 294, 296], excluded=[False, True, False])
    rows = event(raw, 1, ["RIGHTS 1:5 @ PREMIUM RS 303/-"], 300, 294, 294, face=10)
    assert rows[0]["f"] == 1.0


def test_demerger_day_return_is_close_over_open_without_prior_alignment():
    # THOMASCOOK 2019-12-05: Kite lacks the prior candle and pre-adjusted earlier prices; return = 66.45 / 69.9 - 1.
    raw = stock([119.85, 116.70, 66.45, 63.15], excluded=[False, False, True, False])
    rows = event(raw, 2, ["DEMERGER"], 149.5, 66.45, 69.9)
    for r in rows:
        r["prior_date"] = "1999-01-01"  # not the previous candle
    daily, audit = tr.adjust_stock(adjusted_daily(raw), raw, rows)
    assert daily.close.pct_change().iat[2] == pytest.approx(66.45 / 69.9 - 1)
    assert audit[0]["status"] == "applied"


def test_price_only_mode_keeps_events_but_not_dividends():
    # the price-only rerun: the ex-date return is the native price return C/P (removing a dividend Kite embedded, MAJESCO-style),
    # the dividend yield is recorded for cash crediting, and other days and the latest close are unchanged.
    raw = stock([8.4, 8.5, 8.9, 9.3])
    rows = event(raw, 2, ["INTDIV-RS 974 PER SH"], 985.65, 12.2, 12.2)
    adj_bars = adjusted_daily(raw)
    daily, _ = tr.adjust_stock(adj_bars, raw, rows, price_only=True)
    growth = daily.close.pct_change()
    assert growth.iat[2] == pytest.approx(12.2 / 985.65 - 1)
    assert daily.dividend_yield.iat[2] == pytest.approx(974 / 985.65)
    np.testing.assert_allclose(growth.iloc[[1, 3]], adj_bars.close.pct_change().iloc[[1, 3]])
    assert daily.close.iat[-1] == raw.close.iat[-1]
    # rights still adjust in price-only mode
    raw = stock([100, 93, 95], excluded=[False, True, False])
    rows = event(raw, 1, ["RIGHTS 1:4 @PRM RS 40"], 100, 93, 90, face=10)
    bars, _ = tr.adjust_stock(adjusted_daily(raw), raw, rows, price_only=True)
    assert bars.close.pct_change().iat[1] == pytest.approx(93 / 90 - 1)
