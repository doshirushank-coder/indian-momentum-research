from datetime import date

import pandas as pd
import pytest

from src.features import size_groups as sg


def daily_panel(values: dict, start="2011-01-03", periods=400):
    days = pd.bdate_range(start, periods=periods, tz="Asia/Kolkata")
    rows = [pd.DataFrame({"date": days, "isin": isin, "traded": float(v)}) for isin, v in values.items()]
    return pd.concat(rows, ignore_index=True)


def test_effective_dates_and_window_names():
    assert sg.effective_from(date(2020, 6, 30)) == date(2020, 8, 1)
    assert sg.effective_from(date(2020, 12, 31)) == date(2021, 2, 1)
    assert sg.window_end_from_name("Average_Market_Capitalization_of_Listed_Companies_during_Jul_-_Dec_2020_Final.xlsx") == date(2020, 12, 31)
    assert sg.window_end_from_name("Avg._Market_Capitalization_of_listed_companies_during_-Jan-June_2018.xlsx") == date(2018, 6, 30)
    assert sg.window_end_from_name("AverageMarketCapitalization30Jun2025.xlsx") == date(2025, 6, 30)


def test_traded_value_ranks_top_100_large_next_150_mid(monkeypatch):
    monkeypatch.setattr(sg, "LARGE", 2); monkeypatch.setattr(sg, "MID", 4)
    daily = daily_panel({f"S{i}": 100 - i for i in range(6)})
    periods = sg.build_periods(daily, None, date(2012, 6, 30), use_amfi=False)
    first = periods[periods.effective_from == date(2011, 8, 1)].set_index("isin").group
    assert first.to_dict() == {"S0": "large", "S1": "large", "S2": "mid", "S3": "mid", "S4": "small", "S5": "small"}


def test_no_lookahead_group_before_its_effective_date_and_future_data_irrelevant(monkeypatch):
    monkeypatch.setattr(sg, "LARGE", 1); monkeypatch.setattr(sg, "MID", 2)
    daily = daily_panel({"A": 10, "B": 5, "C": 1})
    periods = sg.build_periods(daily, None, date(2012, 6, 30), use_amfi=False)
    assert sg.group_on(periods, "2011-07-29").empty                     # no group before the first rebalance
    assert sg.group_on(periods, "2011-08-01").to_dict() == {"A": "large", "B": "mid", "C": "small"}
    # Changing data after 2011-06-30 cannot change the group in force on 2011-08-01.
    later = daily.copy()
    later.loc[(later["isin"] == "C") & (later.date >= pd.Timestamp("2011-07-01", tz="Asia/Kolkata")), "traded"] = 1e9
    again = sg.build_periods(later, None, date(2012, 6, 30), use_amfi=False)
    assert sg.group_on(again, "2011-08-01").to_dict() == {"A": "large", "B": "mid", "C": "small"}
    assert sg.group_on(again, "2012-02-01")["C"] == "large"            # the next rebalance sees it


def test_amfi_list_wins_and_traded_value_fills_missing_stocks(monkeypatch):
    monkeypatch.setattr(sg, "LARGE", 1); monkeypatch.setattr(sg, "MID", 2)
    daily = daily_panel({"A": 10, "B": 5, "C": 1}, start="2017-07-03", periods=200)
    amfi = pd.DataFrame({"isin": ["A", "B"], "group": ["mid", "large"], "value": [50.0, 90.0],
                         "window_end": [date(2017, 12, 31)] * 2})
    periods = sg.build_periods(daily, amfi, date(2018, 6, 30))
    g = periods[periods.effective_from == date(2018, 2, 1)].set_index("isin")
    assert g.loc["A", "group"] == "mid" and g.loc["B", "group"] == "large" and g.loc["A", "source"] == "amfi"
    assert g.loc["C", "source"] == "traded_value"


def test_xlsx_reader_reads_shared_strings_and_numbers(tmp_path):
    import zipfile
    path = tmp_path / "t.xlsx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                   '<si><t>ISIN</t></si><si><t>Large Cap</t></si></sst>')
        z.writestr("xl/worksheets/sheet1.xml", '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                   '<sheetData><row r="1"><c r="A1" t="s"><v>0</v></c></row>'
                   '<row r="2"><c r="A2" t="inlineStr"><is><t>INE1</t></is></c><c r="C2"><v>12.5</v></c>'
                   '<c r="D2" t="s"><v>1</v></c></row></sheetData></worksheet>')
    from src.features.xlsx import read_rows
    assert read_rows(path) == [["ISIN"], ["INE1", None, 12.5, "Large Cap"]]


def test_t5_turnover_uses_price_basis_known_at_rebalance_and_selected_shares(tmp_path, monkeypatch):
    monkeypatch.setattr(sg, "LARGE", 1)
    days = pd.to_datetime(["2014-06-30", "2014-07-01", "2014-12-31"]).tz_localize("Asia/Kolkata")
    for isin, close, volume, factor, archive, exchange, nse, bse in [
        # Price-only repair. June's turnover was 100, July/December are ranked after the repair at 500.
        ("INPRICE", 50., 10., 5., None, "NSE", 10, 999),
        # Ordinary reciprocal share action plus archive conversion. Both bases give 200.
        ("INSPLIT", 10., 20., .25, .5, "BSE", 999, 10),
    ]:
        pd.DataFrame({
            "date": days, "isin": isin, "close": close, "volume": volume,
            "history_price_factor": factor, "archive_factor": float("nan") if archive is None else archive,
            "exchange": exchange,
            "volume_nse": nse, "volume_bse": bse, "identity": "confirmed", "identity_isin": None,
            "bad_price": False, "superseded_by": None,
        }).to_parquet(tmp_path / f"{isin}.parquet")
    periods = sg.build_periods(sg.load_daily(tmp_path), None, date(2015, 2, 1))
    before = periods[periods.effective_from == date(2014, 8, 1)].set_index("isin")
    after = periods[periods.effective_from == date(2015, 2, 1)].set_index("isin")
    assert before.value.to_dict() == {"INSPLIT": 200., "INPRICE": 100.}
    assert after.value.to_dict() == {"INSPLIT": 200., "INPRICE": 500.}
    assert before.loc["INSPLIT", "group"] == after.loc["INPRICE", "group"] == "large"


def test_dated_turnover_rank_and_amfi_carry_to_successor_without_lookahead(tmp_path, monkeypatch):
    monkeypatch.setattr(sg, "LARGE", 1)
    # The predecessor also has its own file. One of its bars is a superseded copy.
    samples = [
        ("INNEW", "2017-12-27", 100, "old_isin", "INOLD", None, False),
        ("INOLD", "2017-12-27", 100, "confirmed", None, "INNEW", False),
        ("INOLD", "2017-12-28", 60, "confirmed", None, None, False),
        ("INPEER", "2017-12-27", 120, "confirmed", None, None, False),
        ("INNEW", "2017-12-29", 900, "mismatch", "INOTHER", None, False),
        ("INOTHER", "2017-12-30", 800, "confirmed", None, None, True),
        ("INNEW", "2018-01-02", 900, "confirmed", None, None, False),
    ]
    bars = pd.DataFrame(samples, columns=["isin", "date", "close", "identity", "identity_isin",
                                          "superseded_by", "bad_price"])
    bars["date"] = pd.to_datetime(bars.date).dt.tz_localize("Asia/Kolkata")
    bars = bars.assign(volume=1, exchange="NSE", volume_nse=1, volume_bse=0,
                       history_price_factor=1., archive_factor=1.)
    for isin, frame in bars.groupby("isin"):
        frame.to_parquet(tmp_path / f"{isin}.parquet")

    daily = sg.load_daily(tmp_path)
    end = date(2017, 12, 31)
    book = pd.DataFrame({"isin": ["INOLD"], "group": ["small"], "value": [7.], "window_end": [end]})
    first = date(2018, 2, 1)
    for amfi, expected in [(None, ("large", "traded_value", 160 / 3)), (book, ("small", "amfi", 7.))]:
        full = sg.build_periods(daily, amfi, date(2018, 8, 1))
        current = full[full.effective_from == first].set_index("isin")
        for isin in ("INNEW", "INOLD"):
            row = current.loc[isin]
            assert (row.group, row.source, row.value) == expected
            assert (row.rank_isin, row["rank"]) == ("INOLD", 1)
        assert current.loc["INPEER", "rank"] == 2
        assert current.index.is_unique and set(current.index) == {"INNEW", "INOLD", "INPEER"}
        next_period = full[full.effective_from == date(2018, 8, 1)].set_index("isin")
        assert next_period.loc["INNEW", "rank_isin"] == "INNEW"
        truncated = sg.build_periods(daily[daily.date.dt.date <= end], amfi, first)
        pd.testing.assert_frame_equal(current.drop(columns="effective_to").sort_index(),
                                      truncated.set_index("isin").drop(columns="effective_to").sort_index())


def test_identity_evidence_in_publication_month_only_changes_lookup():
    dates = pd.to_datetime(["2017-12-27", "2017-12-28", "2018-01-31", "2018-02-02"]).tz_localize("Asia/Kolkata")
    daily = pd.DataFrame({"date": dates, "isin": ["FILE"] * 4,
                          "dated_isin": ["OLD1", "FILE", "OLD2", "FUTURE"], "traded": [12., 14., 1e6, 2e6]})
    end = date(2017, 12, 31)
    amfi = pd.DataFrame({"isin": ["OLD2", "FUTURE"], "group": ["mid", "large"],
                         "value": [5., 9.], "window_end": [end, end]})
    first = date(2018, 2, 1)
    proxy = sg.build_periods(daily, None, first).set_index("isin")
    assert proxy.value.to_dict() == {"OLD1": 6., "FILE": 7.}
    for panel in (daily, daily.iloc[:3]):
        row = sg.build_periods(panel, amfi, first).set_index("isin").loc["FILE"]
        assert (row.rank_isin, row.group, row.source, row.value) == ("OLD2", "mid", "amfi", 5.)
    # Moving the first dated evidence beyond the effective date cannot backfill the earlier period.
    later = daily.copy()
    later.loc[2, "date"] = dates[3]
    row = sg.build_periods(later, amfi, first).set_index("isin").loc["FILE"]
    assert (row.rank_isin, row.source, row.value) == ("FILE", "traded_value", 7.)
