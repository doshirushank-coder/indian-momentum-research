from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest
import requests

from src.config import RESEARCH_CUTOFF
from src.data import bhavcopy

FIXTURES = Path(__file__).parent / "fixtures"
CM = date(2023, 7, 12)
UDIFF = date(2024, 7, 8)
EARLY = date(2011, 1, 3)
FIRST_ISIN = date(2011, 7, 1)
HDFC = "INE001A01036"
HDFC_OLD = "INE001A01028"
RENAMED = "INE003A01019"
ACTIVE = "INE002A01018"
REUSED = "INE009A01021"


def archive_bytes(fixture, *, replace_date=None):
    archive = BytesIO()
    content = (FIXTURES / fixture).read_bytes()
    if replace_date is not None:
        old, new = replace_date
        content = content.replace(old.encode(), new.encode())
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("bhavcopy.csv", content)
    return archive.getvalue()


def cache(directory, day, fixture, **kwargs):
    target = directory / bhavcopy.archive_url(day).rsplit("/", 1)[-1]
    target.write_bytes(archive_bytes(fixture, **kwargs))


@pytest.mark.parametrize(("day", "fixture", "expected"), [
    (CM, "nse_bhavcopy_cm.csv", [
        ("HDFC", "EQ", HDFC, 2724.30, 42367376, "bhav_nse"),
        ("HDFC", "BE", HDFC, 2725, 10, "bhav_nse"),
        ("ACTIVE", "EQ", ACTIVE, 12, 50, "bhav_nse"),
        ("OLDCO", "SM", RENAMED, 24, 200, "bhav_nse_sme"),
    ]),
    (UDIFF, "nse_bhavcopy_udiff.csv", [
        ("HDFC", "EQ", REUSED, 125, 100, "bhav_nse"),
        ("NEWNAME", "BZ", RENAMED, 26, 450, "bhav_nse"),
        ("ACTIVE", "ST", ACTIVE, 13, 300, "bhav_nse_sme"),
    ]),
    (EARLY, "nse_bhavcopy_cm_no_isin.csv", [
        ("HDFC", "EQ", "", 11, 100, "bhav_nse"),
        ("UNMAPPED", "BE", "", 24, 200, "bhav_nse"),
    ]),
])
def test_parse_formats(day, fixture, expected):
    frame = bhavcopy.parse_archive(BytesIO(archive_bytes(fixture)), day)
    assert list(frame.columns) == bhavcopy.CANDLE_COLUMNS
    assert frame["date"].eq(pd.Timestamp(day, tz="Asia/Kolkata")).all()
    assert str(frame["date"].dt.tz) == "Asia/Kolkata"
    assert frame["volume"].dtype == "int64"
    columns = ["symbol", "series", "isin", "close", "volume", "source"]
    assert list(frame[columns].itertuples(index=False, name=None)) == expected
    assert frame["high"].ge(frame["open"]).all()
    assert frame["low"].le(frame["open"]).all()


def test_archive_paths_and_wrong_day():
    assert bhavcopy.archive_url(UDIFF - timedelta(days=3)).endswith(
        "/content/historical/EQUITIES/2024/JUL/cm05JUL2024bhav.csv.zip"
    )
    assert bhavcopy.archive_url(UDIFF).endswith(
        "/content/cm/BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip"
    )
    with pytest.raises(ValueError, match="Trading date"):
        bhavcopy.parse_archive(BytesIO(archive_bytes("nse_bhavcopy_cm.csv")), CM + timedelta(days=1))


def test_cm_accepts_two_digit_year_dates():
    # NSE's 2020-07-13 file writes its date as 13-Jul-20.
    short = archive_bytes("nse_bhavcopy_cm.csv", replace_date=("12-JUL-2023", "12-Jul-23"))
    assert not bhavcopy.parse_archive(BytesIO(short), CM).empty
    wrong = archive_bytes("nse_bhavcopy_cm.csv", replace_date=("12-JUL-2023", "12-Jul-22"))
    with pytest.raises(ValueError, match="Trading date"):
        bhavcopy.parse_archive(BytesIO(wrong), CM)


def test_build_filters_current_isins_and_reports_history(tmp_path):
    output = tmp_path / "day"
    securities = tmp_path / "securities.parquet"
    report = tmp_path / "results" / "bhavcopy_by_year.csv"
    mapping = tmp_path / "isin_map.csv"
    mapping.write_text(
        "symbol,series,start_date,end_date,isin\n"
        f"HDFC,EQ,2011-01-01,2011-01-10,{HDFC}\n"
        f"HDFC,EQ,2024-07-08,2024-08-10,{REUSED}\n"
        f"UNMAPPED,BE,2011-01-04,2011-01-10,{REUSED}\n"
    )
    cache(tmp_path, EARLY, "nse_bhavcopy_cm_no_isin.csv")
    cache(tmp_path, CM, "nse_bhavcopy_cm.csv")
    cache(tmp_path, UDIFF, "nse_bhavcopy_udiff.csv")
    pd.DataFrame({"isin": [ACTIVE]}).to_parquet(securities)

    assert bhavcopy.build_daily(tmp_path, output, report, securities) == (3, 4)
    assert pd.read_csv(report, index_col="year").loc[2011, "unresolved_rows"] == 2
    assert bhavcopy.build_daily(tmp_path, output, report, securities, mapping) == (3, 5)
    assert not (output / f"{ACTIVE}.parquet").exists()
    assert (output / f"{REUSED}.parquet").exists()
    hdfc = pd.read_parquet(output / f"{HDFC}.parquet")
    assert hdfc["date"].dt.date.tolist() == [EARLY, CM]
    assert hdfc["close"].tolist() == [11, 2724.30]
    assert hdfc["series"].tolist() == ["EQ", "EQ"]
    assert str(hdfc["date"].dt.tz) == "Asia/Kolkata"
    renamed = pd.read_parquet(output / f"{RENAMED}.parquet")
    assert renamed["symbol"].tolist() == ["OLDCO", "NEWNAME"]
    assert renamed["source"].tolist() == ["bhav_nse_sme", "bhav_nse"]

    annual = pd.read_csv(report, index_col="year")
    assert annual.loc[[2011, 2023, 2024], "recovered_isins"].tolist() == [1, 2, 2]
    assert annual.loc[2011, "unresolved_rows"] == 1
    assert annual.loc[2023, "archived_sessions"] == 1

    pd.DataFrame({"isin": [ACTIVE, REUSED]}).to_parquet(securities)
    assert bhavcopy.build_daily(tmp_path, output, report, securities, mapping) == (2, 4)
    assert not (output / f"{REUSED}.parquet").exists()
    assert (output / f"{HDFC}.parquet").exists()
    assert (output / f"{RENAMED}.parquet").exists()
    annual = pd.read_csv(report, index_col="year")
    assert annual.loc[2023, "classification_session"] == UDIFF.isoformat()
    assert annual.loc[[2011, 2023, 2024], "likely_isin_change_isins"].tolist() == [1, 1, 0]
    assert annual.loc[[2011, 2023, 2024], "likely_delisted_or_merged_isins"].tolist() == [0, 1, 1]


def test_infers_only_before_first_isin_session_and_respects_override(tmp_path):
    output = tmp_path / "day"
    report = tmp_path / "bhavcopy_by_year.csv"
    securities = tmp_path / "securities.parquet"
    pd.DataFrame({"isin": [ACTIVE]}).to_parquet(securities)
    early_fixture = "nse_bhavcopy_cm_no_isin.csv"
    cache(tmp_path, EARLY, early_fixture)
    cache(tmp_path, FIRST_ISIN - timedelta(days=1), early_fixture,
          replace_date=("03-JAN-2011", "30-JUN-2011"))
    cache(tmp_path, FIRST_ISIN, "nse_bhavcopy_cm_first_isin.csv")
    cache(tmp_path, FIRST_ISIN + timedelta(days=3), early_fixture,
          replace_date=("03-JAN-2011", "04-JUL-2011"))

    assert bhavcopy.build_daily(tmp_path, output, report, securities) == (2, 4)
    hdfc = pd.read_parquet(output / f"{HDFC_OLD}.parquet")
    assert hdfc["date"].dt.date.tolist() == [EARLY, date(2011, 6, 30), FIRST_ISIN]
    assert hdfc["isin_inferred"].tolist() == [True, True, False]
    # UNMAPPED is absent from the July 1 archive. The July 4 blanks are outside H1.
    assert pd.read_csv(report, index_col="year").loc[2011, "unresolved_rows"] == 4

    mapping = tmp_path / "isin_map.csv"
    mapping.write_text(
        "symbol,series,start_date,end_date,isin\n"
        f"HDFC,EQ,2011-06-30,2011-07-01,{HDFC}\n"
    )
    assert bhavcopy.build_daily(tmp_path, output, report, securities, mapping) == (3, 4)
    overridden = pd.read_parquet(output / f"{HDFC}.parquet")
    assert overridden["date"].dt.date.tolist() == [date(2011, 6, 30)]
    assert overridden["isin_inferred"].tolist() == [False]
    hdfc = pd.read_parquet(output / f"{HDFC_OLD}.parquet")
    assert hdfc["date"].dt.date.tolist() == [EARLY, FIRST_ISIN]
    assert hdfc["isin_inferred"].tolist() == [True, False]


def test_infers_by_symbol_when_the_series_changed_before_july(tmp_path):
    output, report, securities = tmp_path / "day", tmp_path / "report.csv", tmp_path / "securities.parquet"
    pd.DataFrame({"isin": [ACTIVE]}).to_parquet(securities)
    cache(tmp_path, FIRST_ISIN - timedelta(days=1), "nse_bhavcopy_cm_no_isin_series_change.csv")
    cache(tmp_path, FIRST_ISIN, "nse_bhavcopy_cm_first_isin.csv")
    bhavcopy.build_daily(tmp_path, output, report, securities)
    # OTHERCO traded as BE on June 30 and EQ on July 1: same company, matched on symbol.
    other = pd.read_parquet(output / f"{RENAMED}.parquet")
    assert other["date"].dt.date.tolist() == [date(2011, 6, 30), FIRST_ISIN]
    assert other["isin_inferred"].tolist() == [True, False]
    assert pd.read_csv(report, index_col="year").loc[2011, "unresolved_rows"] == 1


def test_download_and_build_include_completed_session_past_cutoff(tmp_path, monkeypatch):
    completed = RESEARCH_CUTOFF + timedelta(days=1)
    monkeypatch.setattr(bhavcopy, "_last_closed_date", lambda: completed)
    planned = []

    def capture_plan(days, directory, *, retry_missing):
        assert directory == tmp_path
        assert not retry_missing
        planned.extend(days)
        return {"downloaded": 0, "cached": 0, "unavailable": 0}

    with monkeypatch.context() as mocks:
        mocks.setattr(bhavcopy, "download_archives", capture_plan)
        assert bhavcopy.main(["download", "--all", "--archive-dir", str(tmp_path)]) == 0
    assert planned[0] == bhavcopy.HISTORY_START
    assert planned[-2:] == [RESEARCH_CUTOFF, completed]

    response = requests.Response()
    response.status_code = 200
    response._content = archive_bytes(
        "nse_bhavcopy_udiff.csv", replace_date=(UDIFF.isoformat(), completed.isoformat())
    )
    calls = []

    def get(_session, url, **_kwargs):
        calls.append(url)
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    assert bhavcopy.download_archives([completed], tmp_path) == {"downloaded": 1}
    with pytest.raises(ValueError, match="outside the bhavcopy history range"):
        bhavcopy.download_archives([completed + timedelta(days=1)], tmp_path)
    assert calls == [bhavcopy.archive_url(completed)]

    output = tmp_path / "day"
    report = tmp_path / "bhavcopy_by_year.csv"
    securities = tmp_path / "securities.parquet"
    pd.DataFrame({"isin": [ACTIVE]}).to_parquet(securities)
    assert bhavcopy.build_daily(tmp_path, output, report, securities) == (2, 2)
    assert pd.read_parquet(output / f"{REUSED}.parquet")["date"].dt.date.tolist() == [completed]
    assert pd.read_csv(report, index_col="year").loc[completed.year, "archived_sessions"] == 1


def test_download_resume_and_pacing(tmp_path, monkeypatch):
    day_1, day_2, day_3 = CM, CM + timedelta(days=1), UDIFF
    now = [0.0]
    calls = []
    responses = iter([
        (200, archive_bytes("nse_bhavcopy_cm.csv")), (404, b""), (503, b""),
        (200, archive_bytes("nse_bhavcopy_udiff.csv")),
    ])

    def get(_session, url, *, timeout, allow_redirects):
        calls.append((url, now[0]))
        assert timeout == 30
        assert not allow_redirects
        status, content = next(responses)
        response = requests.Response()
        response.status_code = status
        response._content = content
        return response

    def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(bhavcopy.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(bhavcopy.time, "sleep", sleep)
    monkeypatch.setattr(requests.Session, "get", get)
    with pytest.raises(ValueError, match="503"):
        bhavcopy.download_archives([day_1, day_2, day_3], tmp_path)
    assert calls == [(bhavcopy.archive_url(day), i) for i, day in enumerate([day_1, day_2, day_3])]
    assert bhavcopy.download_archives([day_1, day_2, day_3], tmp_path) == {
        "cached": 1, "unavailable": 1, "downloaded": 1,
    }
    assert [url for url, _ in calls].count(bhavcopy.archive_url(day_3)) == 2
    assert len(calls) == 4


def test_download_does_not_cache_invalid_payload(tmp_path, monkeypatch):
    response = requests.Response()
    response.status_code = 200
    response._content = b"<html>Not a ZIP</html>"
    monkeypatch.setattr(requests.Session, "get", lambda *_args, **_kwargs: response)

    with pytest.raises(ValueError, match="not a zip file"):
        bhavcopy.download_archives([CM], tmp_path)
    assert not list(tmp_path.glob("*.zip"))
    assert not (tmp_path / bhavcopy.MISSING_FILE).exists()


def test_download_can_recheck_a_cached_404(tmp_path, monkeypatch):
    response = requests.Response()
    response.status_code = 404
    monkeypatch.setattr(requests.Session, "get", lambda *_args, **_kwargs: response)
    assert bhavcopy.download_archives([CM], tmp_path) == {"unavailable": 1}
    assert bhavcopy._unavailable_dates(tmp_path) == {CM}

    response.status_code = 200
    response._content = archive_bytes("nse_bhavcopy_cm.csv")
    assert bhavcopy.download_archives([CM], tmp_path, retry_missing=True) == {"downloaded": 1}
    assert bhavcopy._unavailable_dates(tmp_path) == set()
    assert bhavcopy.download_archives([CM], tmp_path) == {"cached": 1}


def test_sessions_table_keeps_every_resolved_isin_including_current(tmp_path):
    cache(tmp_path, FIRST_ISIN - timedelta(days=1), "nse_bhavcopy_cm_no_isin_series_change.csv")
    cache(tmp_path, FIRST_ISIN, "nse_bhavcopy_cm_first_isin.csv")
    out = tmp_path / "sessions.parquet"
    rows = bhavcopy.build_sessions(tmp_path, out)
    table = pd.read_parquet(out)
    assert rows == len(table)
    # Current and non-current ISINs both appear; the unmatched H1 symbol does not.
    assert {HDFC_OLD, RENAMED} <= set(table["isin"].astype(str))
    assert "UNMAPPED" not in set(table.symbol.astype(str))
    june = table[table.date.dt.date == date(2011, 6, 30)]
    assert june.isin_inferred.all() and set(june.series.astype(str)) == {"BE"}
