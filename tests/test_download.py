import csv
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pandas as pd
import pytest
from kiteconnect import KiteConnect
from kiteconnect.exceptions import DataException, TokenException

from src.data import download
from src.data.instruments import lookup_instrument_token


@pytest.fixture
def local(tmp_path, monkeypatch):
    client = create_autospec(KiteConnect, instance=True)
    client.historical_data.return_value = []
    get_client = Mock(return_value=client)
    monkeypatch.setattr(download.kite_client, "get_client", get_client)
    monkeypatch.setattr(download, "DATA_DIR", tmp_path)
    through = Mock(return_value=date(2026, 11, 26))
    monkeypatch.setattr(download, "_last_closed_date", through)

    now = 0.0

    def sleep(seconds):
        nonlocal now
        now += seconds

    clock = SimpleNamespace(monotonic=lambda: now, sleep=Mock(side_effect=sleep))
    monkeypatch.setattr(download, "time", clock)
    symbols = {
        "NSE:RELIANCE": 738561, "BSE:REL-BSE": 128083204,
        "NSE:NIFTY 50": 256265, "BSE:ONLY": 333,
        **{f"NSE:STOCK{i}": i for i in range(25)},
    }
    master = tmp_path / "instruments.parquet"
    pd.DataFrame([
        {"exchange": name.split(":")[0], "tradingsymbol": name.split(":")[1],
         "instrument_token": token}
        for name, token in symbols.items()
    ]).to_parquet(master, index=False)
    lookup = Mock(side_effect=lambda name: lookup_instrument_token(name, master))
    monkeypatch.setattr(download, "lookup_instrument_token", lookup)
    securities = tmp_path / "processed" / "securities.parquet"
    securities.parent.mkdir()
    pd.DataFrame([
        {"isin": "INE001010001", "chosen_exchange": "NSE", "chosen_symbol": "RELIANCE",
         "chosen_token": 738561, "bse_symbol": "REL-BSE", "bse_token": 128083204},
        {"isin": "INE002010001", "chosen_exchange": "BSE", "chosen_symbol": "ONLY",
         "chosen_token": 333, "bse_symbol": "ONLY", "bse_token": 333},
    ]).to_parquet(securities, index=False)

    return SimpleNamespace(path=tmp_path, client=client, get_client=get_client,
                           through=through, lookup=lookup, clock=clock)


def candle(timestamp, *, close=10.0, volume=0):
    return {"date": timestamp, "open": 10.0, "high": 12.0, "low": 9.0,
            "close": close, "volume": volume}


def requests(local):
    return [call.args for call in local.client.historical_data.call_args_list]


def read_coverage(local):
    return pd.read_parquet(local.path / "processed" / "coverage.parquet")


def read_log(local):
    with (local.path / "raw" / "download_log.csv").open(newline="") as file:
        return list(csv.DictReader(file))


@pytest.mark.parametrize(("minute", "expected_day"), [(29, 25), (30, 26)])
def test_download_range_excludes_an_open_session(monkeypatch, minute, expected_day):
    now = Mock(return_value=datetime(2026, 11, 26, 15, minute, tzinfo=download.KOLKATA))
    monkeypatch.setattr(download, "datetime", SimpleNamespace(now=now))
    assert download._last_closed_date() == date(2026, 11, expected_day)
    now.assert_called_once_with(download.KOLKATA)


@pytest.mark.parametrize(("interval", "start", "days"), [
    ("day", date(2011, 1, 1), 2000),
    ("60minute", date(2015, 1, 1), 400),
])
def test_chunk_boundaries_and_rate_limit_across_instruments(local, interval, start, days):
    end = start + timedelta(days=days)
    last = end - timedelta(days=1)
    local.through.return_value = end
    starts = []

    def record_request(*args):
        starts.append(local.clock.monotonic())
        return []

    local.client.historical_data.side_effect = record_request
    assert download.main(["--interval", interval, "--symbols", "NSE:STOCK0", "NSE:NIFTY 50"]) == 0
    assert requests(local) == [
        (token, first, last_time, interval)
        for token in [0, 256265]
        for first, last_time in [
            (f"{start} 00:00:00", f"{last} 23:59:59"),
            (f"{end} 00:00:00", f"{end} 23:59:59"),
        ]
    ]
    assert starts == pytest.approx([0, 1 / 3, 2 / 3, 1])


def test_bulk_daily_selection_and_hourly_chosen_listing(local):
    assert download.main(["--interval", "day", "--all", "--symbols", "NSE:NIFTY 50",
                          "NSE:RELIANCE", "BSE:REL-BSE"]) == 0
    assert list(dict.fromkeys(call[0] for call in requests(local))) == [
        738561, 128083204, 333, 256265,
    ]
    local.lookup.assert_any_call("NSE:NIFTY 50")
    local.lookup.assert_any_call("NSE:RELIANCE")
    local.lookup.assert_any_call("BSE:REL-BSE")
    local.client.historical_data.reset_mock()
    assert download.main(["--interval", "60minute", "--symbols", "BSE:REL-BSE", "BSE:ONLY"]) == 0
    assert {call[0] for call in requests(local)} == {738561, 333}


@pytest.mark.parametrize("args", [
    ["--interval", "day"],
    ["--repair-daily-dates", "--dry-run"],
    ["--repair-daily-dates", "--interval", "60minute"],
    ["--interval", "60minute", "--all", "--symbols", "NSE:RELIANCE"],
    ["--interval", "day", "--all", "--limit", "0"],
    ["--interval", "day", "--all", "--max-error-rate", "1.01"],
    ["--interval", "day", "--all", "--max-error-rate", "nan"],
])
def test_cli_rejects_invalid_scope_or_limits(local, args):
    with pytest.raises(SystemExit, match="2"):
        download.main(args)
    local.get_client.assert_not_called()


def test_dry_run_reports_limited_pending_instruments_and_writes_nothing(local, capsys):
    local.through.return_value = date(2011, 1, 1)
    assert download.main(["--interval", "day", "--all", "--limit", "2", "--dry-run"]) == 0
    assert "2 of 3 instruments, 2 requests, estimated 0.7 seconds" in capsys.readouterr().out
    local.get_client.assert_not_called()
    assert not (local.path / "raw").exists()
    assert sorted(path.name for path in (local.path / "processed").iterdir()) == [
        "securities.parquet"
    ]


def test_candles_coverage_log_and_next_day_resume(local, monkeypatch, capsys):
    monkeypatch.setitem(download.START_DATES, "60minute", date(2026, 11, 1))
    local.client.historical_data.side_effect = [
        [
            candle("2026-11-26T15:15:00+05:30", volume=5),
            candle("2026-11-26T03:45:00Z", volume=10),
            {**candle("2026-11-26T09:15:00+05:30", close=11.0, volume=12), "oi": 0},
        ],
        [],
    ]
    args = ["--interval", "60minute", "--symbols", "NSE:RELIANCE", "NSE:NIFTY 50"]
    assert download.main(args) == 0
    path = local.path / "raw" / "60minute" / "NSE_RELIANCE.parquet"
    candles = pd.read_parquet(path)
    assert list(candles.columns) == download.CANDLE_COLUMNS + ["oi"]
    assert str(candles.date.dt.tz) == "Asia/Kolkata"
    assert candles.date.dt.strftime("%H:%M").tolist() == ["09:15", "15:15"]
    assert candles.volume.tolist() == [12, 5]
    assert candles.close.tolist() == [11, 10]
    coverage = read_coverage(local).set_index("symbol")
    row = coverage.loc["RELIANCE"]
    assert (row.token, row.exchange, row["isin"], row.interval, row.status, row.n_candles) == (
        738561, "NSE", "INE001010001", "60minute", "ok", 2,
    )
    assert (row.first_date, row.last_date) == tuple(candles.date)
    assert str(coverage.last_checked.dt.tz) == "Asia/Kolkata"
    index = coverage.loc["NIFTY 50"]
    assert index.status == "no_data"
    assert index.n_candles == 0
    assert pd.isna(index["isin"]) and pd.isna(index.first_date) and pd.isna(index.last_date)
    assert not (path.parent / "NSE_NIFTY 50.parquet").exists()
    log = read_log(local)
    assert [(row["instrument"], row["status"], row["rows"]) for row in log] == [
        ("NSE:RELIANCE", "ok", "3"), ("NSE:NIFTY 50", "no_data", "0"),
    ]
    assert log[0]["range"] == "2026-11-01/2026-11-26"
    assert log[0]["time"].endswith("+05:30")

    local.get_client.reset_mock()
    local.client.historical_data.reset_mock()
    assert download.main([*args, "--dry-run"]) == 0
    assert "1 of 2 instruments, 1 requests" in capsys.readouterr().out
    local.get_client.assert_not_called()
    assert read_log(local) == log
    local.client.historical_data.side_effect = None
    local.client.historical_data.return_value = candles.to_dict("records")
    assert download.main(args) == 0
    assert requests(local) == [
        (738561, "2026-11-19 00:00:00", "2026-11-26 23:59:59", "60minute")
    ]
    pd.testing.assert_frame_equal(pd.read_parquet(path), candles)

    local.through.return_value += timedelta(days=1)
    local.client.historical_data.reset_mock()
    local.client.historical_data.side_effect = [
        [candle("2026-11-27T09:15:00+05:30")],
        [candle("2026-11-27T09:15:00+05:30", volume=30)],
    ]
    assert download.main(args) == 0
    assert requests(local) == [
        (256265, "2026-11-27 00:00:00", "2026-11-27 23:59:59", "60minute"),
        (738561, "2026-11-20 00:00:00", "2026-11-27 23:59:59", "60minute"),
    ]
    assert pd.read_parquet(path).volume.tolist() == [12, 5, 30]
    assert read_coverage(local).set_index("symbol").loc["NIFTY 50", "status"] == "ok"
    assert read_log(local)[:2] == log


def test_daily_recheck_recovers_a_candle_published_one_day_late(local, monkeypatch):
    monkeypatch.setitem(download.START_DATES, "day", date(2026, 11, 1))
    args = ["--interval", "day", "--symbols", "BSE:ONLY"]
    original = candle("2026-11-23T00:00:00+05:30", volume=100)
    late = candle("2026-11-25T00:00:00+05:30", volume=50)
    local.through.return_value = date(2026, 11, 25)
    local.client.historical_data.return_value = [original]
    assert download.main(args) == 0
    assert read_coverage(local).iloc[0].next_date == date(2026, 11, 26)

    local.through.return_value = date(2026, 11, 26)
    local.client.historical_data.reset_mock()
    local.client.historical_data.return_value = [{**original, "volume": 120}, late]
    assert download.main(args) == 0
    assert requests(local) == [(333, "2026-11-19 00:00:00", "2026-11-26 23:59:59", "day")]
    candles = pd.read_parquet(local.path / "raw" / "day" / "BSE_ONLY.parquet")
    assert candles.date.dt.date.tolist() == [date(2026, 11, 23), date(2026, 11, 25)]
    assert candles.volume.tolist() == [120, 50]
    row = read_coverage(local).iloc[0]
    assert (row.n_candles, row.last_date, row.next_date) == (
        2, candles.date.iat[-1], date(2026, 11, 27),
    )


def test_daily_download_uses_kolkata_date_midnight_preference_and_response_order(local):
    local.through.return_value = date(2011, 1, 5)
    local.client.historical_data.return_value = [
        candle("2011-01-02T21:00:00Z", volume=30),  # January 3 in Kolkata
        candle("2011-01-03T18:30:00Z", close=11, volume=40),  # January 4 midnight
        candle("2011-01-04T08:58:36+05:30", volume=41),
        candle("2011-01-05T10:00:00+05:30", volume=50),
        candle("2011-01-05T08:58:36+05:30", volume=51),
    ]
    args = ["--interval", "day", "--symbols", "BSE:ONLY"]
    assert download.main(args) == 0
    path = local.path / "raw" / "day" / "BSE_ONLY.parquet"
    days = pd.date_range("2011-01-03", periods=3, tz="Asia/Kolkata").tolist()
    candles = pd.read_parquet(path)
    assert str(candles.date.dt.tz) == "Asia/Kolkata"
    assert candles.date.tolist() == days
    assert candles.volume.tolist() == [30, 40, 51]
    assert candles.close.tolist() == [10., 11., 10.]

    # A newer daily response revises the stored row even when its stamp has moved.
    local.client.historical_data.return_value = [candle("2011-01-03T08:58:36+05:30", volume=31)]
    assert download.main(args) == 0
    revised = pd.read_parquet(path)
    assert revised.date.tolist() == days
    assert revised.volume.tolist() == [31, 40, 51]
    assert read_coverage(local).iloc[0].n_candles == 3


def test_offline_repair_logs_each_file_and_recovers_coverage_on_retry(local, monkeypatch, capsys):
    local.through.return_value = date(2011, 1, 4)
    local.client.historical_data.return_value = [candle("2011-01-03T00:00:00+05:30")]
    assert download.main(["--interval", "day", "--symbols", "BSE:ONLY"]) == 0
    local.get_client.reset_mock()
    local.lookup.reset_mock()

    directory = local.path / "raw" / "day"
    path = directory / "BSE_ONLY.parquet"
    legacy = pd.DataFrame([
        {**candle(stamp, volume=volume), "oi": volume + 1}
        for stamp, volume in [
            ("2011-01-03T00:00:00+05:30", 30), ("2011-01-03T08:58:36+05:30", 31),
            ("2011-01-04T10:00:00+05:30", 40), ("2011-01-04T08:58:36+05:30", 41),
        ]
    ])
    legacy["date"] = pd.to_datetime(legacy["date"], utc=True).dt.tz_convert(download.KOLKATA)
    legacy.to_parquet(path, index=False)
    before = read_coverage(local)
    before.loc[0, "n_candles"] = len(legacy)
    before.loc[0, "last_date"] = legacy.date.max()
    before.to_parquet(local.path / "processed" / "coverage.parquet", index=False)
    orphan = directory / "NSE_NO_COVERAGE.parquet"
    legacy.iloc[[-1]].to_parquet(orphan, index=False)
    hourly = local.path / "raw" / "60minute" / path.name
    hourly.parent.mkdir()
    legacy.to_parquet(hourly, index=False)
    hourly_bytes = hourly.read_bytes()

    with monkeypatch.context() as patch:
        patch.setattr(download, "_save_coverage", Mock(side_effect=KeyboardInterrupt))
        assert download.main(["--repair-daily-dates"]) == 130
    output = capsys.readouterr().out
    assert f"{path.name}: 2 rows removed" in output
    assert f"{orphan.name}: 0 rows removed" in output
    assert download.main(["--repair-daily-dates"]) == 0
    repaired = pd.read_parquet(path)
    dates = pd.date_range("2011-01-03", periods=2, tz="Asia/Kolkata").tolist()
    assert repaired.date.tolist() == dates
    assert repaired.volume.tolist() == [30, 41]
    assert repaired.oi.tolist() == [31, 42]
    assert pd.read_parquet(orphan).date.tolist() == dates[1:]
    after = read_coverage(local)
    fields = ["n_candles", "first_date", "last_date"]
    assert tuple(after.iloc[0][fields]) == (2, *dates)
    pd.testing.assert_frame_equal(before.drop(columns=fields), after.drop(columns=fields))
    assert hourly.read_bytes() == hourly_bytes
    save = Mock(wraps=download._save_parquet)
    monkeypatch.setattr(download, "_save_parquet", save)
    assert download.main(["--repair-daily-dates"]) == 0
    save.assert_not_called()
    local.get_client.assert_not_called()
    local.lookup.assert_not_called()


@pytest.mark.parametrize(("failure", "exit_code", "log_status"), [
    (KeyboardInterrupt(), 130, None),
    (TokenException("sensitive SDK error"), 1, "expired"),
])
def test_mid_instrument_stop_saves_progress_and_resumes(local, failure, exit_code, log_status, capsys):
    local.through.return_value = date(2011, 1, 1) + timedelta(days=2000)
    last_date = local.through.return_value
    first_candle = candle("2011-01-01T00:00:00+05:30")
    local.client.historical_data.side_effect = [[first_candle], failure]
    args = ["--interval", "day", "--symbols", "NSE:NIFTY 50", "BSE:ONLY"]
    assert download.main(args) == exit_code
    assert len(requests(local)) == 2
    coverage = read_coverage(local).iloc[0]
    assert coverage.n_candles == 1
    assert coverage.next_date == last_date
    assert coverage.status == ("error" if log_status else "ok")
    messages = capsys.readouterr().err
    assert "sensitive SDK error" not in messages
    assert ("Log in again" if log_status else "Rerun to resume") in messages
    assert [row["status"] for row in read_log(local)] == ["ok"] + ([log_status] if log_status else [])

    local.client.historical_data.reset_mock()
    local.client.historical_data.side_effect = None
    assert download.main(args) == 0
    assert [call for call in requests(local) if call[0] == 256265] == [
        (256265, "2011-01-02 00:00:00", f"{last_date} 23:59:59", "day"),
    ]
    assert (local.path / "raw" / "day" / "NSE_NIFTY 50.parquet").exists()


def test_interruption_between_candle_and_checkpoint_write_is_idempotent(local, monkeypatch):
    local.through.return_value = date(2011, 1, 1)
    local.client.historical_data.return_value = [candle("2011-01-01T00:00:00+05:30")]
    args = ["--interval", "day", "--symbols", "NSE:NIFTY 50"]
    with monkeypatch.context() as patch:
        patch.setattr(download, "_save_coverage", Mock(side_effect=KeyboardInterrupt))
        assert download.main(args) == 130
    assert download.main(args) == 0
    assert read_coverage(local).iloc[0].n_candles == 1
    assert len(requests(local)) == 2
    assert len(read_log(local)) == 2


def test_limit_skips_current_instruments_and_advances_past_a_failure(local):
    local.through.return_value = date(2011, 1, 1)
    local.client.historical_data.side_effect = [DataException("private details"), [], [], []]
    args = ["--interval", "day", "--all", "--limit", "1"]
    assert download.main(args) == 1
    assert download.main(args) == 0
    assert download.main(args) == 0
    assert download.main(args) == 0
    assert download.main(args) == 0
    assert [call[0] for call in requests(local)] == [738561, 128083204, 333, 738561]
    assert local.get_client.call_count == 4
    assert len(read_coverage(local)) == 3


@pytest.mark.parametrize(("threshold", "expected_attempts"), [("0.049", 20), ("0.05", 25)])
def test_error_limit_uses_attempted_instruments_and_strict_threshold(
    local, capsys, threshold, expected_attempts,
):
    local.through.return_value = date(2011, 1, 1) + timedelta(days=2000)
    # The first instrument fails on its second request. Each remaining instrument succeeds.
    local.client.historical_data.side_effect = [[], DataException("private SDK response")] + [[]] * 48
    symbols = [f"NSE:STOCK{i}" for i in range(25)]
    args = ["--interval", "day", "--max-error-rate", threshold, "--symbols", *symbols]
    assert download.main(args) == 1
    assert len(requests(local)) == 2 * expected_attempts
    assert len(read_coverage(local)) == expected_attempts
    messages = capsys.readouterr().err
    assert "private SDK response" not in messages
    assert ("error rate exceeded" in messages) == (expected_attempts == 20)
    if expected_attempts == 20:
        assert "1 of 20 instruments failed" in messages


def test_duplicate_audit_preserves_original_times_and_logs_final_winner(local):
    import json
    local.through.return_value = date(2011, 1, 2)
    args = ["--interval", "day", "--symbols", "BSE:ONLY"]
    local.client.historical_data.return_value = [candle("2011-01-02T00:00:00+05:30", volume=2)]
    assert download.main(args) == 0
    local.client.historical_data.return_value = [
        candle("2011-01-02T00:00:00+05:30", volume=8), candle("2011-01-02T09:15:00+05:30", volume=3)]
    for _ in range(2):
        assert download.main(args) == 0
    with (local.path / "raw/dropped_duplicates.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    # Run 2 logs the revised stored row (vol 2) and the 09:15 copy (vol 3). Run 3 re-downloads the stored
    # vol-8 row unchanged: that identical copy is not logged; the 09:15 copy is logged again.
    assert len(rows) == 3
    assert {json.loads(r["dropped"])["volume"] for r in rows[:2]} == {2, 3}
    assert json.loads(rows[2]["dropped"])["volume"] == 3
    assert all(json.loads(r["kept"])["volume"] == 8 for r in rows)
    assert any("09:15" in json.loads(r["dropped"])["date"] for r in rows)
    assert all(r["file"].endswith("/day/BSE_ONLY.parquet") for r in rows)
