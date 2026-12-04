from datetime import date
from unittest.mock import Mock, call, create_autospec

import pandas as pd
import pytest
from kiteconnect import KiteConnect
from kiteconnect.exceptions import DataException

from src.data import instruments, kite_client


@pytest.fixture
def instrument_rows():
    return {
        "NSE": [
            {
                "exchange": "NSE",
                "tradingsymbol": "RELIANCE",
                "instrument_token": 738561,
                "expiry": "",
            },
            {
                "exchange": "NSE",
                "tradingsymbol": "NIFTY 50",
                "instrument_token": 256265,
                "expiry": "",
            },
        ],
        "BSE": [
            {
                "exchange": "BSE",
                "tradingsymbol": "RELIANCE",
                "instrument_token": 128083204,
                "expiry": "",
            },
            {
                "exchange": "BSE",
                "tradingsymbol": "FIXTURE-DEBT",
                "instrument_token": 101,
                "expiry": date(2030, 6, 1),
            },
        ],
    }


@pytest.fixture
def mock_kite(monkeypatch, instrument_rows):
    kite = create_autospec(KiteConnect, instance=True)
    kite.instruments.side_effect = instrument_rows.__getitem__
    monkeypatch.setattr(kite_client, "get_client", Mock(return_value=kite))
    return kite


@pytest.fixture
def snapshot_path(monkeypatch, tmp_path):
    path = tmp_path / "data" / "raw" / "instruments.parquet"
    monkeypatch.setattr(instruments, "INSTRUMENTS_PATH", path)
    monkeypatch.setattr(instruments, "kolkata_date", lambda: date(2026, 11, 26))
    return path


def test_cli_writes_both_exchanges_and_lookup_uses_parquet(mock_kite, snapshot_path, capsys):
    assert instruments.main() == 0

    master = pd.read_parquet(snapshot_path)
    archive = snapshot_path.with_name("instruments_2026-11-26.parquet")
    assert archive.read_bytes() == snapshot_path.read_bytes()
    assert master["exchange"].value_counts().to_dict() == {"NSE": 2, "BSE": 2}
    assert master["expiry"].isna().sum() == 3
    debt_expiry = master.loc[master["tradingsymbol"] == "FIXTURE-DEBT", "expiry"].iat[0]
    assert debt_expiry.date() == date(2030, 6, 1)
    assert capsys.readouterr() == (f"Saved 4 instruments to {snapshot_path}.\n", "")

    token = instruments.lookup_instrument_token("NSE:RELIANCE", snapshot_path)
    assert token == 738561
    assert type(token) is int
    assert instruments.lookup_instrument_token("BSE:RELIANCE", snapshot_path) == 128083204
    assert instruments.lookup_instrument_token("NSE:NIFTY 50", snapshot_path) == 256265
    with pytest.raises(KeyError, match="BSE:NIFTY 50"):
        instruments.lookup_instrument_token("BSE:NIFTY 50", snapshot_path)

    kite_client.get_client.assert_called_once_with()
    assert mock_kite.instruments.call_args_list == [call("NSE"), call("BSE")]


@pytest.mark.parametrize("qualified_symbol", ["RELIANCE", "NSE:", ":RELIANCE", "NSE:RELIANCE:EQ"])
def test_lookup_rejects_malformed_symbols(qualified_symbol, snapshot_path):
    with pytest.raises(ValueError, match="EXCHANGE:SYMBOL"):
        instruments.lookup_instrument_token(qualified_symbol, snapshot_path)


def test_failed_refresh_keeps_snapshot_and_hides_api_response(
    mock_kite, instrument_rows, snapshot_path, capsys
):
    instruments.download_instruments(snapshot_path)
    previous_snapshot = snapshot_path.read_bytes()
    archive = snapshot_path.with_name("instruments_2026-11-26.parquet")
    mock_kite.instruments.side_effect = [
        instrument_rows["NSE"],
        DataException("Raw API response"),
    ]

    assert instruments.main() == 1

    assert snapshot_path.read_bytes() == previous_snapshot
    assert archive.read_bytes() == previous_snapshot
    assert capsys.readouterr() == ("", "Could not download the BSE instrument list.\n")


def test_refresh_next_day_keeps_previous_dated_copy(
    mock_kite, instrument_rows, snapshot_path, monkeypatch
):
    instruments.download_instruments(snapshot_path)
    first_snapshot = snapshot_path.read_bytes()
    monkeypatch.setattr(instruments, "kolkata_date", lambda: date(2026, 11, 27))
    instrument_rows["NSE"][0]["instrument_token"] = 123

    instruments.download_instruments(snapshot_path)

    assert snapshot_path.with_name("instruments_2026-11-26.parquet").read_bytes() == first_snapshot
    assert snapshot_path.with_name("instruments_2026-11-27.parquet").read_bytes() == snapshot_path.read_bytes()
    assert instruments.lookup_instrument_token("NSE:RELIANCE", snapshot_path) == 123
