from datetime import date
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pandas as pd
import pytest

from src.data import securities


FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def references():
    payloads = {
        name: (FIXTURES / name).read_bytes()
        for name in securities.REFERENCE_URLS if name.endswith(".csv")
    }
    archive = BytesIO()
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("SCRIP/BSE_EQ_SCRIP_25112026.csv", (FIXTURES / "bse_scrip.csv").read_bytes())
    payloads["bse_scrip.zip"] = archive.getvalue()
    return payloads


@pytest.fixture
def master():
    nse_symbols = [
        "21STCENMGM-BE", "FELDVR-BZ", "VPFL-SM", "BMISL-ST", "IEML-RE1-ST",
        "JISLDVREQS", "NIFTYBEES", "LIQUIDBEES-BE", "GILT-GS", "SDL-SG", "BILL-TB",
        "GOLD-GB", "NCD-N0", "ABSLFMVBDG-MF", "ELECTCAST-W1", "OLAPP-E1",
        # A stale EQ token for a reference that is now BE must never be chosen.
        "21STCENMGM",
    ]
    rows = [("NSE", "NSE", symbol, str(i), i) for i, symbol in enumerate(nse_symbols, start=1)]
    rows.extend([
        ("NSE", "NSE", "RELIANCE", "2885", 738561),
        ("NSE", "INDICES", "NIFTY 50", "1000", 256265),
    ])
    bse_symbols = {
        "500051": "BHAGGAS", "500325": "RELIANCE-BSE", "505807": "ROLCOEN",
        "545007": "CORE4", "540526": "IRBINVIT", "543217": "MINDSPACE",
        "590103": "NIFTYBEES", "543204": "SFMP34DR", "710057": "VALIANTOCPS",
        "751159": "ZODJRD-RE1", "890242": "OLAPP", "800787": "GS06NOV67",
        "440007": "743RE-ML", "570004": "JISLDVREQS", "961915": "ABFRLW1",
        # A shared symbol with an unknown code must not match BSE RELIANCE.
        "999999": "RELIANCE",
    }
    rows.extend(("BSE", "BSE", symbol, code, int(code) * 256 + 4)
                for code, symbol in bse_symbols.items())
    frame = pd.DataFrame(rows, columns=[
        "exchange", "segment", "tradingsymbol", "exchange_token", "instrument_token",
    ])
    # All these rows, including bonds, ETFs and the index, are typed EQ by Kite.
    return frame.assign(instrument_type="EQ")


def test_build_selects_equity_by_isin_and_keeps_both_exchange_tokens(master, references):
    frame, excluded = securities.build_securities(master, references)
    assert frame["isin"].is_unique
    by_symbol = frame.set_index("chosen_symbol")
    assert set(by_symbol.index) == {
        "RELIANCE", "21STCENMGM-BE", "FELDVR-BZ", "VPFL-SM", "BMISL-ST",
        "JISLDVREQS", "CORE4", "ROLCOEN", "BHAGGAS",
    }
    reliance = by_symbol.loc["RELIANCE"]
    assert reliance["isin"] == "INE002A01018"
    assert reliance["name"] == "Reliance Industries Limited"
    assert reliance["chosen_exchange"] == "NSE"
    assert reliance["chosen_token"] == reliance["nse_token"] == 738561
    assert reliance["bse_code"] == 500325
    assert reliance["bse_token"] == 128083204
    assert reliance["bse_symbol"] == "RELIANCE-BSE"

    sme = by_symbol.loc["VPFL-SM"]
    assert sme["nse_symbol"] == "VPFL"
    assert sme["nse_series"] == "SM"
    assert pd.isna(sme["bse_token"])
    assert set(by_symbol.index[by_symbol["is_sme"]]) == {"VPFL-SM", "BMISL-ST", "CORE4"}

    bse_only = by_symbol.loc["CORE4"]
    assert bse_only["chosen_exchange"] == "BSE"
    assert bse_only["chosen_token"] == bse_only["bse_token"] == 545007 * 256 + 4
    assert pd.isna(bse_only["nse_token"])

    assert by_symbol.loc["21STCENMGM-BE", "nse_series"] == "BE"
    assert by_symbol.loc["JISLDVREQS", "bse_code"] == 570004
    assert excluded == {
        "ETFs": 3, "government securities": 2, "state development loans": 1,
        "treasury bills": 1, "sovereign gold bonds": 1, "bonds and other debt": 2,
        "mutual funds": 2, "REITs": 1, "InvITs": 1, "preference shares": 1,
        "rights entitlements": 2, "warrants": 2, "partly paid shares": 2,
        "indices and other segments": 1, "other or missing reference": 2,
    }


def test_cli_archives_original_bytes_and_can_rebuild_offline(
    master, references, tmp_path, monkeypatch, capsys
):
    instrument_path = tmp_path / "instruments.parquet"
    master.to_parquet(instrument_path, index=False)
    output_path = tmp_path / "processed" / "securities.parquet"
    reference_dir = tmp_path / "reference"
    monkeypatch.setattr(securities, "INSTRUMENTS_PATH", instrument_path)
    monkeypatch.setattr(securities, "SECURITIES_PATH", output_path)
    monkeypatch.setattr(securities, "REFERENCE_DIR", reference_dir)
    monkeypatch.setattr(securities, "kolkata_date", lambda: date(2026, 11, 26))

    by_url = {url: references[name] for name, url in securities.REFERENCE_URLS.items()}
    monkeypatch.setattr(
        securities.requests, "get", lambda url, **kwargs: Mock(content=by_url.pop(url))
    )

    assert securities.main([]) == 0
    assert not by_url
    assert "NSE: 6 | Dual-listed: 2 | BSE-only: 3 | SME: 3" in capsys.readouterr().out
    frame = pd.read_parquet(output_path)
    assert frame["chosen_token"].dtype == "Int64"
    for name, content in references.items():
        path = Path(name)
        assert (reference_dir / f"{path.stem}_2026-11-26{path.suffix}").read_bytes() == content

    assert securities.main(["--reference-date", "2026-11-26"]) == 0
    pd.testing.assert_frame_equal(pd.read_parquet(output_path), frame)

    (reference_dir / "nse_equity_2026-11-26.csv").write_bytes(b"Invalid header\n")
    assert securities.main(["--reference-date", "2026-11-26"]) == 1
    pd.testing.assert_frame_equal(pd.read_parquet(output_path), frame)
