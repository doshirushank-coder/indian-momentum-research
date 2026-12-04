import pandas as pd
import pytest

from src.data.quality_bc import bc_factor, build


@pytest.mark.parametrize(("purpose", "factor"), [
    ("BONUS 1:1", 0.5),
    ("FV SPLIT- RS 10 TO RE 1", 0.1),
    ("FV SPLIT RS.5 TO RE.1", 0.2),
    ("BON 1:1/SPLIT RS10 TO RS2", 0.1),          # bonus abbreviated: both parts
    ("BON 1:1/SPLIT RS.10TORS.2", 0.1),
    ("BONUS 2:1/FVS RS.5TORE.1", 0.2 / 3),       # split abbreviated
    ("BONUS1:1/FVSPLIT 10 TO 5", 0.25),
    ("FV SPLIT FRM RS 10 TORS 5", 0.5),
    ("BONUS 22:1/SPLT RS10TORE1", 0.1 / 23),
    ("DIVIDEND-RS.20/BONUS 1:1", 0.5),
])
def test_bc_purposes_parse_to_exact_factors(purpose, factor):
    assert bc_factor(purpose) == pytest.approx(factor)


@pytest.mark.parametrize("purpose", ["RIGHTS 1:2 @ PREM RS.1.75", "SCHEME OF ARRANGEMENT", "CAPITAL REDUCTION"])
def test_actions_without_a_share_factor_get_none(purpose):
    assert bc_factor(purpose) is None


def test_build_maps_isin_and_skips_actions_already_in_the_main_calendar():
    bc = pd.DataFrame({"SYMBOL": ["AAA", "BBB"], "EX_DT": ["10/01/2012", "10/01/2012"], "PURPOSE": ["BONUS 1:1"] * 2,
                       "date": pd.to_datetime(["2012-01-10"] * 2)})
    sessions = pd.DataFrame({"date": pd.to_datetime(["2012-01-09"] * 2).tz_localize("Asia/Kolkata"),
                             "symbol": ["AAA", "BBB"], "isin": ["INE000A01011", "INE000B01011"]})
    main = pd.DataFrame({"isin": ["INE000B01011"], "date": ["2012-01-11"]})
    out = build(bc, sessions, main)
    assert out["isin"].tolist() == ["INE000A01011"] and out.factor.tolist() == [0.5] and out.url.iloc[0] == "nse_pr_bc"


def test_bc_rows_with_commas_in_name_or_purpose(tmp_path):
    from src.data.quality_bc import parse_bc_file
    path = tmp_path / "bc_20240101.csv"
    path.write_text("SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
                    "EQ,ABC,ABC Industries, Ltd,05/01/2024, , ,05/01/2024, , ,BONUS 1:1\n"
                    "EQ,XYZ,XYZ Ltd,06/01/2024, , ,06/01/2024, , ,FV SPLIT RS 10 TO RS 2, DIVIDEND RS 5\n", encoding="cp1252")
    f = parse_bc_file(path)
    assert f.SECURITY.tolist() == ["ABC Industries, Ltd", "XYZ Ltd"]
    assert f.EX_DT.tolist() == ["05/01/2024", "06/01/2024"]
    assert f.PURPOSE.tolist() == ["BONUS 1:1", "FV SPLIT RS 10 TO RS 2, DIVIDEND RS 5"]
