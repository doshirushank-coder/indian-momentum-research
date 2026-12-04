from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from src.data.stitch_archives import prepare

FIXTURES = Path(__file__).parent / "fixtures"


def zipped(path, csv):
    with ZipFile(path, "w") as archive:
        archive.writestr("daily.csv", csv)


def test_both_archives_link_by_isin_and_keep_main_board_after_symbol_change(tmp_path):
    nse, bse, output = [tmp_path / s for s in ["nse", "bse", "output"]]
    nse.mkdir()
    bse.mkdir()
    zipped(bse / "EQ_ISINCODE_110723.zip",
           "SC_CODE,SC_TYPE,SC_GROUP,ISIN_CODE,OPEN,HIGH,LOW,CLOSE,NO_OF_SHRS\n"
           "590000,Q,M,INE001A01036,2,3,1,2,40\n")
    zipped(nse / "cm12JUL2023bhav.csv.zip", (FIXTURES / "nse_bhavcopy_cm.csv").read_text())
    udiff = (FIXTURES / "nse_bhavcopy_udiff.csv").read_text()
    zipped(nse / "BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip", udiff)
    zipped(bse / "BhavCopy_BSE_CM_0_0_0_20240708_F_0000.csv.zip",
           udiff.replace(",NSE,", ",BSE,").replace(",OLD", ",NEW").replace(",BZ,", ",A,"))
    # Post-cutoff ZIP payload must never be opened.
    (nse / "BhavCopy_NSE_CM_0_0_0_20990101_F_0000.csv.zip").touch()
    assert prepare(output, nse, bse) >= 3
    old = pd.read_parquet(output / "INE001A01036.parquet")
    assert old.symbol.tolist() == ["590000", "HDFC"]
    assert old.source.tolist() == ["bhav_bse_sme", "bhav_nse"]
    assert old.volume.tolist() == [40, 42367376]
    moved = pd.read_parquet(output / "INE003A01019.parquet")
    assert moved.source.tolist() == ["bhav_nse_sme", "bhav_bse", "bhav_nse"]
    assert moved.symbol.tolist() == ["OLDCO", "NEWNAME", "NEWNAME"]
    with pytest.raises(FileExistsError):
        prepare(output, nse, bse)


def test_bse_legacy_with_no_historical_isin_cannot_join_on_scrip_code(tmp_path):
    zipped(tmp_path / "EQ110723_CSV.zip", "SC_CODE,SC_TYPE,SC_GROUP\n590000,Q,M\n")
    with pytest.raises(ValueError, match="ISIN_CODE"):
        prepare(tmp_path / "out", bse=tmp_path)
    assert not (tmp_path / "out").exists()
