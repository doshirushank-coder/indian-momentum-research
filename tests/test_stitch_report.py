import pandas as pd

from src.data.stitch import TZ
from src.data.stitch_report import ratio_windows, rights_table


def test_rights_windows_are_paired_and_split_on_ex_date(tmp_path):
    dates = pd.bdate_range("2020-01-01", periods=50, tz=TZ)
    nse = pd.Series(100.0, index=dates)
    other = pd.Series([50.0] * 25 + [100.0] * 25, index=dates)
    other.iloc[0:5] = 0
    assert ratio_windows(other, nse, dates[25]) == "0.50000 / 1.00000"
    assert ratio_windows(other, nse, dates[24]) == "insufficient pairs"
    table = rights_table(tmp_path, None)
    assert "RELIANCE" in table and "M&MFIN" in table and "unavailable" in table
