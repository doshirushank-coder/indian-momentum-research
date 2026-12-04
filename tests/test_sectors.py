import pandas as pd
import pytest

from src.features import sectors


def write(tmp_path, rows):
    pd.DataFrame(rows, columns=["Stock Name", "Sector"]).to_csv(tmp_path / "cm.csv", index=False)
    pd.DataFrame({"isin": ["INE000A01011", "INE000B01011"], "nse_symbol": ["A", None], "bse_symbol": [None, "B"]}).to_parquet(tmp_path / "s.parquet")
    return tmp_path / "cm.csv", tmp_path / "s.parquet"


def test_labels_map_symbols_to_isins_and_sectors_to_indices(tmp_path):
    cm, sec = write(tmp_path, [["A", "Information Technology"], ["B", "Capital Goods"], ["ZZZ", "Auto"]])
    table = sectors.sector_table(sectors.read_labels(cm, sec), {"information technology": "NIFTY IT"}).set_index("isin")
    assert list(table.index) == ["INE000A01011", "INE000B01011"]          # ZZZ has no ISIN: dropped (unlabelled)
    assert table.sector_index.iloc[0] == "NIFTY IT" and pd.isna(table.sector_index.iloc[1])


def test_conflicting_labels_are_rejected(tmp_path):
    cm, sec = write(tmp_path, [["A", "Information Technology"], ["A", "Healthcare"]])
    with pytest.raises(ValueError, match="Conflicting"):
        sectors.read_labels(cm, sec)


def test_mapping_targets_exist_in_the_index_config():
    import tomllib
    cfg = tomllib.load(open(sectors.ROOT / "config/research.toml", "rb"))
    known = {s[4:] for s in cfg["indices"]["symbols"] + cfg["strategy_indices"]["symbols"]}
    assert set(sectors.load_mapping().values()) <= known
