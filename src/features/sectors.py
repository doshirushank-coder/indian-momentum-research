"""The sector map labels and the mapping to NSE sector indices.

    python -m src.features.sectors

Source: the Sector column of a ChartsMaze screener export
(`data/raw/sectors/chartsmaze_screener_2026-11-28.csv`, 2,527 stocks), symbol -> ISIN via the securities list master. Labels are
today's, applied to all dates (a small lookahead: sectors rarely change), and cover only stocks listed today; every
other stock is unlabelled and, like a sector without a sector index, uses its size index for the market filter.
Output: `data/processed/features/sectors.csv` (isin, symbol, industry, sector_index, source).
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "data/raw/sectors"
CONFIG = ROOT / "config/sectors.toml"
OUTPUT = ROOT / "data/processed/features/sectors.csv"


def load_mapping(path: Path = CONFIG) -> dict[str, str]:
    with open(path, "rb") as handle:
        return {k.strip().lower(): v for k, v in tomllib.load(handle)["industry_to_index"].items()}


CHARTSMAZE = SOURCE_DIR / "chartsmaze_screener_2026-11-28.csv"
SECURITIES = ROOT / "data/processed/securities.parquet"


def read_labels(path: Path = CHARTSMAZE, securities: Path = SECURITIES) -> pd.DataFrame:
    """Sector per ISIN from the ChartsMaze screener export: NSE symbol first, then BSE."""
    cm = pd.read_csv(path, dtype=str)
    master = pd.read_parquet(securities, columns=["isin", "nse_symbol", "bse_symbol"])
    symbol = cm["Stock Name"].str.strip().str.upper()
    nse = master.dropna(subset=["nse_symbol"]).drop_duplicates("nse_symbol").set_index("nse_symbol")["isin"]
    bse = master.dropna(subset=["bse_symbol"]).drop_duplicates("bse_symbol").set_index("bse_symbol")["isin"]
    labels = pd.DataFrame({"isin": symbol.map(nse).fillna(symbol.map(bse)), "symbol": symbol,
                           "industry": cm["Sector"].str.strip(), "source": path.name})
    labels = labels.dropna(subset=["isin", "industry"])
    conflicts = labels.groupby("isin").industry.nunique()
    if (conflicts > 1).any():
        raise ValueError(f"Conflicting sectors for {list(conflicts[conflicts > 1].index)[:5]}")
    return labels.drop_duplicates("isin")


def sector_table(labels: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    out = labels.copy()
    out["sector_index"] = out.industry.str.lower().map(mapping)       # NaN = no sector index -> size index (the index momentum)
    return out[["isin", "symbol", "industry", "sector_index", "source"]]


def main() -> None:
    table = sector_table(read_labels(), load_mapping())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT, index=False)
    print(f"{len(table):,} labelled ISINs, {table.sector_index.notna().sum():,} with a sector index -> {OUTPUT}")


if __name__ == "__main__":
    main()
