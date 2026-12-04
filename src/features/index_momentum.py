"""The index momentum sector and size index momentum, joined to stocks.

    python -m src.features.index_momentum      # writes the per-index table

Per index (Kite daily, `data/raw/day/NSE_<INDEX>.parquet`, up to the research cutoff): 21 EMA, 50 WMA, 50 EMA;
`above_50ema` = close > 50 EMA; `in_momentum` = 21 EMA > 50 WMA > 50 EMA; `market_ok` = both. Values on day t use
closes up to t (signal at the close, trade at the next open).

`attach(frame)` adds, for rows (date, isin): the market-filter index (sector index from the sector map; if none, or the sector
index has no history yet that day, the stock's size index from the size groups — design decision 1; if the size group isn't known
yet, NIFTY 500 — flagged `broad`), its flags, and the size index flags (for the size-index preference/filter [V]).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RESEARCH_CUTOFF
from src.features.size_groups import SIZE_INDEX
from src.features.ta import ema, wma

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/day"
OUTPUT = ROOT / "data/processed/features/index_momentum.parquet"
SECTORS = ROOT / "data/processed/features/sectors.csv"
SIZE = ROOT / "data/processed/features/size_groups.parquet"
BROAD = "NIFTY 500"


def index_flags(close: pd.Series) -> pd.DataFrame:
    e21, w50, e50 = ema(close, 21), wma(close, 50), ema(close, 50)
    above = close > e50
    momentum = (e21 > w50) & (w50 > e50)
    ok = above & momentum & e50.notna()
    return pd.DataFrame({"close": close, "ema_21": e21, "wma_50": w50, "ema_50": e50,
                         "above_50ema": above & e50.notna(), "in_momentum": momentum & e50.notna(), "market_ok": ok})


def build_indices(names) -> pd.DataFrame:
    frames = []
    for name in sorted(set(names)):
        path = RAW / f"NSE_{name}.parquet"
        if not path.exists():
            continue
        d = pd.read_parquet(path, columns=["date", "close"])
        d["date"] = d.date.dt.tz_convert("Asia/Kolkata").dt.normalize()
        d = d[d.date.dt.date <= RESEARCH_CUTOFF].drop_duplicates("date").set_index("date")
        if len(d):
            frames.append(index_flags(d.close).assign(index=name).reset_index())
    return pd.concat(frames, ignore_index=True)


def attach(frame: pd.DataFrame, indices: pd.DataFrame, sectors: pd.DataFrame, size_periods: pd.DataFrame) -> pd.DataFrame:
    """Add market-filter and size-index columns to rows with (date, isin)."""
    out = frame.copy()
    out["sector_index"] = out["isin"].map(sectors.set_index("isin").sector_index)
    # Size group in force on each date (periods: effective_from..effective_to).
    sp = size_periods.assign(effective_from=pd.to_datetime(size_periods.effective_from).astype("datetime64[ns]"),
                             effective_to=pd.to_datetime(size_periods.effective_to).astype("datetime64[ns]"))
    day = out.date.dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    merged = pd.merge_asof(out.assign(_day=day, _order=np.arange(len(out))).sort_values("_day"), sp.sort_values("effective_from"),
                           left_on="_day", right_on="effective_from", by="isin", direction="backward")
    merged.loc[merged._day > merged.effective_to, "group"] = np.nan
    merged["size_index"] = merged.group.map(SIZE_INDEX)
    flags = indices.set_index(["index", "date"])[["ema_50", "above_50ema", "in_momentum", "market_ok"]]

    def look(names):
        key = pd.MultiIndex.from_arrays([names.fillna("").to_numpy(), merged.date.to_numpy()])
        return flags.reindex(key)

    sector = look(merged.sector_index)
    has_sector = sector.ema_50.notna().to_numpy()        # usable once its 50 EMA exists (warm-up -> fall back)
    size = look(merged.size_index)
    has_size = size.ema_50.notna().to_numpy()
    broad = look(pd.Series(BROAD, index=merged.index))
    merged["market_index"] = np.where(has_sector, merged.sector_index, np.where(has_size, merged.size_index, BROAD))
    merged["market_source"] = np.where(has_sector, "sector", np.where(has_size, "size", "broad"))
    for column in ("above_50ema", "in_momentum", "market_ok"):
        merged[f"market_{column}" if column != "market_ok" else "market_ok"] = np.where(
            has_sector, sector[column].to_numpy(), np.where(has_size, size[column].to_numpy(), broad[column].to_numpy()))
        merged[f"size_{column}"] = size[column].to_numpy()
    merged["market_ok"] = merged.market_ok.astype("boolean")
    keep = [*frame.columns, "sector_index", "size_group", "size_index", "market_index", "market_source",
            "market_above_50ema", "market_in_momentum", "market_ok", "size_above_50ema", "size_in_momentum", "size_market_ok"]
    merged = merged.rename(columns={"group": "size_group"})
    merged = merged.sort_values("_order").reset_index(drop=True)      # back to the caller's row order
    return merged[[c for c in keep if c in merged]]


def main() -> None:
    sectors = pd.read_csv(SECTORS)
    names = [*sectors.sector_index.dropna().unique(), *SIZE_INDEX.values(), BROAD]
    table = build_indices(names)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUTPUT, index=False)
    print(f"{table['index'].nunique()} indices, {len(table):,} rows -> {OUTPUT}")
    print(table.groupby("index").market_ok.mean().round(3).to_string())


if __name__ == "__main__":
    main()
