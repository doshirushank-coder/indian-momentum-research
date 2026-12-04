"""Official NSE price bands (security-wise `sec_list_DDMMYYYY.csv`, from 2019-12-30) mapped to ISINs.

The file dated t lists the band in force on t (published before the session). Symbols are mapped to
ISINs with NSE's own bhavcopy (`nse_sessions.parquet`): the ISIN that traded under that symbol and series
on the most recent session on or before t (falling back to the symbol alone). "No Band" (stocks with
derivatives) is kept as band 0 meaning "no band". Unmapped rows are counted, not guessed.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BANDS_DIR = ROOT / "data/raw/price_bands"
SESSIONS = ROOT / "data/processed/nse_sessions.parquet"
EQUITY_SERIES = {"EQ", "BE", "BZ", "SM", "ST"}
NO_BAND = 0.0


def read_files(directory: Path = BANDS_DIR) -> pd.DataFrame:
    frames = []
    for path in sorted(directory.glob("sec_list_*.csv")):
        if path.stat().st_size < 100:          # NSE served a few empty files (HTTP 200, no rows): skip them
            continue
        f = pd.read_csv(path, dtype=str, encoding="cp1252")   # some files hold Windows-1252 dashes
        f.columns = f.columns.str.strip()
        day = pd.Timestamp(path.stem.split("_")[-1]).tz_localize("Asia/Kolkata")
        band = f["Band"].str.strip()
        frames.append(pd.DataFrame({
            "date": day, "symbol": f["Symbol"].str.strip().str.upper(), "series": f["Series"].str.strip().str.upper(),
            "band": pd.to_numeric(band.where(band.str.lower() != "no band", str(NO_BAND)), errors="coerce")}))
    out = pd.concat(frames, ignore_index=True)
    return out[out.series.isin(EQUITY_SERIES)]


def map_isins(bands: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """Attach the ISIN of the most recent NSE session on or before each date for that symbol(+series)."""
    s = sessions[["date", "symbol", "series", "isin"]].astype({"symbol": str, "series": str, "isin": str})
    s = s.assign(date=s.date.astype("datetime64[ns, Asia/Kolkata]")).sort_values("date")
    left = bands.assign(date=bands.date.astype("datetime64[ns, Asia/Kolkata]")).sort_values("date")
    by_series = pd.merge_asof(left, s, on="date", by=["symbol", "series"], direction="backward")
    missing = by_series["isin"].isna()
    if missing.any():
        alone = pd.merge_asof(left[missing.to_numpy()], s.drop(columns="series"), on="date", by="symbol",
                              direction="backward")
        by_series.loc[missing.to_numpy(), "isin"] = alone["isin"].to_numpy()
    return by_series


def official_panel(dates: pd.DatetimeIndex, isins, directory: Path = BANDS_DIR, sessions_path: Path = SESSIONS):
    """(band panel, coverage dict): band per date and ISIN where an official file lists it."""
    raw = read_files(directory)
    sessions = pd.read_parquet(sessions_path, columns=["date", "symbol", "series", "isin"])
    mapped = map_isins(raw, sessions)
    ok = mapped.dropna(subset=["isin"])
    ok = ok.sort_values("band").drop_duplicates(["date", "isin"], keep="first")   # tightest band if listed twice
    panel = ok.pivot(index="date", columns="isin", values="band").reindex(index=dates, columns=list(isins))
    coverage = dict(files=int(raw.date.nunique()), rows=len(raw), mapped=int(mapped["isin"].notna().sum()),
                    unmapped=int(mapped["isin"].isna().sum()), first=str(raw.date.min().date()))
    return panel, coverage
