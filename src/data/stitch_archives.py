"""Read cached exchange ZIPs for the exchange stitching. No network client is used.

Pass the resulting directory to src.data.stitch --archive-dir. The importer keeps
SME sessions and following main-board sessions of the same ISIN on either exchange.
BSE legacy files must include the ISIN, since a scrip code alone cannot link a migration.
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import RESEARCH_CUTOFF, research_only
from src.data.bhavcopy import CANDLE_COLUMNS, EQUITY_SERIES, UDIFF_COLUMNS, parse_archive
from src.data.securities import BSE_EQUITY_GROUPS, BSE_SME_GROUPS, SHARE_ISIN
from src.data.stitch import OHLC, TZ

LEGACY_BSE = dict(SC_CODE="symbol", SC_GROUP="series", ISIN_CODE="isin", OPEN="open",
                  HIGH="high", LOW="low", CLOSE="close", NO_OF_SHRS="volume")


def _session(path, exchange):
    match = re.fullmatch(rf"BhavCopy_{exchange}_CM_0_0_0_(\d{{8}})_F_0000.csv.zip", path.name, re.I)
    if match:
        return datetime.strptime(match[1], "%Y%m%d").date()
    if exchange == "NSE":
        match = re.fullmatch(r"cm(\d{2}[a-z]{3}\d{4})bhav.csv.zip", path.name, re.I)
        fmt = "%d%b%Y"
    else:
        match = re.fullmatch(r"EQ(?:_ISINCODE_)?(\d{6})(?:_CSV|\.CSV)?\.ZIP", path.name, re.I)
        fmt = "%d%m%y"
    if not match:
        raise ValueError(f"Unrecognized {exchange} daily archive: {path.name}")
    return datetime.strptime(match[1], fmt).date()


def _bse_archive(path, day):
    if path.suffix.lower() == ".csv":
        data = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    else:
        with ZipFile(path) as zipped:
            members = [n for n in zipped.namelist() if n.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"{path}: expected one CSV")
            with zipped.open(members[0]) as stream:
                data = pd.read_csv(stream, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    data.columns = data.columns.str.strip()
    udiff = "TradDt" in data
    if udiff:
        if "Src" in data and not data.Src.str.strip().str.upper().eq("BSE").all():
            raise ValueError(f"{path}: expected BSE quotes")
        if not data.TradDt.str.strip().eq(day.isoformat()).all():
            raise ValueError(f"{path}: session does not match filename")
        fields = UDIFF_COLUMNS
    else:
        fields = LEGACY_BSE
        if "SC_TYPE" in data:
            data = data[data.SC_TYPE.str.strip().eq("Q")]
    if missing := set(fields) - set(data.columns):
        raise ValueError(f"{path}: missing {sorted(missing)}. Use a dated, ISIN-bearing archive.")
    bars = data[list(fields)].rename(columns=fields).copy()
    for name in ["isin", "series", "symbol"]:
        bars[name] = bars[name].str.strip().str.upper()
    if (bars.series.isin(BSE_SME_GROUPS) & bars["isin"].eq("")).any():
        raise ValueError(f"{path}: missing ISIN on an SME row")
    bars = bars[bars.series.isin(BSE_EQUITY_GROUPS) & bars["isin"].str.fullmatch(SHARE_ISIN)].copy()
    bars["date"] = pd.Timestamp(day, tz=TZ)
    bars["source"] = np.where(bars.series.isin(BSE_SME_GROUPS), "bhav_bse_sme", "bhav_bse")
    bars[OHLC] = bars[OHLC].apply(pd.to_numeric)
    bars["volume"] = pd.to_numeric(bars.volume)
    if (not np.isfinite(bars[[*OHLC, "volume"]]).all().all()
            or (bars.volume < 0).any() or (bars.volume % 1 != 0).any()):
        raise ValueError(f"{path}: invalid price or volume")
    bars["volume"] = bars.volume.astype("int64")
    return bars[CANDLE_COLUMNS]


def prepare(output: Path, nse: Path | None = None, bse: Path | None = None):
    sessions = defaultdict(list)
    for exchange, directory in [("NSE", nse), ("BSE", bse)]:
        if directory is None:
            continue
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in directory.iterdir():
            if path.suffix.lower() != ".zip":
                continue
            day = _session(path, exchange)
            if day <= RESEARCH_CUTOFF:
                sessions[day].append((exchange, path))
    if not sessions:
        raise ValueError("No cached research-period archives")
    # Fresh destination avoids stale files or changing a prepared input mid-build.
    if output.exists():
        raise FileExistsError(f"Use a new directory for the prepared SME archive: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with TemporaryDirectory(dir=output.parent) as tmp:
        partitions, final = Path(tmp) / "parts", Path(tmp) / "final"
        final.mkdir()
        batch = []
        for i, (day, archives) in enumerate(sorted(sessions.items())):
            daily = []
            for exchange, path in archives:
                frame = parse_archive(path, day) if exchange == "NSE" else _bse_archive(path, day)
                frame = research_only(frame)
                frame = frame[frame["isin"].ne("")].copy()
                if exchange == "NSE":
                    frame["rank"] = pd.Categorical(frame.series, EQUITY_SERIES, ordered=True)
                else:
                    frame["rank"] = frame.source.eq("bhav_bse_sme")
                frame = (frame.sort_values(["rank", "volume", "symbol"], ascending=[True, False, True])
                         .drop_duplicates("isin").drop(columns="rank"))
                seen.update(frame.loc[frame.source.str.endswith("_sme"), "isin"])
                daily.append(frame)
            for frame in daily:
                keep = frame[frame["isin"].isin(seen)]
                if len(keep):
                    batch.append(keep)
            if batch and ((i + 1) % 100 == 0 or i + 1 == len(sessions)):
                pq.write_to_dataset(pa.Table.from_pandas(pd.concat(batch, ignore_index=True), preserve_index=False),
                                    partitions, partition_cols=["isin"])
                batch.clear()
        for isin in sorted(seen):
            bars = pd.read_parquet(partitions / f"isin={isin}").assign(isin=isin)
            bars.sort_values(["date", "source"]).to_parquet(final / f"{isin}.parquet", index=False)
        final.rename(output)
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nse-zips", type=Path)
    parser.add_argument("--bse-zips", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"Prepared {prepare(args.output, args.nse_zips, args.bse_zips)} SME ISINs")


if __name__ == "__main__":
    main()
