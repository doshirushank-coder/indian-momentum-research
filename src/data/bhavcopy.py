"""Cache public NSE bhavcopies and build unadjusted daily candles by historical ISIN."""

import argparse
import json
import sys
import time
from collections import Counter
from contextlib import contextmanager
from datetime import date, timedelta
from fcntl import LOCK_EX, LOCK_NB, flock
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import requests

from src.data._storage import atomic_output
from src.data._storage import last_closed_date as _last_closed_date
from src.data.securities import NSE_ARCHIVE, RIGHTS_SYMBOL, SECURITIES_PATH, SHARE_ISIN

ARCHIVE_DIR = SECURITIES_PATH.parents[1] / "raw" / "bhavcopy"
OUTPUT_DIR = ARCHIVE_DIR.with_name("bhavcopy_day")
REPORT_PATH = SECURITIES_PATH.parents[2] / "results" / "bhavcopy_by_year.csv"
HISTORY_START = date(2011, 1, 1)
# Fallback only: the first CM file with an ISIN column is detected from the cache (2011-06-22 on NSE).
FIRST_ISIN_SESSION = date(2011, 7, 1)
ISIN_SEARCH_END = date(2012, 12, 31)
UDIFF_START = date(2024, 7, 8)
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
MISSING_FILE = "unavailable_dates.json"
EQUITY_SERIES = ["EQ", "BE", "BZ", "SM", "ST"]
PRICE_COLUMNS = ["open", "high", "low", "close"]
CANDLE_COLUMNS = ["date", "isin", "symbol", "series", *PRICE_COLUMNS, "volume", "source"]
CM_COLUMNS = {
    "TIMESTAMP": "date", "ISIN": "isin", "SYMBOL": "symbol", "SERIES": "series",
    "OPEN": "open", "HIGH": "high", "LOW": "low", "CLOSE": "close", "TOTTRDQTY": "volume",
}
UDIFF_COLUMNS = {
    "TradDt": "date", "ISIN": "isin", "TckrSymb": "symbol", "SctySrs": "series",
    "OpnPric": "open", "HghPric": "high", "LwPric": "low", "ClsPric": "close", "TtlTradgVol": "volume",
}


def archive_url(day: date) -> str:
    if day >= UDIFF_START:
        return f"{NSE_ARCHIVE}/content/cm/BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
    month = MONTHS[day.month - 1]
    return f"{NSE_ARCHIVE}/content/historical/EQUITIES/{day.year}/{month}/cm{day.day:02}{month}{day.year}bhav.csv.zip"


def history_dates():
    """Include weekends because the exchange also publishes special-session files."""
    for offset in range((_last_closed_date() - HISTORY_START).days + 1):
        yield HISTORY_START + timedelta(days=offset)


def parse_archive(archive: Path | BytesIO, day: date) -> pd.DataFrame:
    """Validate a daily ZIP and normalize its eligible series, preserving unknown ISINs."""
    try:
        with ZipFile(archive) as zipped:
            members = [name for name in zipped.namelist() if name.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError("Expected a ZIP with one CSV")
            with zipped.open(members[0]) as csv_file:
                frame = pd.read_csv(csv_file, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        frame.columns = frame.columns.str.strip()
        udiff = day >= UDIFF_START
        columns = UDIFF_COLUMNS if udiff else CM_COLUMNS
        required = set(columns) if udiff else set(columns) - {"ISIN"}
        if frame.empty or not required.issubset(frame.columns):
            raise ValueError(f"Empty bhavcopy or missing columns: {sorted(required - set(frame.columns))}")
        if "ISIN" not in frame:
            frame["ISIN"] = ""
        frame = frame[list(columns)].rename(columns=columns)
        if udiff:
            expected_dates = {day.isoformat()}
        else:
            # Most CM files write 13-JUL-2020; some (e.g. 2020-07-13) write 13-Jul-20.
            stem = f"{day.day:02}-{MONTHS[day.month - 1]}-"
            expected_dates = {f"{stem}{day.year}", f"{stem}{day.year % 100:02}"}
        if not frame["date"].str.strip().str.upper().isin(expected_dates).all():
            raise ValueError("Trading date inside the CSV does not match the requested date")

        for column in ("isin", "symbol", "series"):
            frame[column] = frame[column].str.strip().str.upper()
        frame = frame[
            frame["series"].isin(EQUITY_SERIES)
            & frame["symbol"].ne("")
            & ~frame["symbol"].str.contains(RIGHTS_SYMBOL)
            & (frame["isin"].eq("") | frame["isin"].str.fullmatch(SHARE_ISIN))
        ].copy()
        frame["date"] = pd.Timestamp(day, tz="Asia/Kolkata")
        for column in PRICE_COLUMNS:
            frame[column] = pd.to_numeric(frame[column]).astype("float64")
        volume = pd.to_numeric(frame["volume"])
        if (not np.isfinite(frame[PRICE_COLUMNS]).all().all()
                or not np.isfinite(volume).all() or (volume < 0).any() or (volume % 1 != 0).any()):
            raise ValueError("Invalid OHLC or volume")
        frame["volume"] = volume.astype("int64")
        frame["source"] = np.where(frame["series"].isin(["SM", "ST"]), "bhav_nse_sme", "bhav_nse")
        return frame[CANDLE_COLUMNS]
    except (BadZipFile, ValueError) as error:
        raise ValueError(f"{day}: {error}") from error


def _unavailable_dates(directory: Path) -> set[date]:
    path = directory / MISSING_FILE
    if not path.exists():
        return set()
    return {date.fromisoformat(day) for day in json.loads(path.read_text())}


@contextmanager
def _directory_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".bhavcopy.lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"{directory}: another bhavcopy command is writing here") from None
        yield


def download_archives(days, directory: Path, *, retry_missing: bool = False) -> Counter:
    """Checkpoint each validated archive or 404; stop on other download errors."""
    days = sorted(set(days))
    through = _last_closed_date()
    for day in days:
        if not HISTORY_START <= day <= through:
            raise ValueError(f"{day} is outside the bhavcopy history range ({HISTORY_START} to {through})")
    counts = Counter()
    with _directory_lock(directory), requests.Session() as session:
        unavailable = _unavailable_dates(directory)
        next_request = time.monotonic()
        session.headers["User-Agent"] = "Mozilla/5.0"
        for day in days:
            url = archive_url(day)
            path = directory / url.rsplit("/", 1)[-1]
            if path.is_file():
                counts["cached"] += 1
                continue
            if day in unavailable and not retry_missing:
                counts["unavailable"] += 1
                continue

            delay = next_request - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            next_request = time.monotonic() + 1
            try:
                response = session.get(url, timeout=30, allow_redirects=False)
                if response.status_code == 404:
                    counts["unavailable"] += 1
                    if day in unavailable:
                        continue
                    unavailable.add(day)
                else:
                    response.raise_for_status()
                    if response.status_code != 200:
                        raise ValueError(f"{day}: unexpected HTTP {response.status_code}")
                    parse_archive(BytesIO(response.content), day)
                    with atomic_output(path) as temporary:
                        temporary.write_bytes(response.content)
                    counts["downloaded"] += 1
                    if day not in unavailable:
                        continue
                    unavailable.remove(day)
            except requests.RequestException as error:
                raise ValueError(f"{day}: NSE archive request failed: {error}") from error

            with atomic_output(directory / MISSING_FILE) as temporary:
                temporary.write_text(json.dumps(sorted(day.isoformat() for day in unavailable)) + "\n")
    return counts


def _read_isin_map(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    columns = ["symbol", "series", "start_date", "end_date", "isin"]
    mapping = pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)
    for column in ("symbol", "series", "isin"):
        mapping[column] = mapping[column].str.strip().str.upper()
    for column in ("start_date", "end_date"):
        mapping[column] = pd.to_datetime(mapping[column], format="%Y-%m-%d").dt.tz_localize("Asia/Kolkata")
    if (not mapping["isin"].str.fullmatch(SHARE_ISIN).all()
            or not mapping["series"].isin(EQUITY_SERIES).all() or mapping["symbol"].eq("").any()
            or mapping[["start_date", "end_date"]].isna().any().any()
            or (mapping["start_date"] > mapping["end_date"]).any()):
        raise ValueError(f"{path}: invalid ISIN mapping row")
    mapping = mapping.sort_values(["symbol", "series", "start_date"])
    previous_end = mapping.groupby(["symbol", "series"])["end_date"].shift()
    if (mapping["start_date"] <= previous_end).any():
        raise ValueError(f"{path}: overlapping date ranges for the same symbol and series")
    return mapping


def _apply_isin_map(frame: pd.DataFrame, mapping: pd.DataFrame | None) -> pd.DataFrame:
    """Fill blank identifiers using only supplied historical symbol/series date ranges."""
    unknown = frame["isin"].eq("")
    if mapping is not None and unknown.any():
        candidates = (frame.loc[unknown, ["date", "symbol", "series"]]
                      .rename_axis("row").reset_index().merge(mapping, on=["symbol", "series"]))
        matched = candidates[candidates["date"].between(candidates["start_date"], candidates["end_date"])]
        frame.loc[matched["row"], "isin"] = matched["isin"].to_numpy()
    return frame


def _inference_map(first_session: pd.DataFrame, keys=("symbol", "series")) -> pd.Series:
    keys = list(keys)
    pairs = first_session.loc[first_session["isin"].ne(""), [*keys, "isin"]].drop_duplicates()
    # A key associated with multiple ISINs cannot resolve an earlier candle reliably.
    return pairs.drop_duplicates(keys, keep=False).set_index(keys)["isin"]


def first_isin_session(directory: Path):
    """The earliest cached CM session whose rows carry ISINs, and its parsed frame (or the fallback)."""
    for day in history_dates():
        if day > ISIN_SEARCH_END:
            break
        path = directory / archive_url(day).rsplit("/", 1)[-1]
        if path.is_file():
            frame = parse_archive(path, day)
            if frame["isin"].ne("").any():
                return day, frame
    return FIRST_ISIN_SESSION, None


def resolved_sessions(directory: Path, isin_map: Path | None = None):
    """Yield (day, frame) for every cached session, with blank H1 2011 ISINs inferred.

    For days without a cached file, yield (day, "unavailable_dates" | "unchecked_dates").
    """
    mapping = _read_isin_map(isin_map)
    first_day, first_session = first_isin_session(directory)
    inferred_isins = _inference_map(first_session) if first_session is not None else None
    inferred_by_symbol = _inference_map(first_session, ["symbol"]) if first_session is not None else None
    unavailable = _unavailable_dates(directory)
    for day in history_dates():
        path = directory / archive_url(day).rsplit("/", 1)[-1]
        if not path.is_file():
            yield day, "unavailable_dates" if day in unavailable else "unchecked_dates"
            continue
        frame = first_session if day == first_day and first_session is not None else parse_archive(path, day)
        frame = _apply_isin_map(frame, mapping)
        frame["isin_inferred"] = False
        if day < first_day and inferred_isins is not None:
            keys = frame.loc[frame["isin"].eq(""), ["symbol", "series"]]
            matches = keys.join(inferred_isins, on=["symbol", "series"])["isin"].dropna()
            frame.loc[matches.index, "isin"] = matches
            frame.loc[matches.index, "isin_inferred"] = True
            # Fallback: the stock changed series (e.g. EQ -> BE) before July 1; match on symbol alone
            # when that symbol has exactly one ISIN in the first ISIN session.
            symbols = frame.loc[frame["isin"].eq(""), "symbol"]
            matches = symbols.map(inferred_by_symbol).dropna()
            frame.loc[matches.index, "isin"] = matches
            frame.loc[matches.index, "isin_inferred"] = True
        yield day, frame


SESSIONS_PATH = SECURITIES_PATH.with_name("nse_sessions.parquet")


def build_sessions(directory: Path, output: Path = SESSIONS_PATH, isin_map: Path | None = None) -> int:
    """Write every resolved NSE equity row (all ISINs, current or not): one table for the exchange stitching.

    Columns: date, isin, symbol, series, open, high, low, close, volume, isin_inferred, source. Used for the
    per-day board segment (SM/ST = SME) and to check Kite symbols against dated ISINs.
    """
    frames = [frame.loc[frame["isin"].ne(""), ["date", "isin", "symbol", "series", "open", "high", "low", "close",
                                                "volume", "isin_inferred", "source"]]
              for _, frame in resolved_sessions(directory, isin_map) if isinstance(frame, pd.DataFrame)]
    if not frames:
        raise ValueError(f"{directory}: no cached bhavcopies")
    table = pd.concat(frames, ignore_index=True)
    for column in ("isin", "symbol", "series", "source"):
        table[column] = table[column].astype("category")
    with atomic_output(output) as temporary:
        table.to_parquet(temporary, index=False)
    return len(table)


def build_daily(
    directory: Path, output: Path, report: Path, securities: Path, isin_map: Path | None = None,
) -> tuple[int, int]:
    """Rebuild from cached ZIPs, and summarize distinct recovered ISINs in each trading year."""
    active = set(pd.read_parquet(securities, columns=["isin"])["isin"].dropna().str.strip().str.upper())
    if not active:
        raise ValueError(f"{securities}: expected a nonempty active-security snapshot")
    stats = {}
    frames = []
    latest_day = None
    for day, frame in resolved_sessions(directory, isin_map):
        year = stats.setdefault(day.year, Counter())
        if not isinstance(frame, pd.DataFrame):
            year[frame] += 1
            continue
        latest_day = day
        latest_active_symbols = set(frame.loc[frame["isin"].isin(active), "symbol"])
        unknown = frame["isin"].eq("")
        year["archived_sessions"] += 1
        year["unresolved_rows"] += int(unknown.sum())
        selected = frame[~unknown & ~frame["isin"].isin(active)]
        if not selected.empty:
            frames.append(selected)
    if latest_day is None:
        raise ValueError(f"{directory}: no cached bhavcopies in the history range")

    columns = ["archived_sessions", "unavailable_dates", "unchecked_dates", "unresolved_rows"]
    summary = pd.DataFrame.from_dict(stats, orient="index").reindex(columns=columns).fillna(0).astype(int)
    summary.index.name = "year"
    summary["classification_session"] = latest_day
    summary["recovered_isins"] = 0
    summary["recovered_candles"] = 0
    summary["likely_isin_change_isins"] = 0
    summary["likely_delisted_or_merged_isins"] = 0
    candles = (pd.concat(frames, ignore_index=True) if frames
               else pd.DataFrame(columns=[*CANDLE_COLUMNS, "isin_inferred"]))
    if not candles.empty:
        changed_isins = set(candles.loc[candles["symbol"].isin(latest_active_symbols), "isin"])
        # Prefer a main-board quote when two eligible series trade under one ISIN on a date.
        candles["series_rank"] = pd.Categorical(candles["series"], categories=EQUITY_SERIES, ordered=True)
        candles = (candles.sort_values(["date", "series_rank", "volume", "symbol"],
                                       ascending=[True, True, False, True], kind="stable")
                   .drop_duplicates(["isin", "date"]).drop(columns="series_rank"))
        by_year = candles.groupby(candles["date"].dt.year)["isin"]
        summary.loc[by_year.size().index, "recovered_candles"] = by_year.size()
        summary.loc[by_year.nunique().index, "recovered_isins"] = by_year.nunique()
        changed = candles[candles["isin"].isin(changed_isins)]
        changed_by_year = changed.groupby(changed["date"].dt.year)["isin"].nunique()
        summary.loc[changed_by_year.index, "likely_isin_change_isins"] = changed_by_year
        summary["likely_delisted_or_merged_isins"] = summary["recovered_isins"] - summary["likely_isin_change_isins"]

    # Stage all outputs before replacing the previous generated snapshot.
    with _directory_lock(output), TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        files = set()
        for isin, group in candles.groupby("isin", sort=False):
            filename = f"{isin}.parquet"
            group.to_parquet(stage / filename, index=False)
            files.add(filename)
        with atomic_output(report) as staged_report:
            summary.to_csv(staged_report)
            for filename in sorted(files):
                (stage / filename).replace(output / filename)
            for path in output.glob("*.parquet"):
                if path.name not in files and SHARE_ISIN.fullmatch(path.stem):
                    path.unlink()
    return len(files), len(candles)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    download = subcommands.add_parser("download", help="download original NSE ZIPs")
    selection = download.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true", help="download from 2011 through the last completed session")
    selection.add_argument("--dates", type=date.fromisoformat, nargs="+", help="download specific dates")
    download.add_argument("--archive-dir", type=Path, default=ARCHIVE_DIR)
    download.add_argument("--retry-missing", action="store_true", help="recheck previously cached HTTP 404s")

    build = subcommands.add_parser("build", help="build candles and report offline from all cached ZIPs")
    build.add_argument("--archive-dir", type=Path, default=ARCHIVE_DIR)
    build.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="directory for rebuilt ISIN files")
    build.add_argument("--report", type=Path, default=REPORT_PATH)
    build.add_argument("--securities", type=Path, default=SECURITIES_PATH)
    build.add_argument("--isin-map", type=Path, help="override missing ISINs using symbol, series, start_date, end_date, isin")
    sessions = subcommands.add_parser("sessions", help="write all resolved NSE rows (every ISIN) for the exchange stitching")
    sessions.add_argument("--archive-dir", type=Path, default=ARCHIVE_DIR)
    sessions.add_argument("--output", type=Path, default=SESSIONS_PATH)
    sessions.add_argument("--isin-map", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            counts = download_archives(history_dates() if args.all else args.dates, args.archive_dir,
                                       retry_missing=args.retry_missing)
            print(f"Downloaded {counts['downloaded']}; cached {counts['cached']}; "
                  f"unavailable {counts['unavailable']}.")
        elif args.command == "sessions":
            rows = build_sessions(args.archive_dir, args.output, args.isin_map)
            print(f"Wrote {rows:,} NSE rows to {args.output}.")
        elif args.command == "sessions":
            rows = build_sessions(args.archive_dir, args.output, args.isin_map)
            print(f"Wrote {rows:,} NSE rows to {args.output}.")
        else:
            isins, candles = build_daily(args.archive_dir, args.output_dir, args.report,
                                         args.securities, args.isin_map)
            print(f"Recovered {candles:,} candles across {isins:,} ISINs. Annual counts in {args.report}.")
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
