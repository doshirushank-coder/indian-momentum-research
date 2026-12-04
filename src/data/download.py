"""Download read-only Kite historical candles with per-range checkpoints."""

import argparse
import csv
import json
import math
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from kiteconnect.exceptions import TokenException

from src.data import kite_client
from src.data._storage import atomic_output, last_closed_date
from src.data.instruments import lookup_instrument_token

DATA_DIR = kite_client.PROJECT_ROOT / "data"
KOLKATA = ZoneInfo("Asia/Kolkata")
ONE_DAY = timedelta(days=1)
RECHECK_WINDOW = timedelta(days=7)
START_DATES = {"day": date(2011, 1, 1), "60minute": date(2015, 1, 1)}
CHUNK_DAYS = {"day": 2000, "60minute": 400}
REQUESTS_PER_SECOND = 3
CANDLE_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
COVERAGE_COLUMNS = [
    "token", "exchange", "symbol", "isin", "interval", "first_date", "last_date",
    "n_candles", "last_checked", "status", "next_date",
]


@dataclass(frozen=True)
class Instrument:
    token: int
    exchange: str
    symbol: str
    isin: str | None = None

    def __post_init__(self):
        if (self.exchange not in {"NSE", "BSE"} or not self.symbol.strip()
                or any(char in self.symbol for char in ":/\\\x00")):
            raise ValueError("Expected an NSE or BSE instrument in EXCHANGE:SYMBOL format.")

    @property
    def name(self) -> str:
        return f"{self.exchange}:{self.symbol}"

    def candle_path(self, data_dir: Path, interval: str) -> Path:
        return data_dir / "raw" / interval / f"{self.exchange}_{self.symbol}.parquet"


def select_instruments(
    securities_path: Path, symbols: list[str], bulk: bool, interval: str
) -> list[Instrument]:
    selections = {}
    by_name = {}
    if bulk or securities_path.exists():
        for row in pd.read_parquet(securities_path).itertuples(index=False):
            chosen = Instrument(int(row.chosen_token), row.chosen_exchange,
                                row.chosen_symbol, row.isin)
            listings = [chosen]
            if chosen.exchange == "NSE" and pd.notna(row.bse_token):
                listings.append(Instrument(int(row.bse_token), "BSE", row.bse_symbol, row.isin))
            eligible = listings if interval == "day" else [chosen]
            for listing in listings:
                by_name[listing.name] = listing.token, eligible
            if bulk:
                selections.update((item.name, item) for item in eligible)

    for name in symbols:
        token = lookup_instrument_token(name)
        exchange, _, symbol = name.partition(":")
        listing = Instrument(token, exchange, symbol)
        expected_token, eligible = by_name.get(name, (token, [listing]))
        if token != expected_token:
            raise ValueError(f"The local instrument snapshots disagree for {name}. Review the securities list.")
        selections.update((item.name, item) for item in eligible)
    return list(selections.values())


def chunk_ranges(start: date, end: date, interval: str):
    """Yield non-overlapping, inclusive calendar-date ranges."""
    while start <= end:
        last = min(start + timedelta(days=CHUNK_DAYS[interval] - 1), end)
        yield start, last
        start = last + ONE_DAY


def _last_closed_date() -> date:
    return last_closed_date(datetime.now(KOLKATA))


class RateLimiter:
    """Space historical request starts across all instruments."""

    def __init__(self):
        self.next_request = time.monotonic()

    def wait(self) -> None:
        delay = self.next_request - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self.next_request = time.monotonic() + 1 / REQUESTS_PER_SECOND


def _save_parquet(frame: pd.DataFrame, path: Path) -> None:
    with atomic_output(path) as temporary:
        frame.to_parquet(temporary, engine="pyarrow", index=False)


def _load_coverage(path: Path) -> dict:
    if not path.exists():
        return {}
    rows = pd.read_parquet(path).to_dict("records")
    return {(row["exchange"], row["symbol"], row["interval"]): row for row in rows}


def _save_coverage(coverage: dict, path: Path) -> None:
    frame = pd.DataFrame.from_records(list(coverage.values()), columns=COVERAGE_COLUMNS)
    frame["isin"] = frame["isin"].astype("string")
    for column in ("first_date", "last_date", "last_checked"):
        frame[column] = pd.to_datetime(frame[column], utc=True).dt.tz_convert(KOLKATA)
    _save_parquet(frame, path)


def _plan(
    instruments: list[Instrument], interval: str, through: date, data_dir: Path,
    coverage: dict, limit: int | None,
) -> list[tuple[Instrument, date]]:
    pending = []
    for instrument in instruments:
        key = instrument.exchange, instrument.symbol, interval
        row = coverage.get(key)
        start = START_DATES[interval]
        if row and row["token"] != instrument.token:
            if instrument.candle_path(data_dir, interval).exists():
                raise ValueError(f"The saved token for {instrument.name} changed. Review its candle file.")
            row = None
        if row and (not row["n_candles"] or instrument.candle_path(data_dir, interval).exists()):
            start = row["next_date"]
            if row["n_candles"]:
                # Kite can publish a candle after its date was checkpointed.
                start = min(start, row["last_date"].date() + ONE_DAY, through - RECHECK_WINDOW)
                start = max(START_DATES[interval], start)
        if start <= through:
            pending.append((instrument, start))

    # Preserve input order among equally up-to-date listings. Let a limited next
    # run reach untouched instruments even if an earlier listing keeps failing.
    def priority(item):
        instrument, start = item
        row = coverage.get((instrument.exchange, instrument.symbol, interval))
        last_checked = row["last_checked"] if row else datetime.min.replace(tzinfo=KOLKATA)
        return last_checked, start

    pending.sort(key=priority)
    return pending[:limit]


def _select_candles(frame: pd.DataFrame, path: Path, interval: str, stored_rows: int) -> pd.DataFrame:
    """Select a final winner per key and audit every losing original row."""
    stamps = frame.date.dt.tz_convert(KOLKATA)
    if stamps.isna().any():
        raise ValueError("Candle has a missing timestamp.")
    keys = stamps.dt.normalize() if interval == "day" else stamps
    if keys.is_unique:
        return frame.assign(date=keys).sort_values("date", ignore_index=True)

    ranked = pd.DataFrame({"key": keys.to_numpy(), "fresh": np.arange(len(keys)) >= stored_rows,
                           "midnight": stamps.eq(keys).to_numpy(), "order": np.arange(len(keys))})
    ranked = ranked.sort_values(["fresh", "midnight", "order"])
    winners = ranked.drop_duplicates("key", keep="last").set_index("key")["order"]
    losers = ranked[ranked.duplicated("key", keep="last")]
    log = path.parent.parent / "dropped_duplicates.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(["file", "date", "dropped", "kept"])
        def values(i):
            record = frame.iloc[i].to_dict()
            return json.dumps({k: (None if pd.isna(v) else v) for k, v in record.items()},
                              default=str, allow_nan=False)
        for row in losers.itertuples():
            dropped, kept = values(row.order), values(winners.at[row.key])
            # The 7-day re-check re-downloads stored rows every run; an identical copy (same values and
            # original timestamp) is not a duplicate worth logging. Revisions and odd timestamps are.
            if dropped != kept:
                writer.writerow([str(path), row.key.isoformat(), dropped, kept])
    return frame.assign(date=keys).iloc[winners].sort_values("date", ignore_index=True)


def _merge_candles(
    existing: pd.DataFrame, rows: list[dict], start: date, end: date, interval: str, path: Path,
) -> pd.DataFrame:
    if not rows:
        return existing
    columns = CANDLE_COLUMNS + (["oi"] if any("oi" in row for row in rows) else [])
    new = pd.DataFrame.from_records(rows)[columns]
    new["date"] = pd.to_datetime(new["date"], format="mixed", utc=True).dt.tz_convert(KOLKATA)
    new = new.loc[new["date"].dt.date.between(start, end)]
    combined = pd.concat([existing, new], ignore_index=True) if not existing.empty else new
    return _select_candles(combined, path, interval, len(existing))


def _log_chunk(
    path: Path, checked: datetime, instrument: Instrument, interval: str,
    start: date, end: date, rows: int, status: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(["time", "instrument", "interval", "range", "rows", "status"])
        writer.writerow([checked.isoformat(), instrument.name, interval, f"{start}/{end}", rows, status])


@contextmanager
def _download_lock(coverage_path: Path):
    """Keep download processes from overwriting each other's progress."""
    coverage_path.parent.mkdir(parents=True, exist_ok=True)
    with coverage_path.with_suffix(".lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another historical download is running.") from None
        yield


def _repair_daily_dates(data_dir: Path) -> int:
    coverage_path = data_dir / "processed" / "coverage.parquet"
    with _download_lock(coverage_path):
        coverage = _load_coverage(coverage_path)
        coverage_changed = False
        for path in sorted((data_dir / "raw" / "day").glob("*.parquet")):
            original = pd.read_parquet(path)
            repaired = _select_candles(original, path, "day", len(original))
            if not original.equals(repaired):
                _save_parquet(repaired, path)
            print(f"{path.name}: {len(original) - len(repaired)} rows removed")

            # Check even already-repaired files so a rerun recovers an interrupted checkpoint.
            exchange, _, symbol = path.stem.partition("_")
            row = coverage.get((exchange, symbol, "day"))
            if row is not None:
                stats = (len(repaired), repaired["date"].min(), repaired["date"].max())
                if (row["n_candles"], row["first_date"], row["last_date"]) != stats:
                    row["n_candles"], row["first_date"], row["last_date"] = stats
                    coverage_changed = True
        if coverage_changed:
            _save_coverage(coverage, coverage_path)
    return 0


def _download_instrument(
    kite, limiter: RateLimiter, instrument: Instrument, interval: str,
    start: date, end: date, data_dir: Path, coverage: dict, coverage_path: Path,
) -> str:
    path = instrument.candle_path(data_dir, interval)
    candles = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    key = (instrument.exchange, instrument.symbol, interval)
    for first, last in chunk_ranges(start, end, interval):
        limiter.wait()
        failure = None
        try:
            rows = kite.historical_data(
                instrument.token, f"{first} 00:00:00", f"{last} 23:59:59", interval
            )
            updated = _merge_candles(candles, rows, first, last, interval, path)
        except TokenException:
            failure = "expired"
        except Exception:
            # Kite errors can contain raw responses. Log only the outcome and range.
            failure = "error"

        checked = datetime.now(KOLKATA)
        if failure:
            rows = []
        elif rows:
            candles = updated
            if not candles.empty:
                _save_parquet(candles, path)

        status = "error" if failure else ("no_data" if candles.empty else "ok")
        coverage[key] = {
            "token": instrument.token, "exchange": instrument.exchange,
            "symbol": instrument.symbol, "isin": instrument.isin, "interval": interval,
            "first_date": pd.NaT if candles.empty else candles["date"].iat[0],
            "last_date": pd.NaT if candles.empty else candles["date"].iat[-1],
            "n_candles": len(candles), "last_checked": checked, "status": status,
            "next_date": first if failure else last + ONE_DAY,
        }
        log_status = failure or ("ok" if rows else "no_data")
        _log_chunk(data_dir / "raw" / "download_log.csv", checked, instrument, interval,
                   first, last, len(rows), log_status)
        # Publish the checkpoint after candles. Replaying a chunk after an
        # interruption between the writes is safe because dates are deduplicated.
        _save_coverage(coverage, coverage_path)
        if failure:
            return failure
    return "ok"


def _run(args: argparse.Namespace, data_dir: Path) -> int:
    instruments = select_instruments(
        data_dir / "processed" / "securities.parquet", args.symbols, args.all, args.interval
    )
    through = _last_closed_date()
    coverage_path = data_dir / "processed" / "coverage.parquet"
    if args.dry_run:
        pending = _plan(instruments, args.interval, through, data_dir,
                        _load_coverage(coverage_path), args.limit)
        requests = sum(
            math.ceil(((through - start).days + 1) / CHUNK_DAYS[args.interval])
            for _, start in pending
        )
        print(f"Dry run: {len(pending)} of {len(instruments)} instruments, {requests} requests, "
              f"estimated {requests / REQUESTS_PER_SECOND:.1f} seconds at the rate limit.")
        return 0

    with _download_lock(coverage_path):
        coverage = _load_coverage(coverage_path)
        pending = _plan(instruments, args.interval, through, data_dir, coverage, args.limit)
        if not pending:
            print("No historical candle dates to download.")
            return 0
        kite = kite_client.get_client()
        limiter = RateLimiter()
        failed = 0
        for attempted, (instrument, start) in enumerate(pending, 1):
            result = _download_instrument(
                kite, limiter, instrument, args.interval, start, through,
                data_dir, coverage, coverage_path,
            )
            if result == "expired":
                print("Kite session expired. Progress saved. Log in again, then rerun.",
                      file=sys.stderr)
                return 1
            if result == "error":
                failed += 1
                print(f"Historical download failed for {instrument.name}.", file=sys.stderr)
            if (args.max_error_rate is not None and attempted >= 20
                    and failed / attempted > args.max_error_rate):
                print(f"Stopped after {failed} of {attempted} instruments failed "
                      f"(error rate exceeded {args.max_error_rate:.2%}). Progress saved.",
                      file=sys.stderr)
                return 1
        print(f"Processed {len(pending)} instruments. {failed} failed.")
        return int(failed > 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--interval", choices=START_DATES)
    mode.add_argument("--repair-daily-dates", action="store_true",
                      help="repair all local daily candle dates and coverage offline")
    parser.add_argument("--symbols", nargs="+", default=[], metavar="EXCHANGE:SYMBOL")
    parser.add_argument("--all", action="store_true", help="include all the securities list (daily only)")
    parser.add_argument("--dry-run", action="store_true", help="estimate requests without contacting Kite")
    parser.add_argument("--limit", type=int, help="maximum instruments with pending dates to process")
    parser.add_argument("--max-error-rate", type=float, metavar="R",
                        help="stop if the failure fraction exceeds R after at least 20 attempts")
    args = parser.parse_args(argv)
    if args.repair_daily_dates and (args.symbols or args.all or args.dry_run
                                    or args.limit is not None or args.max_error_rate is not None):
        parser.error("--repair-daily-dates must be run on its own")
    if not (args.repair_daily_dates or args.symbols or args.all):
        parser.error("specify --symbols or --all")
    if args.all and args.interval != "day":
        parser.error("60minute requires an explicit --symbols list")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    if args.max_error_rate is not None and not 0 <= args.max_error_rate <= 1:
        parser.error("--max-error-rate must be between 0 and 1")

    try:
        if args.repair_daily_dates:
            return _repair_daily_dates(DATA_DIR)
        return _run(args, DATA_DIR)
    except KeyError as error:
        print(f"Local instrument lookup failed: {error}.", file=sys.stderr)
    except (ValueError, kite_client.KiteLoginError) as error:
        print(error, file=sys.stderr)
    except OSError:
        print("Could not read or write local historical download files.", file=sys.stderr)
    except KeyboardInterrupt:
        print("Historical download interrupted. Rerun to resume.", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
