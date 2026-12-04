"""Offline reconstruction from a complete opening roster and dated official notices (the benchmark indices)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import re

import duckdb
import pandas as pd

from src.config import RESEARCH_CUTOFF, research_only
from src.data._storage import atomic_output

ROOT = Path(__file__).resolve().parents[2]
UNIVERSE = ROOT / "universe"
DATA = ROOT / "data"
FILES = {"NIFTY 50": "nifty_50.csv", "NIFTY 500": "nifty_500.csv"}
COLUMNS = ["isin", "symbol", "first_day", "last_day", "entry_source", "exit_source"]
ONE_DAY = timedelta(days=1)


class MembershipUnavailable(LookupError):
    """No verified, complete roster covers the requested day."""


def _date(value) -> date:
    t = pd.Timestamp(value)
    if pd.isna(t):
        raise ValueError("Missing date")
    if t.tz is not None:
        t = t.tz_convert("Asia/Kolkata")
    return t.date()


def _file(index: str, directory: Path) -> Path:
    if index not in FILES:
        raise ValueError(f"Unknown index {index!r}. Choose NIFTY 50 or NIFTY 500.")
    return directory / FILES[index]


def members_on(index: str, day: date | str, *, directory: Path = UNIVERSE) -> frozenset[str]:
    """Return ISINs effective on the Indian calendar date, including non-trading days."""
    path = _file(index, directory)
    day = _date(day)
    if day > RESEARCH_CUTOFF:
        raise MembershipUnavailable(f"{day} is after the research cutoff")
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    active = rows.loc[(rows.first_day <= day.isoformat()) & (day.isoformat() <= rows.last_day)]
    if active.empty:
        raise MembershipUnavailable(f"No verified {index} roster on {day}")
    if active["isin"].duplicated().any():
        raise ValueError(f"Overlapping {index} intervals on {day}")
    return frozenset(active["isin"])


def _resolve(row, dated_ids) -> str:
    candidates = dated_ids.get((row.identity_on, row.symbol), set())
    published = row.isin
    if published:
        if not re.fullmatch(r"IN[A-Z0-9]{9}[0-9]", published):
            raise ValueError(f"Invalid published ISIN {published!r}")
        if candidates and published not in candidates:
            raise ValueError(f"Published ISIN conflicts with {row.symbol} on {row.identity_on}")
        return published
    if len(candidates) != 1:
        raise ValueError(f"Cannot resolve {row.symbol} on {row.identity_on}: {sorted(candidates)}")
    return next(iter(candidates))


def build_period(records: pd.DataFrame, sessions: pd.DataFrame, start: date, through: date,
                 opening_count: int) -> pd.DataFrame:
    """Compile one independently verified span. Both bounds and returned intervals are inclusive.

    Records contain action (opening/add/remove), published_on, effective_on, identity_on,
    symbol, optional published isin, and source. identity_on identifies the dated symbol
    in nse_sessions, e.g. the outgoing stock's last session before a merger.
    """
    if not date(2011, 1, 1) <= start <= through <= RESEARCH_CUTOFF or opening_count < 1:
        raise ValueError("Invalid verified span or opening count")
    changes = research_only(records, "effective_on").fillna("").copy()
    for field in ("published_on", "effective_on", "identity_on"):
        changes[field] = changes[field].map(_date)
    if (not changes.effective_on.between(start, through).all()
            or (changes.published_on > changes.effective_on).any()
            or (changes.identity_on > changes.effective_on).any()
            or not changes.action.isin(["opening", "add", "remove"]).all()
            or not changes.source.str.strip().ne("").all()
            or not changes.symbol.str.strip().ne("").all()):
        raise ValueError("Invalid notice, source, or effective/identity date")
    opening = changes.action.eq("opening")
    if opening.sum() != opening_count or not opening.equals(changes.effective_on.eq(start)):
        raise ValueError("A complete opening roster is required on the first day")

    evidence = research_only(sessions)
    dated_ids = (evidence.assign(date=evidence.date.map(_date)).dropna(subset=["isin"])
                 .groupby(["date", "symbol"])["isin"].agg(set).to_dict())
    changes["isin"] = [_resolve(row, dated_ids) for row in changes.itertuples(index=False)]
    if changes.duplicated(["effective_on", "isin", "action"]).any():
        raise ValueError("Duplicate membership record")

    intervals = []
    active = {}
    for day, batch in changes.groupby("effective_on", sort=True):
        for row in batch.loc[batch.action.eq("remove")].itertuples():
            if row.isin not in active:
                raise ValueError(f"Removal of non-member {row.isin} on {day}")
            intervals.append([*active.pop(row.isin), day - ONE_DAY, row.source])
        for row in batch.loc[batch.action.ne("remove")].itertuples():
            if row.isin in active:
                raise ValueError(f"Repeated inclusion of {row.isin} on {day}")
            active[row.isin] = (row.isin, row.symbol, day, row.source)
        if not active:
            raise ValueError(f"Empty index on {day}")

    intervals.extend([*entry, through, ""] for entry in active.values())
    frame = pd.DataFrame(intervals, columns=["isin", "symbol", "first_day", "entry_source",
                                             "last_day", "exit_source"])
    return frame[COLUMNS].sort_values(["first_day", "isin"]).reset_index(drop=True)


def build(index: str, notices: Path, periods: Path, *, data: Path = DATA, directory: Path = UNIVERSE):
    """Build all verified periods for one index atomically from transcribed public evidence."""
    output = _file(index, directory)
    records = pd.read_csv(notices, dtype=str, keep_default_na=False)
    records = research_only(records, "effective_on")
    spans = pd.read_csv(periods).sort_values("first_day")
    if records.empty or spans.empty:
        raise ValueError("Need official opening roster and verified coverage")
    # Read only dated symbol evidence required by the notices. The current master is
    # used in the coverage audit, never to backfill a historical ticker identity.
    dates = [pd.Timestamp(d, tz="Asia/Kolkata") for d in records.identity_on.unique()]
    if any(t.date() > RESEARCH_CUTOFF for t in dates):
        raise ValueError("Identity evidence is beyond the cutoff")
    sessions = pd.read_parquet(data / "processed/nse_sessions.parquet",
                               columns=["date", "symbol", "isin"], filters=[("date", "in", dates)])
    parts = []
    previous_end = None
    consumed = 0
    for span in spans.itertuples():
        start, end = _date(span.first_day), _date(span.last_day)
        if previous_end and start <= previous_end:
            raise ValueError("Verified periods overlap")
        subset = records.loc[records.effective_on.between(start.isoformat(), end.isoformat())]
        parts.append(build_period(subset, sessions, start, end, span.opening_count))
        consumed += len(subset)
        previous_end = end
    if consumed != len(records):
        raise ValueError("Notice outside verified coverage")
    intervals = pd.concat(parts, ignore_index=True)
    # An unchanged company can get a new ISIN after a split. Refuse to extend an
    # interval across dated evidence of a different identity for its exchange symbol.
    with duckdb.connect() as con:
        con.register("intervals", intervals)
        conflict = con.execute("""
            SELECT i.symbol, i.isin, s.date
            FROM read_parquet(?) AS s
            JOIN intervals AS i ON s.symbol = i.symbol
                AND CAST(timezone('Asia/Kolkata', s.date) AS DATE)
                    BETWEEN i.first_day AND i.last_day
            WHERE s.date < ? AND s.isin IS NOT NULL
            GROUP BY i.symbol, i.isin, s.date
            HAVING NOT bool_or(i.isin = s.isin)
            ORDER BY s.date, i.symbol LIMIT 1
        """, [str(data / "processed/nse_sessions.parquet"),
              pd.Timestamp(RESEARCH_CUTOFF + ONE_DAY, tz="Asia/Kolkata")]).fetchone()
    if conflict:
        raise ValueError(f"Reconcile dated symbol/ISIN change before publishing: {conflict}")
    with atomic_output(output) as tmp:
        intervals.to_csv(tmp, index=False)


def missing_data(isins, *, data: Path = DATA) -> tuple[list[str], list[str]]:
    """Missing Kite daily candles (either venue) and missing exact-ISIN the exchange stitching files."""
    wanted = set(isins)
    if not wanted:
        return [], []
    master = pd.read_parquet(data / "processed/securities.parquet",
                             columns=["isin", "chosen_exchange", "chosen_symbol", "bse_symbol"])
    stitched = data / "processed/day"
    until = pd.Timestamp(RESEARCH_CUTOFF + ONE_DAY, tz="Asia/Kolkata")
    kite = set()
    for row in master.loc[master["isin"].isin(wanted)].itertuples():
        listings = {(row.chosen_exchange, row.chosen_symbol), ("BSE", row.bse_symbol)}
        for exchange, symbol in listings:
            if pd.isna(symbol):
                continue
            path = data / "raw/day" / f"{exchange}_{symbol}.parquet"
            if path.is_file() and not pd.read_parquet(
                    path, columns=["date"], filters=[("date", "<", until)]).empty:
                kite.add(row.isin)
                break
    # the exchange stitching can establish that an earlier ISIN has Kite history inside a successor's file.
    # Only rows explicitly identified as the predecessor are evidence for that ISIN.
    unresolved = wanted - kite
    if unresolved:
        import pyarrow.dataset as ds
        files = sorted(str(p) for p in stitched.glob("*.parquet"))
        if files:
            rows = ds.dataset(files, format="parquet").to_table(
                columns=["identity_isin"],
                filter=((ds.field("date") < until) & (ds.field("source") == "kite_nse")
                        & (ds.field("identity") == "old_isin")
                        & ds.field("identity_isin").isin(sorted(unresolved))))
            kite.update(rows.column("identity_isin").to_pylist())
    return sorted(wanted - kite), sorted(i for i in wanted if not (stitched / f"{i}.parquet").is_file())


def report(*, directory: Path = UNIVERSE, data: Path = DATA) -> str:
    """List gaps among verified members. A total for an unobserved history is unknown."""
    lines = []
    for index in FILES:
        rows = pd.read_csv(_file(index, directory), dtype=str)
        rows = research_only(rows, "first_day")
        if rows.empty:
            lines.append(f"{index}: no verified roster. Historical ISINs, missing Kite and missing the exchange stitching: unknown.")
            continue
        members = set(rows["isin"])
        kite, stitched = missing_data(members, data=data)
        lines.extend([f"{index}: {len(members)} distinct ISINs across verified periods.",
                      f"  Missing Kite ({len(kite)}): {', '.join(kite) or 'none'}",
                      f"  Missing the exchange stitching ({len(stitched)}): {', '.join(stitched) or 'none'}"])
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("report", help="Print per-index Kite and the exchange stitching gaps")
    compile_args = commands.add_parser("build", help="Compile locally transcribed official records")
    compile_args.add_argument("index", choices=FILES)
    compile_args.add_argument("notices", type=Path)
    compile_args.add_argument("periods", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.index, args.notices, args.periods)
    else:
        print(report())
