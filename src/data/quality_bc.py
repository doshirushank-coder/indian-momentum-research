"""The data cleaning calendar gaps filled from NSE's corporate-action (Bc) files in the PR zips (src.data.nse_archive).

    python -m src.data.quality_bc     # writes results/action_calendar_bc.csv

Only capital actions (bonus, split, rights, consolidation, demerger, scheme, capital reduction,
amalgamation) that main the data cleaning calendar (`results/action_calendar.csv`) lacks for that ISIN within
±3 days are written. Symbols map to ISINs with NSE's bhavcopy on or before the ex-date. Bc purposes are
abbreviated ("BON 1:1/SPLIT RS10 TO RS2", "FVS RS.5TORE.1"), so they are normalised before the shared
`price_factor` parser; anything it can't parse exactly gets no factor (the data cleaning then excludes, never guesses).
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import pandas as pd

from src.data.quality_actions import ACTION, price_factor

ROOT = Path(__file__).resolve().parents[2]
BC_DIR = ROOT / "data/raw/nse_corporate_actions"
SESSIONS = ROOT / "data/processed/nse_sessions.parquet"
MAIN = ROOT / "results/action_calendar.csv"
OUT = ROOT / "results/action_calendar_bc.csv"
CAPITAL = ACTION + r"|bon\b|fvs|splt|sub-?div"


def normalise_purpose(text: str) -> str:
    t = " " + text.lower() + " "
    t = re.sub(r"\bbon\b|\bbon(?=\s*\d)", "bonus ", t)
    t = re.sub(r"\bfv\s*split\b|\bfvsplit\b|\bfvs\b|\bsplt\b|\bsplit\b", " split ", t)
    t = re.sub(r"(\d)\s*to\s*(?=r[se]\b|r[se]\.|r[se]\d|\d)", r"\1 to ", t)   # "10TORS.2", "10TORE1"
    t = re.sub(r"\bto(?=r[se])", "to ", t)
    # "split 10 to 5" (no currency): add "rs" so the shared parser reads it.
    t = re.sub(r"split\s*(?:frm|from)?\s*(\d)", r"split rs \1", t)
    t = re.sub(r"\bto\s*(\d)", r"to rs \1", t)
    return re.sub(r"\s+", " ", t).strip()


def bc_factor(purpose: str):
    return price_factor(normalise_purpose(purpose))


DATE_OR_BLANK = re.compile(r"^\s*(\d{2}/\d{2}/\d{4})?\s*$")
DATES = ["RECORD_DT", "BC_STRT_DT", "BC_END_DT", "EX_DT", "ND_STRT_DT", "ND_END_DT"]


def parse_bc_file(path: Path) -> pd.DataFrame:
    """Parse one Bc file. Newer files have commas inside the security name or the purpose, so each row is
    split by position: SERIES, SYMBOL, SECURITY (may hold commas), six date-or-blank fields, PURPOSE (rest)."""
    lines = path.read_text(encoding="cp1252").splitlines()
    if not lines:
        return pd.DataFrame()
    header = [h.strip().upper() for h in lines[0].split(",")]
    if header[:2] != ["SERIES", "SYMBOL"] or "PURPOSE" not in header or "EX_DT" not in header:
        return pd.DataFrame()
    rows = []
    for line in lines[1:]:
        parts = next(csv.reader([line]))
        if len(parts) < 10:
            continue
        for k in range(0, len(parts) - 9 + 1):          # commas inside SECURITY
            dates = parts[3 + k:9 + k]
            if len(dates) == 6 and all(DATE_OR_BLANK.match(d) for d in dates):
                rows.append([parts[0], parts[1], ",".join(parts[2:3 + k]), *dates, ",".join(parts[9 + k:])])
                break
    return pd.DataFrame(rows, columns=["SERIES", "SYMBOL", "SECURITY", *DATES, "PURPOSE"])


def read_bc(directory: Path = BC_DIR) -> pd.DataFrame:
    frames = [parse_bc_file(path) for path in sorted(directory.glob("bc_*.csv")) if path.stat().st_size >= 50]
    bc = pd.concat([f for f in frames if len(f)], ignore_index=True)
    for column in bc.columns:
        bc[column] = bc[column].astype(str).str.strip()
    bc["date"] = pd.to_datetime(bc.EX_DT, format="%d/%m/%Y", errors="coerce")
    bc = bc.dropna(subset=["date"]).drop_duplicates(["SYMBOL", "date", "PURPOSE"])
    return bc[bc.PURPOSE.str.contains(CAPITAL, case=False, regex=True)]


def build(bc: pd.DataFrame, sessions: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    s = sessions[["date", "symbol", "isin"]].astype({"symbol": str, "isin": str})
    s = s.assign(date=s.date.dt.tz_localize(None).astype("datetime64[ns]")).sort_values("date")
    left = bc.assign(date=bc.date.astype("datetime64[ns]")).sort_values("date")
    mapped = pd.merge_asof(left, s.rename(columns={"symbol": "SYMBOL"}), on="date", by="SYMBOL", direction="backward")
    mapped = mapped.dropna(subset=["isin"])
    known = main.dropna(subset=["isin"]).assign(date=pd.to_datetime(main.date))
    def already(row):
        x = known[known["isin"] == row["isin"]]
        return bool(((x.date - row["date"]).abs() <= pd.Timedelta(days=3)).any())
    mapped = mapped[~mapped.apply(already, axis=1)]
    return pd.DataFrame({"isin": mapped["isin"], "symbol": mapped.SYMBOL, "date": mapped.date.dt.date,
                         "subject": mapped.PURPOSE, "url": "nse_pr_bc", "factor": mapped.PURPOSE.map(bc_factor)})


def main() -> None:
    sessions = pd.read_parquet(SESSIONS, columns=["date", "symbol", "isin"])
    out = build(read_bc(), sessions, pd.read_csv(MAIN))
    out.to_csv(OUT, index=False)
    print(f"{len(out):,} Bc capital actions added to the data cleaning calendar ({out.factor.notna().sum():,} with a share factor) -> {OUT}")


if __name__ == "__main__":
    main()
