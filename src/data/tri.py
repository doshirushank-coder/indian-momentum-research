"""NIFTY 50 / 500 / Midcap 150 / Smallcap 250 Total Return Index (TRI) from niftyindices.com (the benchmark indices).

    python -m src.data.tri                      # all indices, 2011 → last completed session, one request per index per year
    python -m src.data.tri "NIFTY MIDCAP 150"   # only the named indices

Source: niftyindices.com historical data, endpoint /BackPage/getTotalReturnIndexString (found in the
site's IISLComponet.js, 2026-11-27). Returns gross TRI ("TotalReturnsIndex") and net TRI ("NTR_Value").
Saved to data/raw/tri/<INDEX>.parquet (date, tri, ntr). Polite: 1.5 s between requests; any non-200
stops the run.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from src.data._storage import atomic_output
from src.data.download import _last_closed_date

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/raw/tri"
SITE = "https://www.niftyindices.com"
INDICES = ["NIFTY 50", "NIFTY 500", "NIFTY MIDCAP 150", "NIFTY SMALLCAP 250"]
START = date(2011, 1, 1)


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    s.get(f"{SITE}/reports/historical-data", timeout=30)
    return s


def fetch_range(session, index: str, start: date, end: date) -> pd.DataFrame:
    info = f"{{'name':'{index}','startDate':'{start:%d-%b-%Y}','endDate':'{end:%d-%b-%Y}','indexName':'{index}'}}"
    r = session.post(f"{SITE}/BackPage/getTotalReturnIndexString", data=json.dumps({"cinfo": info}), timeout=60,
                     headers={"Content-Type": "application/json; charset=utf-8", "X-Requested-With": "XMLHttpRequest",
                              "Origin": SITE, "Referer": f"{SITE}/reports/historical-data"})
    if r.status_code != 200:
        raise RuntimeError(f"{index} {start}..{end}: HTTP {r.status_code}")
    rows = r.json()
    if isinstance(rows, dict) and "d" in rows:
        rows = json.loads(rows["d"])
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["date", "tri", "ntr"])
    return pd.DataFrame({
        "date": pd.to_datetime(frame["Date"], format="%d %b %Y").dt.tz_localize("Asia/Kolkata"),
        "tri": pd.to_numeric(frame["TotalReturnsIndex"].astype(str).str.replace(",", ""), errors="coerce"),
        "ntr": pd.to_numeric(frame.get("NTR_Value", pd.Series(dtype=str)).astype(str).str.replace(",", ""), errors="coerce"),
    })


def download(end: date | None = None, pause: float = 1.5, indices=None) -> dict:
    end = end or _last_closed_date()
    OUT.mkdir(parents=True, exist_ok=True)
    session = _session()
    counts = {}
    for index in indices or INDICES:
        parts = []
        for year in range(START.year, end.year + 1):
            time.sleep(pause)
            parts.append(fetch_range(session, index, max(START, date(year, 1, 1)), min(end, date(year, 12, 31))))
        frame = (pd.concat(parts).dropna(subset=["tri"]).drop_duplicates("date").sort_values("date")
                 .reset_index(drop=True))
        with atomic_output(OUT / f"{index}.parquet") as tmp:
            frame.to_parquet(tmp, index=False)
        counts[index] = len(frame)
    return counts


def main() -> int:
    try:
        names = sys.argv[1:]
        unknown = set(names) - set(INDICES)
        if unknown:
            raise ValueError(f"Unknown index: {sorted(unknown)}")
        print(download(indices=names or None))
    except (RuntimeError, requests.RequestException, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
