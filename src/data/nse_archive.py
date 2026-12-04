"""Download NSE public archive files: security-wise price bands and the corporate-action (Bc) files.

    python -m src.data.nse_archive bands     # sec_list_DDMMYYYY.csv, 2019-12-30 → last completed session
    python -m src.data.nse_archive actions   # Bc*.csv from the PR zips, 2011 → last completed session

Resumable (cached files and recorded 404s are skipped), at most one request per second by default.
The actions run also keeps each zip's ffix*.csv (index constituents with weights) when present. Any error other
than a 404 (e.g. a block or throttling) stops the run cleanly; rerun later to resume. Approved
2026-11-27. Only the Bc CSV is kept from each PR zip (the zips are ~0.4 MB each).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import requests

from src.data._storage import atomic_output
from src.data._storage import last_closed_date as _last_closed_date

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = "https://nsearchives.nseindia.com"
BANDS_DIR = ROOT / "data/raw/price_bands"
ACTIONS_DIR = ROOT / "data/raw/nse_corporate_actions"
BANDS_START = date(2019, 12, 30)
ACTIONS_START = date(2011, 1, 1)


def band_url(day: date) -> str:
    return f"{ARCHIVE}/content/equities/sec_list_{day:%d%m%Y}.csv"


def pr_url(day: date) -> str:
    return f"{ARCHIVE}/archives/equities/bhavcopy/pr/PR{day:%d%m%y}.zip"


def _missing(directory: Path) -> set[str]:
    path = directory / "unavailable_dates.json"
    return set(json.loads(path.read_text())) if path.exists() else set()


def _save_missing(directory: Path, missing: set[str]) -> None:
    with atomic_output(directory / "unavailable_dates.json") as tmp:
        tmp.write_text(json.dumps(sorted(missing)) + "\n")


def fetch(kind: str, start: date | None = None, end: date | None = None, session=None, pause: float = 1.0,
          *, directory: Path | None = None, pr_directory: Path | None = None, retry_missing=False) -> dict:
    directory = directory or (BANDS_DIR if kind == "bands" else ACTIONS_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    start = start or (BANDS_START if kind == "bands" else ACTIONS_START)
    end = end or _last_closed_date()
    missing = _missing(directory)
    session = session or requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0"
    counts = {"downloaded": 0, "cached": 0, "unavailable": 0}
    day = start
    while day <= end:
        key = day.isoformat()
        target = directory / (f"sec_list_{day:%Y%m%d}.csv" if kind == "bands" else f"bc_{day:%Y%m%d}.csv")
        if target.exists() and (pr_directory is None or (pr_directory / f"PR{day:%d%m%y}.zip").is_file()):
            counts["cached"] += 1
        elif key in missing and not retry_missing:
            counts["unavailable"] += 1
        else:
            time.sleep(pause)
            response = session.get(band_url(day) if kind == "bands" else pr_url(day), timeout=30,
                                   allow_redirects=False)
            if response.status_code == 404:
                missing.add(key); _save_missing(directory, missing); counts["unavailable"] += 1
            elif response.status_code != 200:
                raise RuntimeError(f"{day}: HTTP {response.status_code}; stopped (rerun later to resume)")
            else:
                content = response.content
                if kind == "actions":
                    with zipfile.ZipFile(io.BytesIO(content)) as z:
                        names = [n for n in z.namelist() if n.lower().startswith("bc") and n.lower().endswith(".csv")]
                        if pr_directory is not None:
                            if len(names) != 1:
                                raise ValueError(f"{day}: expected one Bc file in PR archive")
                            with atomic_output(pr_directory / f"PR{day:%d%m%y}.zip") as tmp:
                                tmp.write_bytes(content)
                        content = z.read(names[0]) if names else b""
                        # Also keep the index-constituent file (ffix*, e.g. NIFTY 50 members) when present (the benchmark indices).
                        ffix = [n for n in z.namelist() if n.lower().startswith("ffix") and n.lower().endswith(".csv")]
                        if ffix:
                            with atomic_output(directory / f"ffix_{day:%Y%m%d}.csv") as tmp:
                                tmp.write_bytes(z.read(ffix[0]))
                with atomic_output(target) as tmp:
                    tmp.write_bytes(content)
                if key in missing:
                    missing.remove(key)
                    _save_missing(directory, missing)
                counts["downloaded"] += 1
        day += timedelta(days=1)
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["bands", "actions"])
    parser.add_argument("--pause", type=float, default=1.0, help="seconds between requests (default 1)")
    args = parser.parse_args(argv)
    try:
        print(args.kind, fetch(args.kind, pause=args.pause))
    except (RuntimeError, requests.RequestException, zipfile.BadZipFile) as error:
        print(f"{args.kind}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
