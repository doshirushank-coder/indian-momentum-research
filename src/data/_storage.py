"""Shared local snapshot storage for the data commands."""

from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo


INSTRUMENTS_PATH = Path(__file__).resolve().parents[2] / "data/raw/instruments.parquet"


def last_closed_date(now: datetime | None = None) -> date:
    now = now if now is not None else datetime.now(ZoneInfo("Asia/Kolkata"))
    return now.date() if (now.hour, now.minute) >= (15, 30) else now.date() - timedelta(days=1)


def kolkata_date() -> date:
    return datetime.now(ZoneInfo("Asia/Kolkata")).date()


@contextmanager
def atomic_output(path: Path):
    """Stage a file alongside its destination and publish it on success."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary_path = Path(file.name)
    try:
        yield temporary_path
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
