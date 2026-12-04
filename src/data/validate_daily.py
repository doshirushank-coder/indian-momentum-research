"""Read-only date integrity check. Run python -m src.data.validate_daily after downloads."""
import argparse
from pathlib import Path

import duckdb


def validate(directory: Path) -> dict:
    files = sorted(directory.glob("*.parquet"))
    if not files:
        raise ValueError(f"No daily files in {directory}")
    with duckdb.connect() as db:
        db.execute("SET TimeZone='Asia/Kolkata'")
        # Validate each physical schema too: a naive timestamp must not silently
        # acquire the timezone of another file in a multi-file scan.
        paths = [str(p) for p in files]
        invalid = db.execute("""
            SELECT file_name FROM parquet_schema(?) WHERE name='date'
            AND duckdb_type <> 'TIMESTAMP WITH TIME ZONE'
        """, [paths]).fetchall()
        if invalid:
            raise ValueError(f"Timezone missing on daily timestamps: {invalid[:10]}")
        counts = db.execute("""
            SELECT filename, count(*) AS n, count(DISTINCT date::DATE) AS dates,
                   count(*) FILTER (WHERE date <> date_trunc('day', date) OR date IS NULL) AS invalid
            FROM read_parquet(?, filename=true) GROUP BY filename
        """, [paths]).fetchall()
    failures = [(p, n - days, bad) for p, n, days, bad in counts if n != days or bad]
    if failures:
        raise ValueError(f"{directory}: (file, duplicate/null dates, non-midnight/null stamps): {failures}")
    return {"files": len(files), "rows": sum(n for _, n, _, _ in counts)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directories", nargs="*", type=Path, default=[
        Path("data/raw/day"), Path("data/raw/bhavcopy_day"), Path("data/processed/day")])
    for directory in cli.parse_args().directories:
        print(directory, validate(directory))
