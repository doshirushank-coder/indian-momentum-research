"""Download the Kite instrument master and look up instrument tokens."""

import sys
from pathlib import Path
from shutil import copyfile

import pandas as pd

from src.data import kite_client
from src.data._storage import INSTRUMENTS_PATH, atomic_output, kolkata_date

EXCHANGES = ("NSE", "BSE")


class InstrumentDownloadError(RuntimeError):
    """A download failure with a message safe to display in the terminal."""


def download_instruments(path: Path = INSTRUMENTS_PATH) -> int:
    """Save the dated and latest NSE and BSE snapshots and return the row count."""
    dated_path = path.with_name(f"{path.stem}_{kolkata_date():%Y-%m-%d}{path.suffix}")
    kite = kite_client.get_client()
    rows = []
    for exchange in EXCHANGES:
        try:
            exchange_rows = kite.instruments(exchange)
        except Exception:
            # Kite errors can include raw response bodies.
            raise InstrumentDownloadError(
                f"Could not download the {exchange} instrument list."
            ) from None
        if not exchange_rows:
            raise InstrumentDownloadError(f"Kite returned an empty {exchange} instrument list.")
        rows.extend(exchange_rows)

    instruments = pd.DataFrame.from_records(rows)
    if "expiry" in instruments:
        # Kite returns date objects for dated instruments and empty strings otherwise.
        instruments["expiry"] = pd.to_datetime(instruments["expiry"])

    with atomic_output(path) as latest:
        instruments.to_parquet(latest, engine="pyarrow", index=False)
        with atomic_output(dated_path) as dated:
            copyfile(latest, dated)

    return len(instruments)


def lookup_instrument_token(qualified_symbol: str, path: Path = INSTRUMENTS_PATH) -> int:
    """Return a local token for an exact EXCHANGE:SYMBOL match or raise KeyError."""
    exchange, _, symbol = qualified_symbol.partition(":")
    if not exchange.strip() or not symbol.strip() or ":" in symbol:
        raise ValueError("Expected an instrument in EXCHANGE:SYMBOL format.")

    matches = pd.read_parquet(
        path,
        engine="pyarrow",
        columns=["instrument_token"],
        filters=[("exchange", "==", exchange), ("tradingsymbol", "==", symbol)],
    )
    if matches.empty:
        raise KeyError(qualified_symbol)
    if len(matches) > 1:
        raise ValueError(f"Multiple instruments match {qualified_symbol!r}.")
    return int(matches["instrument_token"].iat[0])


def main() -> int:
    try:
        count = download_instruments(INSTRUMENTS_PATH)
    except (kite_client.KiteLoginError, InstrumentDownloadError) as error:
        print(error, file=sys.stderr)
        return 1
    except OSError:
        print(f"Could not write {INSTRUMENTS_PATH}.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Instrument download cancelled.", file=sys.stderr)
        return 130
    print(f"Saved {count} instruments to {INSTRUMENTS_PATH}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
