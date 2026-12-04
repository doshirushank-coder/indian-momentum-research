"""Build the adjusted prices daily and weekly research candles offline from the data cleaning outputs."""
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.config import RESEARCH_CUTOFF, research_only
from src.data._storage import atomic_output
from src.data.quality import weekly_bars
from src.data.stitch import OHLC, TZ

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DAY = ROOT / "data/processed/clean/day"
ADJUSTED = ROOT / "data/processed/adjusted"
ACTIONS = ROOT / "results/actions_checked.csv"
REPORT = ROOT / "results/adjusted_report.md"

SHARE_ACTIONS = {
    "bonus": r"bonus|\bbon(?=\b|\d)",
    "split": r"split|splt|sub.?div|\bfvs",
    "consolidation": r"consolidat",
}
PRICE_ACTION = r"rights?|schemes?|demerger|amalgamation|capital reduction"


def read_share_events(path):
    """Read the data cleaning calendar matches keyed by ISIN and first observed session.

    the data cleaning already resolves calendar identity and dates across gaps. Count duplicate
    filings once and prefer combined terms over their overlapping components.
    """
    actions = pd.read_csv(path, usecols=["isin", "date", "ex_date", "subject", "terms_factor"],
                          dtype={"terms_factor": float})
    for column in ("date", "ex_date"):
        actions[column] = pd.to_datetime(actions[column], utc=True).dt.tz_convert(TZ)
        actions = research_only(actions, column)
    actions = actions.loc[np.isfinite(actions.terms_factor) & actions.terms_factor.gt(0)]
    events = defaultdict(dict)
    for (isin, day, _), rows in actions.groupby(["isin", "date", "ex_date"]):
        by_kind = defaultdict(set)
        for subject, factor in zip(rows.subject.fillna("").str.lower(), rows.terms_factor):
            if re.search(PRICE_ACTION, subject):
                continue
            kinds = frozenset(kind for kind, pattern in SHARE_ACTIONS.items() if re.search(pattern, subject))
            if kinds:
                by_kind[kinds].add(factor)
        covered = set()
        product = 1.0
        for kinds in sorted(by_kind, key=lambda group: (-len(group), sorted(group))):
            if kinds <= covered:
                continue
            factors = by_kind[kinds]
            if kinds & covered or len(factors) != 1:
                # Ambiguous terms cannot justify a share-unit conversion.
                product = 1.0
                break
            product *= next(iter(factors))
            covered.update(kinds)
        if product != 1.0:
            events[isin][day] = events[isin].get(day, 1.0) * product
    return dict(events)


def adjusted_daily(frame: pd.DataFrame, share_events=None) -> pd.DataFrame:
    """Chain the data cleaning returns to the latest research close and convert share units.

    On valid candles the total OHLC multiplier is share_factor * price_factor.
    Only the share factor is inverted for volume. Invalid candles carry the
    chained close as a flat candle and retain the data cleaning bad_price flag.
    """
    bars = research_only(frame).sort_values("date", ignore_index=True)
    if bars.empty or bars.date.duplicated().any():
        raise ValueError("Expected a nonempty daily series with unique research dates")
    close = bars.close.to_numpy(dtype=float)
    if not np.isfinite(close[-1]) or close[-1] <= 0:
        raise ValueError("Latest research close must be finite and positive")

    returns = bars.clean_return.to_numpy(dtype=float, na_value=np.nan)
    usable = np.isfinite(returns) & (returns > -1) & ~bars.excluded_return.to_numpy(dtype=bool)
    growth = 1 + np.where(usable, returns, 0)
    chained = np.empty(len(bars))
    chained[-1] = close[-1]
    chained[-2::-1] = close[-1] / np.cumprod(growth[:0:-1])

    share_factor = np.ones(len(bars))
    if share_events:
        event_factors = bars.date.map(share_events).where(bars.excluded_return, 1).fillna(1)
        share_factor[-2::-1] = np.cumprod(event_factors.to_numpy()[:0:-1])
    total = np.divide(chained, close, out=np.full_like(chained, np.nan),
                      where=np.isfinite(close) & (close > 0))
    # Normalize around close first so ties with the high or low stay exact.
    prices = bars[OHLC].div(bars.close.where(np.isfinite(total)), axis=0).mul(chained, axis=0)
    invalid = bars.bad_price.to_numpy(dtype=bool)
    prices.loc[invalid, OHLC] = np.repeat(chained[invalid, None], len(OHLC), axis=1)
    prices["close"] = chained
    bars[OHLC] = prices
    bars["volume"] = bars.volume / share_factor
    bars["share_factor"] = share_factor
    bars["price_factor"] = total / share_factor
    return bars


def build(input_dir=CLEAN_DAY, output_dir=ADJUSTED, actions_path=ACTIONS, report_path=REPORT):
    """Write one daily and one weekly file per the data cleaning ISIN and summarize the run."""
    paths = sorted(input_dir.glob("*.parquet"))
    if not paths:
        raise ValueError(f"No the data cleaning daily Parquet files in {input_dir}")
    for interval in ("day", "week"):
        if (output_dir / interval).resolve() == input_dir.resolve():
            raise ValueError("Adjusted output must use a separate directory from the data cleaning input")

    events = read_share_events(actions_path)
    days = weeks = share_days = excluded = invalid = undefined = 0
    latest = None
    for path in paths:
        daily = adjusted_daily(pd.read_parquet(path), events.get(path.stem))
        weekly = weekly_bars(daily)
        for interval, bars in (("day", daily), ("week", weekly)):
            with atomic_output(output_dir / interval / path.name) as temporary:
                bars.to_parquet(temporary, index=False)
        days += len(daily)
        weeks += len(weekly)
        share_days += int(daily.share_factor.ne(daily.share_factor.shift()).iloc[1:].sum())
        excluded += int(daily.excluded_return.sum())
        invalid += int(daily.bad_price.sum())
        undefined += int(daily.price_factor.isna().sum())
        last = daily.date.iloc[-1].date()
        latest = last if latest is None else max(latest, last)
    with atomic_output(report_path) as temporary:
        temporary.write_text(
            f"# the adjusted prices OHLC build\n\n"
            f"Built all **{len(paths):,} ISINs** from the data cleaning through {latest} "
            f"(research cutoff {RESEARCH_CUTOFF}).\n\n"
            f"| Measure | Count |\n|---|---:|\n"
            f"| Daily candles | {days:,} |\n"
            f"| Completed weekly candles | {weeks:,} |\n"
            f"| the data cleaning excluded-return days | {excluded:,} |\n"
            f"| Excluded days with a documented share-unit conversion | {share_days:,} |\n"
            f"| Flagged invalid the data cleaning candles carried as flat candles | {invalid:,} |\n"
            f"| Undefined price factors due to unusable the data cleaning closes | {undefined:,} |\n\n"
            "Each ISIN is anchored to its last the data cleaning close. Missing and excluded returns carry the prior "
            "close. The adjustment uses the data cleaning matched calendar terms on excluded dates and applies each "
            "share conversion to earlier candles. On valid daily rows, OHLC is multiplied by "
            "`share_factor × price_factor` and volume is divided by `share_factor`. Adjusted "
            "close × volume equals the data cleaning close × volume times the residual `price_factor`. "
            "Use the native series for rupee filters and liquidity. Back-adjusted levels incorporate "
            "later events.\n\n"
            "Flat candles on flagged invalid dates preserve the close chain. Treat their execution prices "
            "as unavailable. Weekly bars follow the data cleaning completed Friday buckets and carry the weekly "
            "`bad_price` flag if any constituent candle was flagged.\n\n"
            "Rebuild offline with `python -m src.data.adjusted`.\n",
            encoding="utf-8",
        )
    print(f"Built {len(paths):,} ISINs, {days:,} daily candles and {weeks:,} weekly candles -> {report_path}")


if __name__ == "__main__":
    build()
