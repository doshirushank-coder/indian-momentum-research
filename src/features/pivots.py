"""Daily confirmed and developing monthly pivots from the adjusted prices candles."""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import research_only
from src.data._storage import atomic_output

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config/pivots.toml"
INPUT_DIR = ROOT / "data/processed/adjusted/day"
OUTPUT_DIR = ROOT / "data/processed/features/pivots"
TZ = "Asia/Kolkata"
PRICE_COLUMNS = ["high", "low", "close"]
LEVELS = ["P", "R1", "R2", "R3", "R4", "R5", "S1", "S2", "S3", "S4", "S5"]
REGIMES = ["expansion", "contraction", "mixed"]


def _local_dates(values) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(values)
    if dates.tz is not None:
        dates = dates.tz_convert(TZ).tz_localize(None)
    if dates.hasnans:
        raise ValueError("Pivot dates cannot be missing")
    return dates.normalize()


def load_forecast_calendar(path: Path = CONFIG_PATH) -> pd.Series:
    """Map calendar days to the forecast window using published NSE schedules.

    The annual schedule includes announced special sessions such as Muhurat.
    Apply revisions from their known-on date, as of the close of each date.
    Dates without a published baseline are unknown.
    """
    with path.open("rb") as handle:
        config = tomllib.load(handle)
    window = config["forecast_window_sessions"]
    if type(window) is not int or window < 1:
        raise ValueError("forecast_window_sessions must be a positive integer")

    revisions = pd.DataFrame(config.get("revisions", []), columns=["day", "known_on", "session"])
    if not revisions.empty:
        revisions = revisions.sort_values("known_on")
        if revisions.duplicated(["day", "known_on"]).any():
            raise ValueError("Duplicate session revisions")
        if revisions.day.lt(revisions.known_on).any():
            raise ValueError("Session revisions must be known by the affected day")

    windows = []
    for year, schedule in config["calendar"].items():
        days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
        holidays = pd.DatetimeIndex(schedule["holidays"])
        special = pd.DatetimeIndex(schedule.get("special_sessions", []))
        sessions = ((days.day_of_week < 5) & ~days.isin(holidays)) | days.isin(special)
        flags = pd.Series(pd.NA, index=days, dtype="boolean")
        months = days.to_period("M")
        for month in months.unique():
            in_month = months == month
            month_days = days[in_month]
            planned = pd.Series(sessions[in_month], index=month_days)
            updates = revisions[revisions.day.isin(month_days.date)]
            updates_by_day = {
                known_on: list(group.itertuples())
                for known_on, group in updates.groupby(updates.known_on.clip(lower=month_days[0].date()))
            }
            for day in month_days:
                for update in updates_by_day.get(day.date(), ()):
                    planned.loc[pd.Timestamp(update.day)] = update.session
                if day.date() < schedule["known_on"]:
                    continue
                flags.at[day] = planned.loc[planned.index > day].sum() < window
        windows.append(flags)
    return pd.concat(windows).sort_index() if windows else pd.Series(dtype="boolean")


def traditional_pivots(prices: pd.DataFrame) -> pd.DataFrame:
    """TradingView built-in "Traditional" pivots."""
    high, low, close = (prices[column] for column in PRICE_COLUMNS)
    pivot = (high + low + close) / 3
    spread = high - low
    return pd.DataFrame(
        {
            "P": pivot,
            "R1": 2 * pivot - low,
            "R2": pivot + spread,
            "R3": high + 2 * (pivot - low),
            "R4": 3 * pivot + (high - 3 * low),
            "R5": 4 * pivot + (high - 4 * low),
            "S1": 2 * pivot - high,
            "S2": pivot - spread,
            "S3": low - 2 * (high - pivot),
            "S4": 3 * pivot - (3 * high - low),
            "S5": 4 * pivot - (4 * high - low),
        },
        index=prices.index,
    )


def _compare(new: pd.DataFrame, old: pd.DataFrame) -> pd.Series:
    """Classify strict range changes. A tie on either side counts as mixed."""
    resistance = new.R5 - old.R5
    support = new.S5 - old.S5
    expansion = resistance.gt(0) & support.lt(0)
    contraction = resistance.lt(0) & support.gt(0)
    regime = pd.Series(np.select([expansion, contraction], REGIMES[:2], default="mixed"),
                       index=new.index, dtype="string")
    return regime.mask(resistance.isna() | support.isna())


def monthly_pivots(frame: pd.DataFrame, forecast_calendar: pd.Series) -> pd.DataFrame:
    """Compute close-time levels, regimes and streaks for one daily instrument.

    Confirmed levels are fixed throughout the month. Forecast levels update at
    each close. Missing calendar months break the comparison and streak. A
    forecast contraction extends the confirmed streak by one.
    """
    bars = frame.loc[:, ["date", *PRICE_COLUMNS]].copy()
    bars["date"] = _local_dates(bars.date).tz_localize(TZ)
    bars = research_only(bars).sort_values("date", ignore_index=True)
    if bars.date.duplicated().any():
        raise ValueError("Expected one candle per Kolkata date")
    prices = bars[PRICE_COLUMNS].astype(float)
    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("Pivot prices must be finite")
    days = _local_dates(bars.date)
    months = days.to_period("M")
    by_month = prices.groupby(months, sort=False)
    developing = pd.DataFrame({
        "high": by_month.high.cummax(),
        "low": by_month.low.cummin(),
        "close": prices.close,
    })
    forecast = traditional_pivots(developing)

    # Label each month's final forecast with the following month, then compare
    # consecutive calendar months before broadcasting it onto the daily rows.
    month_levels = forecast.groupby(months, sort=False).last()
    month_levels.index += 1
    previous = month_levels.copy(deep=False)
    previous.index += 1
    month_regime = _compare(month_levels, previous.reindex(month_levels.index))

    contracting = month_regime.eq("contraction").fillna(False).astype(bool)
    streak = contracting.groupby((~contracting).cumsum()).cumsum().astype("Int64")
    streak = streak.where(month_regime.notna())
    confirmed = month_levels.reindex(months).reset_index(drop=True)
    confirmed_regime = month_regime.reindex(months).reset_index(drop=True)
    confirmed_streak = streak.reindex(months).reset_index(drop=True)
    forecast_regime = _compare(forecast, confirmed)
    forecast_streak = (confirmed_streak.fillna(0) + 1).where(
        forecast_regime.eq("contraction"), 0
    ).where(forecast_regime.notna())

    use_forecast = forecast_calendar.reindex(days).reset_index(drop=True).astype("boolean")
    entry_regime = confirmed_regime.where(~use_forecast, forecast_regime).where(use_forecast.notna())
    entry_streak = confirmed_streak.where(~use_forecast, forecast_streak).where(use_forecast.notna())
    flags = pd.DataFrame({
        "pivot_in_forecast_window": use_forecast,
        "pp_m_regime": confirmed_regime,
        "ppf_m_regime": forecast_regime,
        "entry_pivot_regime": entry_regime,
        "pp_m_contraction_streak": confirmed_streak,
        "ppf_m_contraction_streak": forecast_streak,
        "entry_pivot_contraction_streak": entry_streak,
        **{f"pivot_{regime}": entry_regime.eq(regime).astype("boolean") for regime in REGIMES},
    })
    return pd.concat([bars[["date"]], confirmed.add_prefix("pp_m_"),
                      forecast.add_prefix("ppf_m_"), flags], axis=1)


def build(input_dir: Path = INPUT_DIR, output_dir: Path = OUTPUT_DIR,
          config_path: Path = CONFIG_PATH) -> tuple[int, int]:
    """Write one feature file per the adjusted prices ISIN and return file and row counts."""
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Pivot output must use a separate directory from the adjusted prices input")
    sources = sorted(input_dir.glob("*.parquet"))
    if not sources:
        raise ValueError(f"No the adjusted prices daily Parquet files in {input_dir}")
    calendar = load_forecast_calendar(config_path)
    rows = 0
    for source in sources:
        prices = pd.read_parquet(source, columns=["date", *PRICE_COLUMNS])
        features = monthly_pivots(prices, calendar)
        with atomic_output(output_dir / source.name) as temporary:
            features.to_parquet(temporary, index=False)
        rows += len(features)
    return len(sources), rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    files, rows = build(args.input_dir, args.output_dir, args.config)
    print(f"Built {files:,} pivot files, {rows:,} daily rows -> {args.output_dir}")


if __name__ == "__main__":
    main()
