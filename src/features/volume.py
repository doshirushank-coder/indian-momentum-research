"""Daily close-time the volume features on one the adjusted prices equity series.

Flags use nullable booleans: unavailable observations are pd.NA. Dates in the
optional base_start column are the start of the base known at that row's close.
"""
from __future__ import annotations

import argparse
import tomllib
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import research_only
from src.data._storage import atomic_output
from src.features.ta import atr, sma, wma

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config/volume.toml"
INPUT_DIR = ROOT / "data/processed/adjusted/day"
OUTPUT_DIR = ROOT / "data/processed/features/volume/day"
BAR_COLUMNS = ["date", "high", "low", "close", "volume", "volume_warmup", "bad_price"]


@dataclass(frozen=True)
class VolumeSettings:
    pocket_pivot_days: int
    pocket_pivot_close_sma_days: int
    pocket_pivot_min_vol_vs_avg: float
    volume_average_days: int
    relative_volume_days: int
    up_down_days: int
    dry_up_max_rvol: float
    strong_red_min_rvol: float
    strong_red_days: tuple[int, ...]
    year_days: int
    shakeout_wma_days: int
    atr_days: int
    fake_breakout_atr_multiple: float
    fake_breakout_max_rvol: float
    # Base: starts at the swing top = highest high of the last `base_lookback`
    # bars, lasts at least `base_min_bars` bars (top to today, inclusive) and every close since the top stays within
    # `base_max_depth` below the top's high. 0 disables (base_start then only comes from the input).
    base_lookback: int = 0
    base_min_bars: int = 8
    base_max_depth: float = 0.12

    def __post_init__(self) -> None:
        windows = (self.pocket_pivot_days, self.volume_average_days, self.relative_volume_days,
                   self.up_down_days, self.year_days, self.shakeout_wma_days, self.atr_days,
                   *self.strong_red_days)
        if any(type(days) is not int or days < 1 for days in windows) or self.year_days < 2:
            raise ValueError("Volume windows must be positive integers, with year_days at least two")
        if type(self.pocket_pivot_close_sma_days) is not int or self.pocket_pivot_close_sma_days < 0:
            raise ValueError("Pocket-pivot SMA length must be a nonnegative integer")
        thresholds = (self.pocket_pivot_min_vol_vs_avg, self.dry_up_max_rvol, self.strong_red_min_rvol,
                      self.fake_breakout_atr_multiple, self.fake_breakout_max_rvol)
        if any(not isfinite(value) or value < 0 for value in thresholds):
            raise ValueError("Volume thresholds must be finite and nonnegative")
        if type(self.base_lookback) is not int or self.base_lookback < 0 or type(self.base_min_bars) is not int \
                or self.base_min_bars < 1 or not 0 <= self.base_max_depth < 1:
            raise ValueError("Base settings: lookback >= 0, min bars >= 1, depth in [0, 1)")
        if len(set(self.strong_red_days)) != len(self.strong_red_days):
            raise ValueError("Strong-red look-backs must be distinct")


def load_settings(path: Path = CONFIG_PATH) -> VolumeSettings:
    with path.open("rb") as handle:
        settings = tomllib.load(handle)["volume"]
    settings["strong_red_days"] = tuple(settings["strong_red_days"])
    return VolumeSettings(**settings)


def _flag(condition: pd.Series, available: pd.Series) -> pd.Series:
    return condition.astype("boolean").where(available)


def _recent_flag(flags: pd.Series, window: int) -> pd.Series:
    values = flags.astype(float)
    # A known hit establishes presence even if other rows in the window are unknown.
    hits = values.rolling(window, min_periods=1).max().eq(1)
    complete = values.rolling(window, min_periods=window).count().eq(window)
    return _flag(hits, hits | complete)


def base_start(bars: pd.DataFrame, lookback: int, min_bars: int, max_depth: float) -> pd.Series:
    """Point-in-time base start for each row (NaT when there is no base), using bars up to that row only.

    Swing top = the highest high of the last `lookback` bars (the latest one on ties). The base runs from the top to
    today; it needs at least `min_bars` bars and every close since the top >= (1 - max_depth) x the top's high.
    """
    high = bars.high.to_numpy(float)
    close = bars.close.to_numpy(float)
    n = len(high)
    if n == 0:
        return pd.Series(pd.NaT, index=bars.index, dtype=bars.date.dtype)
    from numpy.lib.stride_tricks import sliding_window_view as windows
    h = windows(np.r_[np.full(lookback - 1, -np.inf), np.where(np.isfinite(high), high, -np.inf)], lookback)
    c = windows(np.r_[np.full(lookback - 1, np.inf), np.where(np.isfinite(close), close, np.inf)], lookback)
    back = h[:, ::-1].argmax(axis=1)                         # bars from today back to the latest highest high
    lowest = np.minimum.accumulate(c[:, ::-1], axis=1)[np.arange(n), back]   # lowest close from the top to today
    top = h[np.arange(n), lookback - 1 - back]
    ok = np.isfinite(top) & (back + 1 >= min_bars) & (lowest >= (1 - max_depth) * top)
    start = bars.date.to_numpy()[np.arange(n) - back]
    return pd.Series(start, index=bars.index).where(ok)


def _in_base(flags: pd.Series, dates: pd.Series, starts: pd.Series) -> pd.Series:
    """Whether a flag occurred from the row's supplied base start through today."""
    # Compare local calendar dates, accepting naive date labels or aware timestamps.
    dates = pd.to_datetime(dates).dt.normalize()
    starts = pd.to_datetime(starts)
    if starts.dt.tz is not None:
        starts = starts.dt.tz_convert(dates.dt.tz) if dates.dt.tz else starts.dt.tz_localize(None)
    elif dates.dt.tz is not None:
        starts = starts.dt.tz_localize(dates.dt.tz)
    starts = starts.dt.normalize()
    known = starts.notna()
    if starts.gt(dates).any():
        raise ValueError("base_start must be at or before its observation date")

    left = dates.searchsorted(starts.where(known, dates))
    right = np.arange(1, len(dates) + 1)
    hits = np.r_[0, flags.fillna(False).to_numpy(dtype=int).cumsum()]
    missing = np.r_[0, flags.isna().to_numpy(dtype=int).cumsum()]
    found = pd.Series(hits[right] > hits[left], index=flags.index)
    complete = (missing[right] == missing[left]) & starts.ge(dates.iloc[0])
    return _flag(found, known & (found | complete))


def compute_volume_features(frame: pd.DataFrame, settings: VolumeSettings | None = None) -> pd.DataFrame:
    """Compute features for one daily equity series, retaining only research dates."""
    cfg = settings if settings is not None else load_settings()
    bars = research_only(frame).sort_values("date", ignore_index=True)
    if bars.empty or bars.date.isna().any() or bars.date.dt.normalize().duplicated().any():
        raise ValueError("Expected nonempty daily bars with one row per research date")
    if "base_start" not in bars and cfg.base_lookback:
        bars["base_start"] = base_start(bars, cfg.base_lookback, cfg.base_min_bars, cfg.base_max_depth)

    close = bars.close.astype(float)
    volume = bars.volume.astype(float).where(np.isfinite(bars.volume) & bars.volume.ge(0))
    good_price = np.isfinite(close) & close.gt(0) & ~bars.bad_price
    prev = close.shift()
    comparable = good_price & good_price.shift(fill_value=False)
    up = close.gt(prev)
    down = close.lt(prev)
    volume_today = volume.gt(0) & ~bars.volume_warmup
    rel_volume = volume / sma(volume, cfg.relative_volume_days).where(lambda avg: avg.gt(0))
    rel_avg = volume / sma(volume, cfg.volume_average_days).where(lambda avg: avg.gt(0))

    day_known = comparable & volume.notna()
    down_volume = volume.where(down, 0).where(day_known)
    up_volume = volume.where(up, 0).where(day_known)
    largest_down = down_volume.shift().rolling(cfg.pocket_pivot_days).max()
    pocket_pivot = up & volume.gt(largest_down)
    pocket_known = comparable & largest_down.notna()
    if cfg.pocket_pivot_close_sma_days:
        close_sma = sma(close, cfg.pocket_pivot_close_sma_days)
        pocket_pivot &= close.gt(close_sma)
        pocket_known &= close_sma.notna()
    if cfg.pocket_pivot_min_vol_vs_avg:
        pocket_pivot &= rel_avg.ge(cfg.pocket_pivot_min_vol_vs_avg)
        pocket_known &= rel_avg.notna()

    direction_known = comparable & rel_volume.notna()
    dry_red = _flag(down & rel_volume.le(cfg.dry_up_max_rvol), direction_known & volume_today)
    strong_red = _flag(down & rel_volume.ge(cfg.strong_red_min_rvol), direction_known & volume_today)
    rolling_down = down_volume.rolling(cfg.up_down_days).sum()
    max_year = volume.shift().rolling(cfg.year_days - 1).max()
    max_history = volume.cummax().ffill().shift()

    average = wma(close, cfg.shakeout_wma_days)
    atr_pct = atr(bars.high, bars.low, close, cfg.atr_days) / close
    move = close / prev - 1

    out = bars[["date"]].copy()
    out["vol_vs_avg50"] = rel_avg.where(volume_today)
    out["relative_volume"] = rel_volume.where(volume_today)
    out["pp_signal"] = _flag(pocket_pivot, pocket_known & volume_today)
    out["up_down_volume_ratio"] = (
        up_volume.rolling(cfg.up_down_days).sum() / rolling_down.where(rolling_down.gt(0))
    ).where(volume_today)
    out["up_day_count"] = (up & volume.gt(0)).where(day_known).rolling(cfg.up_down_days).sum().where(
        volume_today
    ).astype("Int64")
    out["dry_up_red_day"] = dry_red
    out["strong_red_day"] = strong_red
    for window in cfg.strong_red_days:
        out[f"strong_red_last_{window}"] = _recent_flag(strong_red, window).where(volume_today)

    for name, flags in (("dry_up_in_base", dry_red), ("strong_red_in_base", strong_red)):
        out[name] = (
            _in_base(flags, bars.date, bars.base_start).where(volume_today)
            if "base_start" in bars else pd.Series(pd.NA, index=bars.index, dtype="boolean")
        )
    out["in_base"] = (bars.base_start.notna().astype("boolean") if "base_start" in bars
                      else pd.Series(pd.NA, index=bars.index, dtype="boolean"))
    out["volume_high_year"] = _flag(volume.gt(max_year), volume_today & max_year.notna())
    out["volume_high_ever"] = _flag(volume.gt(max_history), volume_today & max_history.notna())
    out["shakeout_day"] = _flag(
        bars.low.lt(average) & close.gt(average), good_price & bars.low.notna() & average.notna()
    )
    out["fake_breakout_day"] = _flag(
        up & move.gt(cfg.fake_breakout_atr_multiple * atr_pct) & rel_volume.le(cfg.fake_breakout_max_rvol),
        direction_known & volume_today & atr_pct.notna(),
    )
    return out


def build(input_dir: Path = INPUT_DIR, output_dir: Path = OUTPUT_DIR,
          settings: VolumeSettings | None = None) -> tuple[int, int]:
    """Build one feature Parquet per adjusted daily equity ISIN.

    Input files may carry a point-in-time base_start column for base flags.
    """
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Volume output must use a separate directory from the input")
    paths = sorted(input_dir.glob("*.parquet"))
    if not paths:
        raise ValueError(f"No adjusted daily Parquet files in {input_dir}")
    cfg = settings if settings is not None else load_settings()
    rows = 0
    for path in paths:
        with pq.ParquetFile(path) as source:
            columns = BAR_COLUMNS
            if "base_start" in source.schema_arrow.names:
                columns = [*columns, "base_start"]
            bars = source.read(columns=columns).to_pandas()
        features = compute_volume_features(bars, cfg)
        with atomic_output(output_dir / path.name) as temporary:
            features.to_parquet(temporary, index=False)
        rows += len(features)
    return len(paths), rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    files, rows = build(args.input_dir, args.output_dir, load_settings(args.config))
    print(f"Wrote {rows:,} daily volume feature rows for {files:,} ISINs to {args.output_dir}")


if __name__ == "__main__":
    main()
