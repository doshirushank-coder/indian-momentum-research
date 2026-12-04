"""The core indicators close-time indicators on the adjusted prices candles. Run python -m src.features.core."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import research_only
from src.data._storage import atomic_output
from src.features.ta import atr, ema, sma, wma

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/core.toml"
ADJUSTED = ROOT / "data/processed/adjusted"
NATIVE_DAY = ROOT / "data/processed/clean/day"
OUTPUT = ROOT / "data/processed/features/core"
KEYS = ["isin", "date"]
METADATA = ["date", "isin", "bad_price", "volume_warmup"]
ADJUSTED_COLUMNS = [*METADATA, "high", "low", "close", "volume"]
NATIVE_COLUMNS = [*KEYS, "close", "volume", "bad_price"]


@dataclass(frozen=True)
class CoreConfig:
    ema_lengths: list[int]
    wma_lengths: list[int]
    sma_lengths: list[int]
    atr_length: int
    extension_sma_length: int
    volume_lengths: list[int]
    relative_volume_length: int
    traded_value_days: int
    high_weeks: int
    stack: list[str]
    cross: list[str]

    def __post_init__(self):
        lengths = (self.ema_lengths, self.wma_lengths, self.sma_lengths, self.volume_lengths)
        periods = (self.atr_length, self.extension_sma_length, self.relative_volume_length,
                   self.traded_value_days, self.high_weeks)
        if any(type(n) is not int or n < 1 for n in (*periods, *(n for seq in lengths for n in seq))):
            raise ValueError("Core indicator lengths must be positive integers")
        if any(len(seq) != len(set(seq)) for seq in lengths):
            raise ValueError("Core indicator length lists must contain distinct periods")
        averages = {f"{name}_{n}" for name, seq in zip(("ema", "wma", "sma"), lengths)
                    for n in seq}
        if len(self.stack) < 2 or len(self.cross) != 2 or not set(self.stack + self.cross) <= averages:
            raise ValueError("Stack and cross must reference computed averages")
        if self.extension_sma_length not in self.sma_lengths:
            raise ValueError("Extension must reference a computed SMA")
        if self.relative_volume_length not in self.volume_lengths:
            raise ValueError("Relative volume must reference a computed volume SMA")


def load_config(path: Path = CONFIG) -> CoreConfig:
    with path.open("rb") as handle:
        return CoreConfig(**tomllib.load(handle))


def _research_bars(frame: pd.DataFrame) -> pd.DataFrame:
    bars = research_only(frame).sort_values("date", ignore_index=True)
    if bars.date.duplicated().any() or bars["isin"].nunique(dropna=False) > 1:
        raise ValueError("Expected unique research dates for one ISIN")
    return bars


def native_traded_value(native: pd.DataFrame, cfg: CoreConfig) -> pd.Series:
    """Close-times-volume SMA over valid native daily candles, including this close."""
    bars = _research_bars(native)
    close, volume = bars.close.astype(float), bars.volume.astype(float)
    valid = (~bars.bad_price & close.gt(0) & volume.ge(0)
             & np.isfinite(close) & np.isfinite(volume))
    values = sma(close[valid] * volume[valid], cfg.traded_value_days)
    values.index = pd.MultiIndex.from_frame(bars.loc[valid, KEYS])
    return values.rename("avg_traded_value")


def _cross_age(left: pd.Series, right: pd.Series) -> pd.Series:
    """Bars since a strict cross in either direction, with equality on the prior bar allowed."""
    # A shared mathematical value can differ by roundoff between the two averages.
    tie = np.isclose(left, right, rtol=1e-12, atol=0)
    above, below = left.gt(right) & ~tie, left.lt(right) & ~tie
    cross = ((above & (below | tie).shift(fill_value=False))
             | (below & (above | tie).shift(fill_value=False)))
    positions = pd.Series(np.arange(len(left)), index=left.index)
    return (positions - positions.where(cross).ffill()).astype("Int32")


def _distance_to_high(bars: pd.DataFrame, weeks: int) -> pd.Series:
    """Distance below the highest close in the trailing 52 calendar weeks by default."""
    window = pd.Timedelta(weeks=weeks)
    high = bars.rolling(window, on="date").close.max()
    covered = bars.date - bars.date.iloc[0] >= window
    return (1 - bars.close / high.where(high > 0)).where(covered)


def compute_core(frame: pd.DataFrame, traded_value: pd.Series, cfg: CoreConfig) -> pd.DataFrame:
    """Return indicators for one the adjusted prices ISIN and timeframe, including the current bar.

    Moving averages and ATR are in the adjusted prices back-adjusted price units. Use native prices
    for absolute rupee filters. ATR percentage and distance to the high are fractions.

    Pass the daily native-traded-value series for either timeframe. Weekly rows sample
    it at the last observed session and retain the Friday bucket end. Join weekly
    signals by week_ending on a daily timeline to use only completed buckets.
    Cross age counts bars of the input timeframe and is null until the first cross.
    """
    weekly = "week_ending" in frame
    if weekly:
        frame = research_only(frame, column="week_ending")
    bars = _research_bars(frame)
    close = bars.close.astype(float)
    out = bars[[*METADATA, *(["week_ending"] if weekly else [])]].copy()
    for name, fn, lengths in (("ema", ema, cfg.ema_lengths), ("wma", wma, cfg.wma_lengths),
                              ("sma", sma, cfg.sma_lengths)):
        for n in lengths:
            out[f"{name}_{n}"] = fn(close, n)

    atr_value = atr(bars.high, bars.low, close, cfg.atr_length) if len(bars) else close.copy()
    out[f"atr_{cfg.atr_length}"] = atr_value
    out["atr_pct"] = atr_value / close.where(close > 0)
    out["extension_atr"] = (close - out[f"sma_{cfg.extension_sma_length}"]) / atr_value.where(atr_value > 0)

    volume = bars.volume.astype(float)
    for n in cfg.volume_lengths:
        out[f"vol_sma_{n}"] = sma(volume, n).mask(bars.volume_warmup)
    baseline = out[f"vol_sma_{cfg.relative_volume_length}"]
    out["rel_volume"] = volume / baseline.where(baseline > 0)
    out["avg_traded_value"] = traded_value.reindex(pd.MultiIndex.from_frame(bars[KEYS])).to_numpy()
    out["avg_traded_value"] = out.avg_traded_value.mask(bars.volume_warmup)
    out["distance_52w_high"] = _distance_to_high(bars, cfg.high_weeks) if len(bars) else close.copy()

    stack = out[cfg.stack]
    ordered = np.ones(len(bars), dtype=bool)
    for faster, slower in zip(cfg.stack, cfg.stack[1:]):
        ordered &= stack[faster].gt(stack[slower]) & ~np.isclose(stack[faster], stack[slower], rtol=1e-12, atol=0)
    out["ma_stack_separate"] = pd.Series(ordered, dtype="boolean").where(stack.notna().all(axis=1))
    out["bars_since_wma_ema_cross"] = _cross_age(out[cfg.cross[0]], out[cfg.cross[1]])
    return out


def build(adjusted: Path = ADJUSTED, native: Path = NATIVE_DAY, output: Path = OUTPUT,
          cfg: CoreConfig | None = None) -> dict[str, dict[str, int]]:
    """Build both timeframe trees from the local the adjusted prices and the data cleaning snapshots."""
    cfg = load_config() if cfg is None else cfg
    daily_paths = {p.name for p in (adjusted / "day").glob("*.parquet")}
    weekly_paths = {p.name for p in (adjusted / "week").glob("*.parquet")}
    native_paths = {p.name for p in native.glob("*.parquet")}
    if not daily_paths or daily_paths != weekly_paths or not daily_paths <= native_paths:
        raise ValueError("Expected matching adjusted daily, adjusted weekly and native daily snapshots")
    inputs = {(adjusted / "day").resolve(), (adjusted / "week").resolve(), native.resolve()}
    if any((output / interval).resolve() in inputs for interval in ("day", "week")):
        raise ValueError("Core output must use different paths from input")

    counts = {interval: {"files": 0, "rows": 0} for interval in ("day", "week")}
    for name in sorted(daily_paths):
        reference = _research_bars(pd.read_parquet(native / name, columns=NATIVE_COLUMNS))
        traded_value = native_traded_value(reference, cfg)
        for interval in counts:
            columns = ADJUSTED_COLUMNS + (["week_ending"] if interval == "week" else [])
            bars = pd.read_parquet(adjusted / interval / name, columns=columns)
            if interval == "day" and not _research_bars(bars)[KEYS].equals(reference[KEYS]):
                raise ValueError(f"{name}: the adjusted prices and native the data cleaning daily keys differ")
            features = compute_core(bars, traded_value, cfg)
            with atomic_output(output / interval / name) as temporary:
                features.to_parquet(temporary, index=False)
            counts[interval]["files"] += 1
            counts[interval]["rows"] += len(features)
    return counts


if __name__ == "__main__":
    for timeframe, count in build().items():
        print(f"{timeframe}: {count['files']:,} files, {count['rows']:,} rows", flush=True)
