"""The liquidity universe universe on market-session panels (rows = NSE/BSE sessions, columns = ISINs).

Every quantity used for membership on date t is computed from data up to the close of t-1:
liquidity, history length, activity, board segment and inferred price band. Built by the author
(2026-11-27); independent check required before the liquidity universe is done (docs/methodology.md).
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "universe.toml"


@dataclass(frozen=True)
class UniverseConfig:
    entry_inr: float
    exit_inr: float
    floor_inr: float
    window_sessions: int
    min_history_rows: int
    active_sessions: int
    include_sme: bool
    unknown_segment_is_sme: bool
    exclude_bands: tuple = ()
    band_lookback_sessions: int = 60
    band_min_hits: int = 2
    reference_date: date | None = None
    entry_percentile: float | None = None
    exit_percentile: float | None = None

    def __post_init__(self):
        if not 0 < self.floor_inr <= self.exit_inr <= self.entry_inr:
            raise ValueError("Need 0 < floor <= exit <= entry (rupees)")
        if min(self.window_sessions, self.min_history_rows, self.active_sessions, self.band_lookback_sessions) < 1:
            raise ValueError("Window lengths must be positive")
        if not set(self.exclude_bands) <= {2, 5}:
            raise ValueError("exclude_bands may contain 2 and/or 5")


def load_config(path: Path = CONFIG_PATH) -> UniverseConfig:
    with open(path, "rb") as handle:
        raw = tomllib.load(handle)
    raw["exclude_bands"] = tuple(raw.get("exclude_bands", ()))
    return UniverseConfig(**raw)


def write_calibration(path: Path, reference: date, entry_pct: float, exit_pct: float) -> None:
    """Store the reference date and derived percentiles in the config (replacing earlier values)."""
    lines = [line for line in path.read_text().splitlines()
             if not line.startswith(("reference_date", "entry_percentile", "exit_percentile"))]
    lines += [f"reference_date = {reference.isoformat()}", f"entry_percentile = {entry_pct!r}",
              f"exit_percentile = {exit_pct!r}"]
    path.write_text("\n".join(lines) + "\n")


# ---------- point-in-time building blocks (all shifted so row t sees data up to t-1) ----------

def liquidity(traded_value: pd.DataFrame, has_row: pd.DataFrame, cfg: UniverseConfig) -> pd.DataFrame:
    """Median traded value over the last `window_sessions` market sessions up to t-1.

    A session without a (good) candle counts as ₹0, and so does a zero-volume candle. NaN until the
    stock has `min_history_rows` own candles (zero-volume candles included) before t.
    """
    filled = traded_value.where(has_row, 0.0).fillna(0.0)
    median = filled.rolling(cfg.window_sessions, min_periods=cfg.window_sessions).median().shift(1)
    history = has_row.astype(int).cumsum().shift(1, fill_value=0)
    return median.where(history >= cfg.min_history_rows)


def active(traded: pd.DataFrame, cfg: UniverseConfig) -> pd.DataFrame:
    """Traded (volume > 0) on at least one of the last `active_sessions` sessions up to t-1."""
    recent = traded.astype(int).rolling(cfg.active_sessions, min_periods=1).max().shift(1, fill_value=0)
    return recent.astype(bool)


def sme_status(is_sme: pd.DataFrame, migration: pd.Series, cfg: UniverseConfig) -> pd.DataFrame:
    """Board on day t: the last known row up to t-1, and main board from an announced migration date."""
    known = is_sme.astype("float").shift(1).ffill()
    status = known.fillna(1.0 if cfg.unknown_segment_is_sme else 0.0).astype(bool)
    for isin, day in migration.dropna().items():
        if isin in status:
            status.loc[status.index >= day, isin] = False
    return status


def infer_band(returns: pd.DataFrame, prev_close: pd.DataFrame, trade_to_trade: pd.DataFrame,
               cfg: UniverseConfig) -> pd.DataFrame:
    """Inferred price band (2 or 5, else NaN) on day t from data up to t-1.

    2 (or 5): at least `band_min_hits` closes at exactly ±2% (±5%) of the previous close in the last
    `band_lookback_sessions` sessions and no larger move. Otherwise 5 if the last row is in a
    trade-to-trade series (BE/BZ). Tolerance: one price tick (₹0.05) plus 0.05%.
    """
    tol = 0.0005 + 0.05 / prev_close.where(prev_close > 0)
    absret = returns.abs()
    out = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    for band in (5, 2):          # 2 overrides 5 when both fit
        b = band / 100
        hit = ((absret - b).abs() <= tol).astype(float).where(returns.notna(), 0.0)
        hits = hit.rolling(cfg.band_lookback_sessions, min_periods=1).sum().shift(1)
        # Each move is checked against its own previous close's tick tolerance.
        larger = (absret > b + tol).astype(float).where(returns.notna(), 0.0)
        any_larger = larger.rolling(cfg.band_lookback_sessions, min_periods=1).max().shift(1)
        fits = (hits >= cfg.band_min_hits) & any_larger.eq(0)
        out = out.mask(fits, float(band))
    ttt = trade_to_trade.astype("float").shift(1).ffill().fillna(0).astype(bool)
    return out.where(out.notna() | ~ttt, 5.0)


def percentile_rank(values: pd.DataFrame, population: pd.DataFrame) -> pd.DataFrame:
    """Share of that day's population with strictly lower liquidity (0 = least liquid)."""
    v = values.where(population)
    below = v.rank(axis=1, method="min") - 1
    return below.div(v.notna().sum(axis=1), axis=0)


def calibrate(values: pd.DataFrame, population: pd.DataFrame, reference, cfg: UniverseConfig):
    """Percentile ranks that ₹entry and ₹exit represent in the reference day's population."""
    row = values.loc[reference].where(population.loc[reference]).dropna()
    if row.empty:
        raise ValueError(f"No ranking population on {reference}")
    return float((row < cfg.entry_inr).mean()), float((row < cfg.exit_inr).mean())


def membership(pct: pd.DataFrame, liq: pd.DataFrame, eligible: pd.DataFrame, cfg: UniverseConfig) -> pd.DataFrame:
    """Enter at >= entry percentile, stay while >= exit percentile, always >= the rupee floor."""
    if cfg.entry_percentile is None or cfg.exit_percentile is None:
        raise ValueError("Run calibrate first: entry/exit percentiles are not set")
    ok = (eligible & liq.ge(cfg.floor_inr)).to_numpy()
    p = pct.to_numpy()
    enter = ok & (p >= cfg.entry_percentile - 1e-12)
    stay = ok & (p >= cfg.exit_percentile - 1e-12)
    out = np.zeros(ok.shape, bool)
    prev = np.zeros(ok.shape[1], bool)
    for i in range(ok.shape[0]):
        prev = enter[i] | (prev & stay[i])
        out[i] = prev
    return pd.DataFrame(out, index=pct.index, columns=pct.columns)


def eligibility(liq, traded, is_sme, migration, cfg):
    """Ranking population on each date: enough history, recently active, and on the main board
    (unless include_sme). Delisted stocks stay in it until they stop trading."""
    pop = liq.notna() & active(traded, cfg)
    if not cfg.include_sme:
        pop &= ~sme_status(is_sme, migration, cfg)
    return pop


def band_excluded(band: pd.DataFrame, cfg: UniverseConfig) -> pd.DataFrame:
    """Stocks blocked from membership by the price-band filter. They stay in the ranking population,
    so the percentile cut-offs are the same with the filter on or off."""
    out = pd.DataFrame(False, index=band.index, columns=band.columns)
    for b in cfg.exclude_bands:
        out |= band.eq(float(b))
    return out


def universe(panels: dict, cfg: UniverseConfig, *, calibrate_on=None, official_band=None):
    """Return (in_universe, liquidity, percentile, population, band, cfg) from market-session panels.

    panels: traded_value, has_row, is_sme, returns, prev_close, trade_to_trade (DataFrames) and
    migration (Series of dates per ISIN).
    """
    liq = liquidity(panels["traded_value"], panels["has_row"], cfg)
    band = infer_band(panels["returns"], panels["prev_close"], panels["trade_to_trade"], cfg)
    if official_band is not None:
        # The official file dated t is published before t's session; where it lists the stock it replaces
        # the inference (0 = "No Band"; 10/20/40 are kept as given).
        official = official_band.reindex(index=band.index, columns=band.columns)
        band = official.where(official.notna(), band)
    pop = eligibility(liq, panels.get("traded", panels["has_row"]), panels["is_sme"], panels["migration"], cfg)
    if calibrate_on is not None:
        entry, exit_ = calibrate(liq, pop, calibrate_on, cfg)
        cfg = UniverseConfig(**{**cfg.__dict__, "reference_date": pd.Timestamp(calibrate_on).date(),
                                "entry_percentile": entry, "exit_percentile": exit_})
    pct = percentile_rank(liq, pop)
    return membership(pct, liq, pop & ~band_excluded(band, cfg), cfg), liq, pct, pop, band, cfg
