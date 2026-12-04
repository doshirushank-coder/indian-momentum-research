"""Long-only, fully funded delivery backtests on aligned daily or weekly panels."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import research_only
from .costs import DEFAULT_COSTS, price_fills
from .metrics import performance, round_trips


@dataclass
class BacktestResult:
    bars: pd.DataFrame
    positions: pd.DataFrame
    fills: pd.DataFrame
    trades: pd.DataFrame
    metrics: pd.Series
    by_year: pd.DataFrame


def _research_panel(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans:
        raise ValueError("Use a DatetimeIndex of bar dates")
    dates = frame.index
    if dates.tz is not None:
        dates = dates.tz_convert("Asia/Kolkata")
    else:
        dates = dates.tz_localize("Asia/Kolkata")
    calendar = pd.DataFrame({"date": dates.normalize().as_unit("ns")})
    allowed = research_only(calendar)
    panel = frame.iloc[allowed.index].set_axis(pd.DatetimeIndex(allowed["date"]))
    if panel.empty or not panel.columns.is_unique or panel.columns.hasnans:
        raise ValueError("Supply research bars and uniquely labeled instruments")
    if not panel.index.is_monotonic_increasing or not panel.index.is_unique:
        raise ValueError("Bar dates must increase, with at most one bar per session")
    return panel


def run_backtest(
    opens: pd.DataFrame,
    closes: pd.DataFrame,
    targets: pd.DataFrame,
    universe: pd.DataFrame,
    *,
    initial_cash: float,
    trading_eligible: pd.DataFrame | None = None,
    exchange: str | pd.DataFrame = "NSE",
    interval: str = "day",
    cost_config: Path = DEFAULT_COSTS,
) -> BacktestResult:
    """Simulate close-time target share counts, starting flat with INR cash.

    Each input has one row per bar and one column per instrument (prefer ISIN).
    A target is a nonnegative whole-share holding decided by that close. Supply
    it every bar that it remains desired. Missing targets mean flat. Universe
    membership is boolean, missing means ineligible, and each row must already
    be known at that bar's open. For weekly bars align membership to the first
    session's open and label the row with the last session's date.

    An eligible close signal can fill from the following open. Loss of membership
    forces a zero target at the first available open. An absent open prevents a
    fill; the most recent signal governs the next attempt. A missing closing
    mark on a held instrument requires an explicit valuation from the caller.
    On a full market-session panel, pass trading_eligible=False strictly between
    the two the data cleaning break endpoints. During a break nothing fills and positions are held
    at the last tradable close. After trading resumes the latest target decides:
    keep, resize or exit, as on any other bar. There is no forced exit.
    All fills at an open settle together. An unaffordable portfolio raises.
    Final holdings are marked at the last close, including unrealised P&L.
    'exchange' is a tariff key or a dated panel of fill venues (see costs.toml).
    """
    periods = {"day": 252, "week": 52}
    if interval not in periods:
        raise ValueError("interval must be day or week")
    if not np.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("initial_cash must be positive and finite")

    opens = _research_panel(opens)

    def aligned(frame):
        panel = _research_panel(frame)
        if not panel.index.equals(opens.index) or set(panel.columns) != set(opens.columns):
            raise ValueError("All panels must have matching research dates and instruments")
        return panel.reindex(columns=opens.columns)

    closes, targets, universe = aligned(closes), aligned(targets), aligned(universe)
    venues = None if isinstance(exchange, str) else aligned(exchange)
    for prices in (opens, closes):
        values = prices.to_numpy(dtype=float, na_value=np.nan)
        if ((values <= 0) | np.isinf(values)).any():
            raise ValueError("Observed prices must be positive and finite")
    opens, closes = opens.astype(float), closes.astype(float)
    targets = targets.astype(float).fillna(0)
    if (not np.isfinite(targets.to_numpy()).all() or
            ((targets < 0) | (targets != np.floor(targets))).any().any()):
        raise ValueError("Targets must be nonnegative whole share counts")
    if not universe.isin([True, False]).where(universe.notna(), True).all().all():
        raise ValueError("Universe must contain booleans or missing membership")
    eligible = universe.eq(True).fillna(False)
    executable = opens.notna()
    if trading_eligible is not None:
        tradable = aligned(trading_eligible)
        if tradable.isna().any().any() or not tradable.isin([True, False]).all().all():
            raise ValueError("Trading eligibility must specify a boolean for every instrument and bar")
        tradable = tradable.astype(bool)
        # A break only blocks execution: no fills while untradable, positions are held at the last
        # tradable close, and after trading resumes the strategy's own targets decide.
        executable &= tradable
        closes = closes.where(tradable, closes.where(tradable).ffill())

    desired = targets.where(eligible, 0).shift(1, fill_value=0).where(eligible, 0)
    positions = desired.where(executable).ffill().fillna(0)
    unpriced = positions.ne(0) & closes.isna()
    if unpriced.any().any():
        row, col = np.argwhere(unpriced.to_numpy())[0]
        raise ValueError(f"Missing close for held {opens.columns[col]} on {opens.index[row].date()}")

    changes = positions - positions.shift(1, fill_value=0)
    rows, cols = np.nonzero(changes.to_numpy())
    fills = pd.DataFrame({
        "date": opens.index.take(rows),
        "instrument": opens.columns.take(cols),
        "exchange": exchange if venues is None else venues.to_numpy()[rows, cols],
        "open": opens.to_numpy()[rows, cols],
        "shares": changes.to_numpy()[rows, cols],
        "position": positions.to_numpy()[rows, cols],
    })
    fills = price_fills(fills, cost_config)
    flows = fills.groupby("date")[["cash_flow", "value"]].sum().reindex(opens.index, fill_value=0)
    bars = pd.DataFrame(index=opens.index)
    bars["cash"] = initial_cash + flows["cash_flow"].cumsum()
    if (bars["cash"] < -1e-8).any():
        day = bars.index[bars["cash"] < -1e-8][0]
        raise ValueError(f"Insufficient cash at the open on {day.date()}")
    bars["equity"] = bars["cash"] + (positions * closes).sum(axis=1)
    bars["return"] = bars["equity"].pct_change()
    bars["turnover"] = flows["value"] / bars["equity"].shift(1, fill_value=initial_cash)
    trades = round_trips(fills)
    metrics, by_year = performance(bars, fills, trades, initial_cash, periods[interval])
    return BacktestResult(bars, positions, fills, trades, metrics, by_year)
