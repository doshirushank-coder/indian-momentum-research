"""Daily the exit simulator for the setup screener ranked close-time candidates."""
from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import research_only
from src.features.ta import atr, ema, wma

from .costs import DEFAULT_COSTS, price_fills
from .engine import BacktestResult
from .metrics import performance, round_trips


CONFIG = Path(__file__).resolve().parents[2] / "config" / "exits.toml"
PIVOTS = ("P", "R1", "R2", "R3", "R4", "R5")
AVERAGES = ("ema_21", "wma_50", "ema_50", "ema_100", "ema_200")
OHLC = ["open", "high", "low", "close"]


@dataclass(frozen=True)
class Settings:
    slots: int
    hard_stop_pct: float
    trail_start: str
    atr_multiple: float
    r3_too_far_pct: float
    r2_action: str
    fake_breakout_fill: str = "close"      # decided 2026-11-28: book 50% at the fake-breakout day's close
    max_per_group: int = 0                 # decided 2026-11-28: at most 4 stocks per sector (0 = no cap)

    @classmethod
    def load(cls, path: Path = CONFIG) -> Settings:
        with path.open("rb") as handle:
            return cls(**tomllib.load(handle)["simulator"])

    def __post_init__(self):
        if type(self.slots) is not int or not 1 <= self.slots <= 10:
            raise ValueError("slots must be a whole number from 1 through 10")
        if not (0 < self.hard_stop_pct <= 0.10 and 0 < self.r3_too_far_pct < 1):
            raise ValueError("Invalid hard stop or R3 distance")
        if not np.isfinite(self.atr_multiple) or self.atr_multiple <= 0:
            raise ValueError("atr_multiple must be finite and positive")
        if self.trail_start not in {"5pct", "6pct", "4atr"}:
            raise ValueError("Unknown trail_start")
        if self.r2_action not in {"book_half", "trail_only"}:
            raise ValueError("Unknown r2_action")
        if self.fake_breakout_fill not in {"close", "next_open"}:
            raise ValueError("Unknown fake_breakout_fill")


def _dated(frame):
    frame = frame.copy()
    dates = pd.to_datetime(frame["date"])
    if dates.isna().any():
        raise ValueError("Missing date on a daily row")
    if dates.dt.tz is None:
        dates = dates.dt.tz_localize("Asia/Kolkata")
    frame["date"] = dates.dt.tz_convert("Asia/Kolkata").dt.normalize()
    frame = research_only(frame)
    if frame.instrument.isna().any() or frame.duplicated(["date", "instrument"]).any():
        raise ValueError("Expected unique daily rows with instrument identifiers")
    return frame.sort_values(["date", "instrument"]).reset_index(drop=True)


def _prepare(bars):
    bars = _dated(bars)
    if bars.empty:
        raise ValueError("Supply at least one research session")
    # the volume features output column; also accept the original simulator input name.
    if "fake_breakout" not in bars:
        if "fake_breakout_day" not in bars:
            raise ValueError("Supply the volume features close-time fake_breakout_day flag")
        bars["fake_breakout"] = bars["fake_breakout_day"]
    for name, default in (("trading_eligible", True), ("bad_price", False),
                          ("universe", True), ("fake_breakout", False)):
        if name not in bars:
            bars[name] = default
        if name == "fake_breakout" or name == "universe":
            bars[name] = bars[name].fillna(False)
        if not bars[name].isin([False, True]).all():
            raise ValueError(f"Expected booleans for {name}")
    if "exchange" not in bars:
        bars["exchange"] = "NSE"
    calendar = pd.DatetimeIndex(bars.date.unique(), name="date")
    instruments = pd.Index(bars.instrument.unique(), name="instrument")
    bars = bars.loc[bars.trading_eligible.astype(bool) & ~bars.bad_price.astype(bool)].copy()
    bars[OHLC] = bars[OHLC].astype(float)
    prices = bars[OHLC].to_numpy()
    if (not np.isfinite(prices).all() or (prices <= 0).any()
            or (bars.low > bars[["open", "close"]].min(axis=1)).any()
            or (bars.high < bars[["open", "close"]].max(axis=1)).any()):
        raise ValueError("Invalid tradable OHLC")

    # the strategy backtest can pass precomputed the core indicators columns. Otherwise compute on tradable bars
    # only. At the next open only the signal-day ATR/average may be consulted.
    missing = set((*AVERAGES, "atr_14")).difference(bars.columns)
    for name in missing:
        bars[name] = np.nan
    if missing:
        for _, stock in bars.groupby("instrument", sort=False):
            for name in missing:
                if name == "atr_14":
                    value = atr(stock.high, stock.low, stock.close, 14)
                else:
                    kind, length = name.split("_")
                    value = (wma if kind == "wma" else ema)(stock.close, int(length))
                bars.loc[stock.index, name] = value
    for name in (*AVERAGES, "atr_14"):
        bars[name] = bars[name].astype(float)
        observed = bars[name].dropna()
        if np.isinf(observed).any() or (observed < 0).any():
            raise ValueError(f"Invalid {name}")
    return calendar, instruments, bars.set_index(["date", "instrument"])


@dataclass
class Holding:
    shares: int
    entry: float
    hard: float
    four_atr_price: float
    trail_start_price: float
    initial_ma: str | None
    pivots: tuple
    target_name: str
    target: float
    book_target: bool
    mark: float
    previous_low: float = np.nan
    ladder: float = -np.inf
    fake_floor: float = -np.inf
    trailing: bool = False
    four_atr: bool = False
    target_hit: bool = False
    half_booked: bool = False
    pending: str | None = None
    group: str | None = None
    fixed_stop: float = -np.inf            # optional close-basis stop level from the setup screener (variant A: 1.5 x ATR)

    def on_close(self, bar):
        self.four_atr |= bar.close >= self.four_atr_price
        previous_low_trail = self.target_hit and self.four_atr
        self.trailing |= previous_low_trail or bar.close >= self.trail_start_price
        stops = {"ema_50": bar.ema_50}
        if self.initial_ma and not previous_low_trail:
            stops["initial_" + self.initial_ma] = bar[self.initial_ma]
        if np.isfinite(self.fixed_stop) and not previous_low_trail:
            stops["initial_fixed"] = self.fixed_stop
        if self.trailing:
            if not previous_low_trail:
                stops["trail_ema_21"] = bar.ema_21
            for level, following in zip(self.pivots, self.pivots[1:]):
                if bar.close > level and bar.close >= (level + following) / 2:
                    self.ladder = max(self.ladder, level)
            stops["pivot_ladder"] = self.ladder
        if previous_low_trail:
            stops["previous_low"] = self.previous_low
        if bar.fake_breakout:
            self.fake_floor = max(self.fake_floor, bar.low, self.entry)
            if not self.half_booked:
                self.pending = "fake_breakout"
        stops["fake_floor"] = self.fake_floor
        breached = [reason for reason, level in stops.items() if bar.close < level]
        if breached:
            self.pending = max(breached, key=stops.get)
        self.mark, self.previous_low = bar.close, bar.low


def _holding(signal, entry, shares, settings):
    hard = entry * (1 - settings.hard_stop_pct)
    ma = signal.initial_ma
    if pd.isna(ma) or not hard <= signal.initial_level < entry:
        ma = None
    four_atr = entry + signal.atr_14 * settings.atr_multiple if signal.atr_14 > 0 else np.inf
    trail = {"5pct": entry * 1.05, "6pct": entry * 1.06, "4atr": four_atr}[settings.trail_start]
    far = signal.R3 > entry * (1 + settings.r3_too_far_pct)
    target_name = "R2" if far else "R3"
    return Holding(
        shares=shares, entry=entry, hard=hard, four_atr_price=four_atr, trail_start_price=trail,
        initial_ma=ma, pivots=tuple(getattr(signal, p) for p in PIVOTS),
        target_name=target_name, target=getattr(signal, target_name),
        book_target=not far or settings.r2_action == "book_half", mark=entry, previous_low=signal.low,
    )


class _Ledger:
    """Settle each execution immediately so later open orders see available cash."""
    def __init__(self, cash):
        self.cash = cash
        self.records = []
        self.buy_unit = {}
        self.last_sale = {}

    @staticmethod
    def quote(price, shares, venue):
        raw = pd.DataFrame({"open": [price], "shares": [shares], "exchange": [venue]})
        return price_fills(raw, DEFAULT_COSTS).iloc[0].to_dict()

    def buy(self, date, name, bar, budget):
        if bar.exchange not in self.buy_unit:
            self.buy_unit[bar.exchange] = -self.quote(1., 1, bar.exchange)["cash_flow"]
        qty = math.floor(min(budget, self.cash) / (bar.open * self.buy_unit[bar.exchange]))
        if qty <= 0:
            return None
        return self.fill(date, name, bar, bar.open, qty, qty, "entry")

    def fill(self, date, name, bar, price, shares, remaining, reason):
        row = self.quote(price, shares, bar.exchange)
        if shares < 0:
            if self.last_sale.get(name) == date:
                # the backtest engine assumes one sale per session. Its fixed DP debit is per scrip/day.
                row["cash_flow"] += row["dp"]
                row["total_cost"] -= row["dp"]
                row["dp"] = 0.
            self.last_sale[name] = date
        row.update(date=date, instrument=name, position=remaining, reason=reason)
        self.records.append(row)
        self.cash += row["cash_flow"]
        return row


def _sell(ledger, date, name, bar, holding, price, reason, half=False):
    qty = holding.shares
    if half:
        if holding.half_booked:
            return
        holding.half_booked = True
        qty //= 2
    if qty:
        holding.shares -= qty
        ledger.fill(date, name, bar, price, -qty, holding.shares, reason)


def _target(ledger, date, name, bar, holding, price):
    holding.target_hit = True
    if holding.target_name == "R2":
        holding.trailing = True
    if holding.book_target:
        _sell(ledger, date, name, bar, holding, price, holding.target_name, half=True)


def _signals(candidates, bars):
    if candidates.empty:
        return {}
    candidates = _dated(candidates)
    if candidates.empty:
        return {}
    rank = candidates["rank"].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(rank).all() or (rank <= 0).any():
        raise ValueError("Expected positive finite candidate ranks")
    candidates["rank"] = rank
    candidates[list(PIVOTS)] = candidates[list(PIVOTS)].astype(float)
    levels = candidates[list(PIVOTS)].to_numpy(dtype=float)
    if not np.isfinite(levels).all() or (levels <= 0).any() or (np.diff(levels) <= 0).any():
        raise ValueError("Supply increasing positive signal-day pivots P through R5")
    if "initial_ma" not in candidates:
        candidates["initial_ma"] = None
    if not candidates.initial_ma.dropna().isin(AVERAGES).all():
        raise ValueError("Unknown initial_ma")
    # the setup screener may carry its own diagnostics alongside the order plan. Read the
    # execution inputs only from the dated bars.
    if "group" not in candidates:
        candidates["group"] = None
    if "stop_fixed" not in candidates:
        candidates["stop_fixed"] = np.nan
    candidates = candidates[["date", "instrument", "rank", "initial_ma", "group", "stop_fixed", *PIVOTS]].join(
        bars[["universe", "atr_14", "low", *AVERAGES]], on=["date", "instrument"], how="inner")
    candidates = candidates.loc[candidates.universe.astype(bool)].copy()
    candidates["initial_level"] = np.nan
    for name in AVERAGES:
        mask = candidates.initial_ma == name
        candidates.loc[mask, "initial_level"] = candidates.loc[mask, name]
    return {day: list(group.itertuples(index=False)) for day, group in
            candidates.sort_values(["rank", "instrument"]).groupby("date", sort=False)}


def simulate(bars: pd.DataFrame, candidates: pd.DataFrame, *, initial_cash: float,
             settings: Settings | None = None) -> BacktestResult:
    """Simulate daily adjusted OHLC and return the backtest engine-compatible fills, NAV and metrics.

    Both inputs are long tables keyed by date and instrument (ISIN). Bars supply
    OHLC and the volume features fake_breakout_day flag (alias fake_breakout). Optional the core indicators
    columns are ema_21, wma_50, ema_50/100/200 and atr_14. Optional exchange
    is the dated the backtest engine tariff key.
    universe is membership known at the open. Omitted bars, trading_eligible=False
    and bad_price=True suspend all execution and carry the last tradable mark.
    Supply at least one row per market session, including wholly suspended sessions.

    Each candidate supplies positive rank (1 first), entry-plan pivots P,R1..R5
    and optional initial_ma, the name of the next average below the entry support.
    the setup screener selects confirmed/forecast pivots at the signal close. Their prices and
    signal-day ATR are frozen for the trade. Entries expire after the next market
    open. Close-time exits persist until tradable. Fills.open is the reference
    execution price (possibly an intraday stop/limit), before the backtest engine slippage.
    """
    if not np.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("initial_cash must be positive and finite")
    settings = settings or Settings.load()
    dates, instruments, bars = _prepare(bars)
    signals = _signals(candidates, bars)
    ledger = _Ledger(initial_cash)
    positions = pd.DataFrame(0, index=dates, columns=instruments)
    balances = []
    holdings = {}
    pending_entries = []

    for date in dates:
        day = bars.loc[date] if date in bars.index.levels[0] else bars.iloc[:0].droplevel("date")
        active = {name: day.loc[name] for name in
                  set(holdings).union(s.instrument for s in pending_entries) if name in day.index}
        equity_at_open = ledger.cash + sum(
            h.shares * (active[name].open if name in active else h.mark)
            for name, h in holdings.items())
        # Only proceeds available at the open may finance new positions.
        for name, h in list(holdings.items()):
            if name not in active:
                continue
            bar = active[name]
            if not bar.universe or bar.open <= h.hard:
                reason = "hard_stop" if bar.open <= h.hard else "universe"
                _sell(ledger, date, name, bar, h, bar.open, reason)
            elif h.pending and h.pending != "fake_breakout":
                _sell(ledger, date, name, bar, h, bar.open, h.pending)
            else:
                if h.pending:
                    _sell(ledger, date, name, bar, h, bar.open, h.pending, half=True)
                if not h.target_hit and bar.open >= h.target:
                    _target(ledger, date, name, bar, h, bar.open)
            h.pending = None
            if not h.shares:
                del holdings[name]

        for signal in pending_entries:
            if len(holdings) >= settings.slots:
                break
            name = signal.instrument
            if name not in active or not active[name].universe:
                continue
            group = getattr(signal, "group", None)
            if settings.max_per_group and isinstance(group, str) and sum(
                    h.group == group for h in holdings.values()) >= settings.max_per_group:
                continue                                # sector already full: the slot stays in cash
            bar = active[name]
            fill = ledger.buy(date, name, bar, equity_at_open / settings.slots)
            if fill:
                h = holdings[name] = _holding(signal, fill["fill_price"], fill["shares"], settings)
                h.group = group if isinstance(group, str) else None
                fixed = getattr(signal, "stop_fixed", np.nan)
                if pd.notna(fixed) and h.hard <= fixed < h.entry:
                    h.fixed_stop = float(fixed)
                if bar.open >= h.target:
                    _target(ledger, date, name, bar, h, bar.open)

        for name, h in list(holdings.items()):
            if name in active:
                bar = active[name]
                # If both resting orders trade inside a daily bar, the sequence
                # is unknown. Resolve the adverse stop first; opening gaps above
                # a target have already settled at an observable price.
                if bar.low <= h.hard:
                    _sell(ledger, date, name, bar, h, h.hard, "hard_stop")
                    del holdings[name]
                    continue
                if not h.target_hit and bar.high >= h.target:
                    _target(ledger, date, name, bar, h, h.target)
                h.on_close(bar)
                if settings.fake_breakout_fill == "close" and h.pending == "fake_breakout":
                    # A closing order books half at the fake-breakout day's close (no other stop breached).
                    _sell(ledger, date, name, bar, h, bar.close, "fake_breakout", half=True)
                    h.pending = None
            positions.at[date, name] = h.shares
        balances.append((ledger.cash, ledger.cash + sum(h.shares * h.mark for h in holdings.values())))
        if ledger.cash < -1e-8:
            raise ValueError(f"Insufficient cash for delivery charges on {date.date()}")
        pending_entries = [s for s in signals.get(date, ()) if s.instrument not in holdings]

    if ledger.records:
        fills = pd.DataFrame(ledger.records)
    else:
        empty = pd.DataFrame(columns=["open", "shares", "exchange", "position", "instrument", "reason"],
                             index=pd.RangeIndex(0))
        empty["date"] = dates[:0]
        fills = price_fills(empty, DEFAULT_COSTS)
    nav = pd.DataFrame(balances, index=dates, columns=["cash", "equity"])
    nav["return"] = nav.equity.pct_change()
    flow = fills.groupby("date").value.sum().reindex(dates, fill_value=0).astype(float)
    nav["turnover"] = flow / nav.equity.shift(1, fill_value=initial_cash)
    trades = round_trips(fills)
    metrics, by_year = performance(nav, fills, trades, initial_cash, 252)
    return BacktestResult(nav, positions, fills, trades, metrics, by_year)
