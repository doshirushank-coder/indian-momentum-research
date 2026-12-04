"""The portfolio-rules study part 1. Replay frozen walk-forward scores against daily adjusted bars."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.backtest.strategy_run import INITIAL_CASH, stats, yearly_returns
from src.config import ML_STUDY_CUTOFF, research_only
from src.models.labels import (
    CANDIDATES, DATA, OHLC, ORDER, ROOT, ZONE, _costs, _initial_average, _tariffs,
)

RULES = ("none", "breadth", "ad", "ad_sector")
THRESHOLDS = dict(zip(range(2017, 2026), (30, 30, 50, 60, 60, 60, 60, 60, 60)))
# "unknown": stocks without a size period yet (only in the portfolio-rules study variant (a), never in the frozen the candidate build);
# they share one sector-cap bucket.
SIZE_INDEX = {"large": "NIFTY 100", "mid": "NIFTY MIDCAP 150", "small": "NIFTY SMLCAP 250", "unknown": "UNKNOWN SIZE"}
DAY_FIELDS = [*OHLC, *ORDER, "buy", "sell"]
OP, HI, LO, CL = range(4)
EMA = DAY_FIELDS.index("ema_50")
BUY, SELL = DAY_FIELDS.index("buy"), DAY_FIELDS.index("sell")
DIVIDEND_YIELD = len(DAY_FIELDS)  # Optional trailing column in the replay bars.
RESULTS = ROOT / "results/ml"
PART2_HEADER = "## Part 2 · Fixed rules under the breadth gate"
PRICE_INDEX = DATA.parent / "raw/day/NSE_NIFTY 50.parquet"
TRI = DATA.parent / "raw/tri/NIFTY 50.parquet"


def local_day(value):
    day = pd.Timestamp(value)
    return (day.tz_localize(ZONE) if day.tz is None else day.tz_convert(ZONE)).normalize()


def graded_exposure(breadth_pct):
    if pd.isna(breadth_pct) or breadth_pct < 41:
        return 0.0
    if breadth_pct >= 60:
        return 1.0
    return 0.30 + 0.70 * (breadth_pct - 41) / 19


def read_days(path, columns, start, end, extra=()):
    """Push date bounds down to Parquet, including the study boundary."""
    if end > local_day(ML_STUDY_CUTOFF):
        raise ValueError("End exceeds ML study cutoff")
    filters = [("date", "<=", end), *extra]
    if start is not None:
        filters.append(("date", ">=", start))
    frame = pd.read_parquet(path, columns=["date", *columns], filters=filters)
    return research_only(frame, cutoff=ML_STUDY_CUTOFF)


def predictions(start, end):
    if end > local_day(ML_STUDY_CUTOFF):
        raise ValueError("End exceeds ML study cutoff")
    parts = []
    for year in range(start.year, end.year + 1):
        fold = f"{year}-01-01"
        path = DATA / f"ml/final_folds/walk_forward/{fold}/predictions.parquet"
        # The predictions file stores local trading dates without a timezone.
        dates = [("date", ">=", start.tz_localize(None)), ("date", "<=", end.tz_localize(None))]
        p = pd.read_parquet(path, columns=["isin", "date", "fold", "score", "breadth_above_ema50_pct"],
                            filters=dates)
        p["date"] = p.date.dt.tz_localize(ZONE)
        if not (p.fold.eq(fold) & p.date.dt.year.eq(year)).all():
            raise ValueError(f"Wrong fold in {path}")
        parts.append(p)
    scores = pd.concat(parts, ignore_index=True)
    inputs = read_days(CANDIDATES, ["isin", "rider_name", "size_group"], start, end)
    joined = scores.merge(inputs, on=["isin", "date"], how="left", validate="1:1", indicator=True)
    if joined._merge.ne("both").any() or not np.isfinite(joined.score).all():
        raise ValueError("Missing the candidate build or non-finite the final-model study score")
    return joined.drop(columns="_merge")


@dataclass(frozen=True, slots=True)
class Plan:
    isin: str
    sector: str
    signal: pd.Timestamp
    score: float
    close: float
    hard: float
    cap: float
    risk: float
    target: float
    average: int
    breadth: bool
    ad: bool
    sector_ok: bool
    breadth_pct: float | None = None

    def __getattr__(self, name):
        # Unpickling a pre-the graded-exposure study slotted Plan leaves the trailing slot unset.
        if name == "breadth_pct":
            return None
        raise AttributeError(name)

    def allows(self, rule):
        if rule == "ad_sector":
            return self.ad or self.sector_ok
        return rule == "none" or getattr(self, rule)


@dataclass(frozen=True)
class FixedRules:
    max_loss: bool = True
    min_reward_risk: bool = True
    exit_below_ema50: bool = True


def signal_plans(group, frame, sector, rules=FixedRules()):
    """Plan levels only from the signal close. The open/target check is done at entry."""
    d = frame.reindex(group.date).reset_index(drop=True)
    group = group.reset_index(drop=True)
    close = d.close.to_numpy(float)
    atr = d.atr_14.to_numpy(float)
    names = _initial_average(d, group.rider_name, close)
    average = np.full(len(d), np.nan)
    for name in ORDER:
        mask = names.eq(name).fillna(False).to_numpy(bool)
        average[mask] = d.loc[mask, name]
    cap = close - atr
    hard = close * (1 - 0.08) if rules.max_loss else np.zeros_like(close)
    risk = close - np.fmax(hard, np.fmin(average, cap))
    target = np.where(d.pivot_in_forecast_window.fillna(False), d.ppf_m_R3, d.pp_m_R3)
    tol = 4 * np.spacing(close)
    valid = (np.isfinite(target) & (atr > 0) & (d.atr_pct_50 >= 0.0125) & (risk > tol)
             & (risk + tol >= atr))
    if rules.min_reward_risk:
        valid &= target - close + tol >= 2 * risk
    out = group.assign(close=close, hard=hard, cap=cap, risk=risk, target=target,
                       average=names.map({n: DAY_FIELDS.index(n) for n in ORDER}).fillna(-1),
                       sector=sector if pd.notna(sector) else group.size_group.map(SIZE_INDEX))
    if out.loc[valid, "sector"].isna().any():
        raise ValueError("Candidate has neither the sector map nor size index")
    return out.loc[valid]


def get_stock(isin, sessions, needs_bars, has_signals):
    """Prior adjusted observations supply the previous close and rolling ATR warm-up."""
    cols = [*OHLC, "bad_price", "exchange", "series"] if needs_bars else ["close", "bad_price"]
    bars = read_days(DATA / f"adjusted/day/{isin}.parquet", cols, None, sessions[-1])
    bars = bars.set_index("date").sort_index()
    core_cols = list(ORDER) + ["atr_14"] if has_signals else (list(ORDER) if needs_bars else ["ema_50"])
    core_path = DATA / f"features/core/day/{isin}.parquet"
    if core_path.exists():
        core = read_days(core_path, core_cols, None if has_signals else sessions[0], sessions[-1])
        bars = bars.join(core.set_index("date"), validate="1:1")
    elif needs_bars:
        raise FileNotFoundError(core_path)
    else:
        bars["ema_50"] = np.nan
    if has_signals:
        bars["atr_pct_50"] = (bars.atr_14 / bars.close).rolling(50, min_periods=20).mean()
    good_close = bars.close.where(bars.bad_price.eq(False) & np.isfinite(bars.close) & bars.close.gt(0))
    bars["change"] = good_close - good_close.ffill().shift()
    bars["above"] = good_close > bars.ema_50
    if needs_bars:
        valid = bars.bad_price.eq(False) & np.isfinite(bars[OHLC]).all(axis=1) & bars[OHLC].gt(0).all(axis=1)
        bars.loc[~valid, OHLC] = np.nan
    bars = bars.reindex(sessions)
    if needs_bars:
        costs = _costs(5)
        venue = _tariffs(bars, costs)
        if venue[bars.open.notna()].isna().any():
            raise ValueError(f"Missing fill tariff for {isin}")
        bars["buy"], bars["sell"] = venue.map(costs.buy), venue.map(costs.sell)
    if has_signals:
        pivot = read_days(DATA / f"features/pivots/{isin}.parquet",
                          ["pivot_in_forecast_window", "pp_m_R3", "ppf_m_R3"], sessions[0], sessions[-1])
        bars = bars.join(pivot.set_index("date"), validate="1:1")
    return bars


def market_votes(frame):
    """One row per the liquidity universe member-session. Flat or missing changes cast no A/D vote."""
    return np.column_stack((np.sign(frame.change.fillna(0)), frame.above.eq(True), np.ones(len(frame))))


def sector_pass(votes):
    net_advances, above, members = votes.T
    return (net_advances > 0) & (2 * above > members) & (members >= 5)


def prepare(sessions, scores, carried, rules=FixedRules()):
    membership = read_days(DATA / "universe.parquet", ["isin"], sessions[0], sessions[-1],
                           extra=[("in_universe", "==", True)])
    if membership.duplicated(["date", "isin"]).any():
        raise ValueError("Duplicate the liquidity universe member on a session")
    members = membership.groupby("isin").date.indices
    dates = sessions.get_indexer(membership.date)
    sectors = pd.read_csv(DATA / "features/sectors.csv", usecols=["isin", "sector_index"])
    sectors = sectors.set_index("isin").sector_index
    if not sectors.index.is_unique:
        raise ValueError("Duplicate ISIN in the sector map mapping")
    candidates = {isin: group for isin, group in scores.groupby("isin")}
    market = np.zeros(len(sessions))
    by_sector = {}
    tradable = {}
    planned = []
    for isin in sorted(set(members) | set(candidates) | carried):
        signals = isin in candidates
        needed = signals or isin in carried
        frame = get_stock(isin, sessions, needed, signals)
        sector = sectors.get(isin)
        if isin in members:
            idx = dates[members[isin]]
            idx = idx[idx >= 0]
            votes = market_votes(frame.iloc[idx])
            market[idx] += votes[:, 0]
            if pd.notna(sector):
                if sector not in by_sector:
                    by_sector[sector] = np.zeros((len(sessions), 3))
                by_sector[sector][idx] += votes
        if needed:
            tradable[isin] = frame[DAY_FIELDS].to_numpy(float)
        if signals:
            planned.append(signal_plans(candidates[isin], frame, sector, rules))
    signals_by_date = {}
    if planned:
        plans = pd.concat(planned).sort_values(["date", "score", "isin"], ascending=[True, False, True])
        sector_on = {k: sector_pass(v) for k, v in by_sector.items()}
        for row in plans.itertuples():
            i = sessions.get_loc(row.date)
            plan = Plan(row.isin, row.sector, row.date, row.score, row.close, row.hard, row.cap, row.risk,
                        row.target, int(row.average), row.breadth_above_ema50_pct >= THRESHOLDS[row.date.year],
                        market[i] > 0, row.sector in sector_on and sector_on[row.sector][i],
                        row.breadth_above_ema50_pct)
            signals_by_date.setdefault(row.date, []).append(plan)
    return tradable, signals_by_date


@dataclass(slots=True)
class Position:
    plan: Plan
    entry: pd.Timestamp
    entry_no: int
    entry_open: float
    qty: int
    debit: float
    mark: float
    pending: str = ""
    sell_factor: float = 1.0
    dividends_received: float = 0.0


TRADE_COLUMNS = ["isin", "sector", "signal", "entry", "exit", "entry_open", "exit_price", "qty", "buy_debit",
                 "sell_credit", "pnl", "r", "reason", "sessions", "score", "risk_pct", "breadth", "ad",
                 "sector_ok", "ad_sector", "via_exception", "rule"]


class Portfolio:
    extra_slippage = 0.0
    exposure = None  # Also supplies the default for previously pickled books.

    def __init__(self, rule, slots=10, sector_cap=4, one_per_stock=True, capital=INITIAL_CASH,
                 *, rules=FixedRules(), dividends=False, exposure=None, extra_slippage=0.0):
        if rule not in RULES or slots <= 0 or capital <= 0:
            raise ValueError("Invalid rule, slot count or capital")
        self.rule, self.slots, self.sector_cap = rule, slots, sector_cap
        if not 0 <= extra_slippage < 1:
            raise ValueError("Extra adverse slippage must be in [0, 1)")
        self.extra_slippage = extra_slippage
        self.rules = rules
        self.dividends = dividends
        self.exposure = exposure
        self.one_per_stock = one_per_stock
        self.cash = float(capital)
        self.positions = []
        self.queue = []
        self.daily = []
        self.trades = []
        self.dp = _costs(5).dp

    def _entry_share(self, plan):
        if self.exposure is None:
            return 1.0
        return self.exposure(plan.breadth_pct) if plan.breadth_pct is not None else 0.0

    def _allows(self, plan):
        if self.exposure is None:
            return plan.allows(self.rule)
        # With graded breadth the positive share itself is the breadth gate.
        return (self.rule == "breadth" or plan.allows(self.rule)) and self._entry_share(plan) > 0

    def sell(self, pos, bar, price, reason, date, number):
        p = pos.plan
        credit = pos.qty * (price * (1 - self.extra_slippage)) * bar[SELL] - self.dp
        self.cash += credit
        proceeds = credit + pos.dividends_received
        self.gross_traded += pos.qty * price
        self.trades.append(dict(isin=p.isin, sector=p.sector, signal=p.signal, entry=pos.entry, exit=date,
                                entry_open=pos.entry_open, exit_price=price, qty=pos.qty, buy_debit=pos.debit,
                                sell_credit=credit, pnl=proceeds - pos.debit,
                                r=(proceeds / pos.debit - 1) / (p.risk / p.close), reason=reason,
                                sessions=number-pos.entry_no+1, score=p.score, risk_pct=p.risk/p.close,
                                breadth=p.breadth, ad=p.ad, sector_ok=p.sector_ok,
                                ad_sector=p.allows("ad_sector"),
                                via_exception=self.rule == "ad_sector" and not p.ad, rule=self.rule))
        if self.dividends:
            self.trades[-1]["dividends_received"] = pos.dividends_received

    def day(self, date, i, bars, signals):
        number = len(self.daily)
        exposed = bool(self.positions)
        self.gross_traded = 0.
        # Mark the whole book at the same opening auction before booking any sale fees.
        opening_equity = self.cash
        dividends_received = 0.0
        survivors = []
        for pos in self.positions:
            bar = bars[pos.plan.isin][i]
            if self.dividends and len(bar) > DIVIDEND_YIELD:
                yield_today = bar[DIVIDEND_YIELD]
                if np.isfinite(yield_today) and yield_today != 0:
                    payment = pos.qty * pos.mark * yield_today
                    self.cash += payment
                    opening_equity += payment
                    dividends_received += payment
                    pos.dividends_received += payment
            op = bar[OP]
            opening_equity += pos.qty * (op if np.isfinite(op) else pos.mark)
            reason = ""
            if np.isfinite(op):
                if op <= pos.plan.hard:
                    reason = "stop at open"
                elif pos.pending:
                    reason = pos.pending
                elif op >= pos.plan.target:
                    reason = "target at open"
            if reason:
                self.sell(pos, bar, op, reason, date, number)
            else:
                survivors.append(pos)
        self.positions = survivors
        held = {pos.plan.isin for pos in survivors}
        sectors = Counter(pos.plan.sector for pos in survivors)
        opening_stops = []
        for p in self.queue:
            if len(self.positions) + len(opening_stops) == self.slots:
                break
            if ((self.one_per_stock and p.isin in held)
                    or (self.sector_cap is not None and sectors[p.sector] >= self.sector_cap)):
                continue
            share = self._entry_share(p)
            if not share > 0:
                continue
            bar = bars[p.isin][i]
            op = bar[OP]
            if not np.isfinite(op) or op >= p.target:
                continue
            unit = op * (1 + self.extra_slippage) * bar[BUY]
            qty = int(min(self.cash, share * opening_equity / self.slots) // unit)
            if qty < 1:
                continue
            debit = qty * unit
            pos = Position(p, date, number, op, qty, debit, op)
            self.cash -= debit
            self.gross_traded += qty * op
            exposed = True
            # Reserve the slot/stock even if this new entry gaps through its hard stop.
            if op <= p.hard:
                opening_stops.append((pos, bar))
            else:
                self.positions.append(pos)
            sectors[p.sector] += 1
            held.add(p.isin)
        for pos, bar in opening_stops:
            self.sell(pos, bar, bar[OP], "stop at open", date, number)
        remaining = []
        # Opening exits already freed slots. Intraday exits cannot finance that opening auction.
        # Record all intraday orders before time-limit closing fills for streak chronology.
        closing = []
        for pos in self.positions:
            p, bar = pos.plan, bars[pos.plan.isin][i]
            timeout = number - pos.entry_no + 1 >= 60
            if not np.isfinite(bar[OP]):
                if timeout:
                    # No price at the 60-session limit (delisted or suspended): book the exit at the last valid
                    # close so the slot cannot stay blocked forever. Uses no later data.
                    last = bar.copy(); last[SELL] = pos.sell_factor
                    self.sell(pos, last, pos.mark, "no price at session limit, last close", date, number)
                    continue
                if timeout and not pos.pending:
                    pos.pending = "session-limit after suspension"
            elif bar[LO] <= p.hard:
                self.sell(pos, bar, p.hard, "intraday stop touch", date, number)
                continue
            elif bar[HI] >= p.target:
                self.sell(pos, bar, p.target, "target touch", date, number)
                continue
            elif timeout:
                closing.append((pos, bar))
                continue
            else:
                pos.mark, pos.sell_factor = bar[CL], bar[SELL]
                ema_exit = self.rules.exit_below_ema50 and pos.mark < bar[EMA]
                level = np.fmin(bar[p.average], p.cap) if p.average >= 0 else np.nan
                if pos.mark < level and (not ema_exit or level > bar[EMA]):
                    pos.pending = "next-average close, sold at open"
                elif ema_exit:
                    pos.pending = "EMA50 close, sold at open"
            remaining.append(pos)
        for pos, bar in closing:
            self.sell(pos, bar, bar[CL], "session-limit close", date, number)
        self.positions = remaining
        equity = self.cash + sum(pos.qty * pos.mark for pos in remaining)
        self.daily.append(dict(date=date, equity=equity, cash=self.cash, positions=len(remaining),
                               fully_cash=not exposed, gross_traded=self.gross_traded))
        if self.dividends:
            self.daily[-1]["dividends_received"] = dividends_received
        held_close = {pos.plan.isin for pos in remaining}
        self.queue = [p for p in signals if self._allows(p)
                      and (not self.one_per_stock or p.isin not in held_close)]

    def frames(self):
        columns = [*TRADE_COLUMNS, "dividends_received"] if self.dividends else TRADE_COLUMNS
        return pd.DataFrame(self.daily).set_index("date"), pd.DataFrame(self.trades, columns=columns)


def calendar(start, end):
    dates = read_days(PRICE_INDEX, [], start, end).date
    return pd.DatetimeIndex(dates.dt.normalize().unique()).sort_values()


def add_dividend_yields(bars, sessions, reader=read_days):
    """Append ex-date yields to the corresponding stock's session-aligned replay bars."""
    for isin, values in bars.items():
        path = DATA / f"adjusted/day/{isin}.parquet"
        if "dividend_yield" in pq.read_schema(path).names:
            dividends = reader(path, ["dividend_yield"], sessions[0], sessions[-1])
            yields = dividends.set_index(dividends.date.dt.normalize()).dividend_yield.reindex(sessions)
            bars[isin] = np.column_stack((values, yields.to_numpy(float)))


def replay(start, end, rule, dividends=False):
    sessions = calendar(start, end)
    if sessions.empty:
        raise ValueError("No NSE sessions in interval")
    book = Portfolio(rule, dividends=dividends)
    for year in np.unique(sessions.year):
        chunk = sessions[sessions.year == year]
        carried = {p.plan.isin for p in book.positions} | {p.isin for p in book.queue}
        bars, plans = prepare(chunk, predictions(chunk[0], chunk[-1]), carried)
        if dividends:
            add_dividend_yields(bars, chunk)
        for i, date in enumerate(chunk):
            book.day(date, i, bars, plans.get(date, ()))
    return book.frames()


def trade_stats(trades):
    r = trades.r.to_numpy(float)
    streak = longest = 0
    for value in r:
        streak = streak + 1 if value < 0 else 0
        longest = max(longest, streak)
    return [len(r), longest, np.mean(r) if len(r) else np.nan, np.median(r) if len(r) else np.nan]


def partitions(daily, trades):
    for year, part in daily.groupby(daily.index.year):
        yield str(year), part, trades.loc[pd.to_datetime(trades.exit).dt.year == year]
    yield "Overall", daily, trades


def table(headers, rows):
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.3f}" if np.isfinite(v) else "—"
        return str(v)
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *["| " + " | ".join(map(fmt, row)) + " |" for row in rows], ""]


def report_section(rule, daily, trades):
    first = daily.index[0]
    # Include the prior session as the return and drawdown base, even in January.
    bench = {}
    for name, path, field in [("price", PRICE_INDEX, "close"), ("tri", TRI, "tri")]:
        b = read_days(path, [field], first - pd.Timedelta(days=30), daily.index[-1]).set_index("date")[field]
        if name == "price":
            previous = b.loc[b.index < first].index.max()
        bench[name] = b.sort_index()
    equity = pd.concat([pd.Series([INITIAL_CASH], index=[previous]), daily.equity])
    annual = yearly_returns(daily.equity, INITIAL_CASH)
    lines = [f"## {rule}", "", f"{len(trades):,} closed trades. Ending equity ₹{daily.equity.iloc[-1]:,.0f}"
             f" with {int(daily.positions.iloc[-1])} open positions.", ""]
    rows, extras, subsets = [], [], []
    for period, part, t in partitions(daily, trades):
        base = equity.index[equity.index.get_loc(part.index[0])-1]
        curve = equity.loc[base:part.index[-1]]
        perf = stats(curve)
        ret = curve.iloc[-1] / curve.iloc[0] - 1 if period == "Overall" else annual.loc[int(period)]
        n, streak, mean, median = trade_stats(t)
        rows.append([period, ret*100, perf["cagr"]*100, perf["max_drawdown"]*100, streak, n,
                     100*part.fully_cash.mean(), mean, median])
        r = curve.pct_change().dropna()
        downside = np.sqrt(r.clip(upper=0).pow(2).mean())
        # Turnover counts both legs at their unslipped reference prices, including open trades.
        turnover = part.gross_traded.sum() / curve.mean()
        b_returns = []
        for b in bench.values():
            values = b.reindex([base, part.index[-1]])
            b_returns.append(100*(values.iloc[-1]/values.iloc[0]-1))
        extras.append([period, *b_returns, perf["volatility"]*100, perf["sharpe"],
                       r.mean()*np.sqrt(252)/downside if downside else np.nan,
                       100*t.r.gt(0).mean(), turnover])
        if rule == "ad_sector":
            sub = t.loc[t.via_exception.eq(True)]
            n, streak, mean, median = trade_stats(sub)
            subsets.append([period, n, sub.r.sum(), mean, median, streak, sub.pnl.sum()])
        elif rule == "none":
            for gate in RULES[1:]:
                sub = t.loc[t[gate].eq(False)].r
                subsets.append([period, gate, len(sub), sub.sum(), sub.mean(),
                                sub.clip(lower=0).sum(), sub.clip(upper=0).sum()])
    lines += table(["Period", "Return %", "CAGR %", "Max DD %", "Longest losing streak", "Trades",
                    "Fully cash days %", "Mean R", "Median R"], rows)
    lines += table(["Period", "NIFTY 50 price %", "NIFTY 50 TRI %", "Volatility %", "Sharpe",
                    "Sortino", "Win %", "Gross turnover ×"], extras)
    if rule == "ad_sector":
        lines += ["### Trades admitted by the sector exception", ""]
        lines += table(["Period", "Trades", "Sum R", "Mean R", "Median R", "Longest losing streak", "P&L ₹"], subsets)
    if rule == "none":
        lines += ["### No-gate trades that each gate would have excluded", "",
                  "Gate flags refer to each trade’s signal close. Gross gains and losses are sums of positive and"
                  " negative realized R. These trades can overlap across gates.", ""]
        lines += table(["Period", "Gate off", "Trades", "Sum R", "Mean R", "Missed gains R", "Avoided losses R (signed)"],
                       subsets)
    return lines


def write_report(scope, start, end):
    lines = ["# the portfolio-rules study · Frozen model portfolio", "",
             f"{start.date()} through {end.date()} inclusive. Each completed rule starts with ₹1 crore in cash.",
             "", "Scores are ranked at the signal close. Opening exits can fund entries that morning. Equal scores"
             " use ISIN order. Sector capacity uses the signal’s the sector map or its size index. The exception requires"
             " an identified the sector map. Missing EMAs count in the member denominator and cast no above-EMA vote.",
             "", "Equity includes open positions marked at the last valid close. Fully cash days have zero stock"
             " exposure throughout the session. Trade statistics use exit year and execution order, with simultaneous"
             " fills in book order. Cash earns zero. Yearly drawdowns start at the previous year-end equity."
             " A suspension on session 60 defers liquidation to the next tradable open.",
             "", f"Daily equity and trade Parquets are in `{scope.relative_to(ROOT)}/<rule>/`.", ""]
    for rule in RULES:
        folder = scope / rule
        if (folder / "run.json").exists():
            meta = json.loads((folder / "run.json").read_text())
            lines += report_section(rule, pd.read_parquet(folder / "daily.parquet"),
                                    pd.read_parquet(folder / "trades.parquet"))
            lines += [f"Run time was {meta['seconds']:.1f} seconds for {meta['days']} sessions.", ""]
            study_start, study_end = local_day("2017-01-01"), local_day(ML_STUDY_CUTOFF)
            if (start, end) != (study_start, study_end):
                full_sessions = len(calendar(study_start, study_end))
                minutes = meta["seconds"] * full_sessions * len(RULES) / meta["days"] / 60
                lines += [f"At this smoke-run rate, four rules across {full_sessions:,} sessions would take"
                          f" approximately {minutes:.1f} minutes. Actual runtime depends on stock counts and I/O.", ""]
    dest = RESULTS / "portfolio_rules.md"
    with TemporaryDirectory(dir=RESULTS) as tmp:
        staged = Path(tmp) / dest.name
        part2 = ""
        if dest.exists():
            _, header, body = dest.read_text().partition("\n" + PART2_HEADER + "\n")
            part2 = header + body
        staged.write_text("\n".join(lines) + "\n" + part2)
        staged.replace(dest)


def count_run(meta):
    path = RESULTS / "configurations.md"
    marker = f"<!-- rules_run:{meta['id']} -->"
    with path.open("a+") as f:
        f.seek(0)
        if not any(marker in line for line in f):
            f.write(f"\n### the portfolio-rules study part 1 · {meta['rule']} · {meta['start']} to {meta['end']}\n\n"
                    f"One frozen portfolio configuration, {meta['days']} sessions, {meta['trades']} closed trades,"
                    f" {meta['seconds']:.1f} seconds. {marker}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", choices=(*RULES, "all"), required=True)
    parser.add_argument("--start", default="2017-01-01")
    parser.add_argument("--end", default=str(ML_STUDY_CUTOFF))
    parser.add_argument("--dividends", action="store_true", help="Credit ex-date dividends to cash")
    args = parser.parse_args(argv)
    start, end = local_day(args.start), local_day(args.end)
    if not local_day("2017-01-01") <= start <= end <= local_day(ML_STUDY_CUTOFF):
        parser.error("Requested interval outside the 2017–ML study cutoff window")
    scope = DATA / f"ml/portfolio_rules/{start.date()}_{end.date()}"
    if args.dividends:
        scope = scope.with_name(scope.name + "_dividends")
    scope.mkdir(parents=True, exist_ok=True)
    for rule in RULES if args.rule == "all" else (args.rule,):
        dest = scope / rule
        if (dest / "run.json").exists():
            meta = json.loads((dest / "run.json").read_text())
            status = "resumed"
        else:
            clock = perf_counter()
            daily, trades = replay(start, end, rule, args.dividends)
            with TemporaryDirectory(dir=scope) as tmp:
                staged = Path(tmp) / rule
                staged.mkdir()
                daily.to_parquet(staged / "daily.parquet")
                trades.to_parquet(staged / "trades.parquet", index=False)
                meta = dict(id=uuid4().hex, start=str(start.date()), end=str(end.date()), rule=rule,
                            days=len(daily), trades=len(trades), seconds=perf_counter()-clock)
                (staged / "run.json").write_text(json.dumps(meta))
                staged.rename(dest)
            status = "completed"
        count_run(meta)
        write_report(scope, start, end)
        print(f"{rule} {status} · {meta['days']} sessions · {meta['trades']} trades · {meta['seconds']:.1f}s")


if __name__ == "__main__":
    main()
