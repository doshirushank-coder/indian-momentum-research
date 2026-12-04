"""The label grid stop/target labels on the candidate build. Run with python -m src.models.labels."""
from __future__ import annotations

import tomllib
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.backtest.costs import DEFAULT_COSTS, price_fills
from src.backtest.simulator import Settings
from src.backtest.strategy_run import INITIAL_CASH
from src.config import ML_STUDY_CUTOFF, research_only
from src.models.candidates import DATA, OUTPUT as CANDIDATES, ROOT, ZONE, study_settings
from src.strategies.momentum_setup import ORDER, WIDE_NEXT

OUTPUT = DATA / "ml/labels.parquet"
REPORT = ROOT / "results/ml/labels_report.md"
KEY = ["isin", "date"]
INPUT = [*KEY, "close", "entry_date", "entry_open", "rider_name"]
OHLC = ["open", "high", "low", "close"]
TARGET, STOP, EMA50, TIMEOUT = range(1, 5)
TARGET_TOUCH, TARGET_OPEN, STOP_TOUCH, STOP_OPEN, NEXT_AVG, EMA_OPEN, LIMIT = range(1, 8)
REASONS = ("target touch", "target at open", "intraday stop touch", "stop at open",
           "next-average close, sold at open", "EMA50 close, sold at open", "session-limit close")


def _read(path, columns, cutoff, start=None):
    filters = [("date", "<=", pd.Timestamp(cutoff, tz=ZONE))]
    if start is not None:
        filters.append(("date", ">=", start))
    return pd.read_parquet(path, columns=columns, filters=filters)


def _names(cfg):
    stops = [f"atr{x:g}" for x in cfg["stops_atr"]]
    if cfg["stop_next_average"]:
        stops.append("next_avg")
    targets = [f"atr{x:g}" for x in cfg["targets_atr"]] + cfg["targets_pivot"]
    return stops, targets


@dataclass
class Costs:
    buy: pd.Series
    sell: pd.Series
    dp: float
    budget: float


@lru_cache
def _costs(slippage_bps):
    # the backtest engine cash flow is linear in traded value plus one fixed DP debit on sale.
    # Quote both sides once per tariff, using the backtest engine itself for taxes and slippage.
    with DEFAULT_COSTS.open("rb") as file:
        rates = tomllib.load(file)
    if rates["slippage_bps"] != slippage_bps:
        raise ValueError("the backtest engine and the ML study must agree on slippage")
    venues = list(rates["exchange"])
    unit = pd.DataFrame({"exchange": venues, "open": 1., "shares": 1})
    buy = price_fills(unit, DEFAULT_COSTS).set_index("exchange")
    sell = price_fills(unit.assign(shares=-1), DEFAULT_COSTS).set_index("exchange")
    return Costs(-buy.cash_flow, sell.cash_flow + sell.dp, rates["dp_sell_inr"],
                 INITIAL_CASH / Settings.load().slots)


def _tariffs(bars, costs):
    venue = bars.exchange.copy()
    for tariff in costs.buy.index:
        if tariff.startswith("BSE_"):
            groups = tariff.split("_")[1:]
            venue = venue.mask(bars.exchange.eq("BSE") & bars.series.isin(groups), tariff)
    if (~venue.dropna().isin(costs.buy.index)).any():
        raise ValueError("Unknown exchange in adjusted bars")
    return venue


def _initial_average(signal, riders, close):
    # the setup screener gives the rider priority. The fallback uses the first qualifying name
    # in ORDER, even when a candidate build' averages are not fully stacked.
    buy_at = np.full(len(signal), None, dtype=object)
    for name in reversed(ORDER):
        buy_at[signal[name].to_numpy(float) <= close] = name
    buy_at = riders.where(riders.isin(ORDER), buy_at)
    return buy_at.map(WIDE_NEXT)


def _first(mask):
    """First True column per row, or the window length if there is none."""
    return np.where(mask.any(axis=1), mask.argmax(axis=1), mask.shape[1])


def stock_labels(candidates, bars, sessions, study, cutoff=ML_STUDY_CUTOFF):
    """Label one ISIN. All offsets count market sessions, entry is session one."""
    if cutoff > ML_STUDY_CUTOFF:
        raise ValueError("Cutoff exceeds ML_STUDY_CUTOFF")
    c = research_only(candidates, cutoff=cutoff).reset_index(drop=True)
    bars = research_only(bars, cutoff=cutoff).set_index("date")
    sessions = sessions[sessions <= pd.Timestamp(cutoff, tz=ZONE)]
    if not len(sessions) or sessions.has_duplicates or not sessions.is_monotonic_increasing:
        raise ValueError("Expected an ordered nonempty NSE session calendar")
    d = bars.reindex(sessions)
    tradable = d.bad_price.eq(False).fillna(False).to_numpy(bool)
    prices = d[OHLC].to_numpy(float)
    tradable = tradable & np.all(np.isfinite(prices) & (prices > 0), axis=1)
    d.loc[~tradable, OHLC] = np.nan
    s = sessions.get_indexer(c.date)
    e = sessions.get_indexer(c.entry_date)
    on_calendar = (s >= 0) & (e == s + 1)
    signal = d.reindex(c.date).reset_index(drop=True)
    close = c.close.to_numpy(float)
    entry = c.entry_open.to_numpy(float)
    if (not np.array_equal(close[on_calendar], signal.close.to_numpy()[on_calendar])
            or not np.array_equal(entry[on_calendar], d.open.to_numpy()[e[on_calendar]])):
        raise ValueError("the candidate build signal close or entry open disagrees with adjusted candles")

    cfg, fixed = study["labels"], study["fixed"]
    horizon = cfg["horizon"]
    costs = _costs(cfg["slippage_bps"])
    venue = _tariffs(d, costs)
    if venue[tradable].isna().any():
        raise ValueError("Missing exchange on a tradable bar")
    buy_unit = entry * venue.map(costs.buy).to_numpy(float)[e]
    qty = np.floor(costs.budget / buy_unit)
    valid_entry = on_calendar & np.isfinite(entry) & (entry > 0)
    # decided 2026-12-01: no trade in stocks that barely move (50-day average ATR% < min_atr_pct_50; the pattern detectors gate)
    if "atr_pct_50" in signal:
        atr50 = signal.atr_pct_50.to_numpy(float)
        tradeable_vol = np.isfinite(atr50) & (atr50 >= cfg.get("min_atr_pct_50", 0.0))
    else:
        tradeable_vol = np.ones(len(c), bool)
    out = {k: c[k] for k in KEY}
    for length in cfg["forward_returns"]:
        end = e + length - 1
        available = valid_entry & (end < len(d))
        last = d.close.to_numpy()[end.clip(0, len(d) - 1)]
        ret = np.where(available, last / entry - 1, np.nan).astype("float32")
        out[f"forward_{length}"] = pa.array(ret, from_pandas=True)

    offsets = np.arange(horizon)
    days = e[:, None] + offsets
    # An out-of-range date is never an executable session. Clip only for safe indexing.
    inside = (days >= 0) & (days < len(d))
    days = days.clip(0, len(d) - 1)
    traded = inside & tradable[days]
    op, hi, lo, cl = (d[name].to_numpy(float)[days] for name in OHLC)
    # the exit simulator carries a close order across a suspension to the next tradable open.
    previous = np.maximum.accumulate(np.where(tradable, np.arange(len(d)), -1))
    prev = np.r_[-1, previous[:-1]][days]
    after_entry = traded & (prev >= e[:, None]) & (offsets > 0)
    prev = prev.clip(0)
    prev_close = d.close.to_numpy(float)[prev]
    prev_ema = d.ema_50.to_numpy(float)[prev]
    ema_exit = after_entry & fixed["exit_below_ema50"] & (prev_close < prev_ema)

    atr = signal.atr_14.to_numpy(float)
    atr = np.where(atr > 0, atr, np.nan)
    hard = close * (1 - fixed["max_loss"])
    stops = [np.maximum(hard, close - x * atr) for x in cfg["stops_atr"]]
    avg_exit = np.zeros_like(traded)
    if cfg["stop_next_average"]:
        initial = _initial_average(signal, c.rider_name, close)
        avg_level = np.full(len(c), np.nan)
        for name in set(WIDE_NEXT.values()):
            rows = initial.eq(name).fillna(False).to_numpy(bool)
            avg_level[rows] = signal[name].to_numpy(float)[rows]
            # decided 2026-12-01 (review §14): never risk less than 1 x ATR — the close-exit level is the lower of the
            # moving average and close - min_risk_atr x ATR at the signal
            moving = np.fmin(d[name].to_numpy(float)[prev[rows]],
                             (close - cfg.get("min_risk_atr", 0.0) * atr)[rows][:, None])
            # the exit simulator chooses the higher breached level; EMA50 wins an exact tie.
            avg_exit[rows] = (after_entry[rows] & (prev_close[rows] < moving)
                              & (~ema_exit[rows] | (moving > prev_ema[rows])))
        stops.append(np.fmax(hard, np.fmin(avg_level, close - cfg.get("min_risk_atr", 0.0) * atr)))

    forecast = signal.pivot_in_forecast_window.astype("boolean").fillna(False).to_numpy(bool)
    targets = [close + x * atr for x in cfg["targets_atr"]]
    targets.extend(np.where(forecast, signal[f"ppf_m_{p}"], signal[f"pp_m_{p}"])
                   for p in cfg["targets_pivot"])
    row = np.arange(len(c))
    stop_names, target_names = _names(cfg)
    # Signal-close plans share the exact levels used by the outcome simulation.
    for name, stop in zip(stop_names, stops):
        risk_pct = np.where(on_calendar, (close - stop) / close, np.nan)
        out[f"{name}__risk_pct"] = pa.array(risk_pct, from_pandas=True)
    for name, target in zip(target_names, targets):
        reward_pct = np.where(on_calendar, (target - close) / close, np.nan)
        out[f"{name}__reward_pct"] = pa.array(reward_pct, from_pandas=True)
    # The day and intraday phase together order independent stop and target events.
    # Phase order: opening stop, pending close order, opening target, low, high, timeout.
    target_events = []
    for target in targets:
        day = _first(traded & (hi >= target[:, None]))
        gap = op[row, day.clip(max=horizon-1)] >= target
        target_events.append((day * 6 + np.where(gap, 2, 4), gap))

    complete = valid_entry & tradeable_vol & (e + horizon <= len(d)) & (qty > 0)
    sell_factor = venue.map(costs.sell).to_numpy(float)
    buy_value = qty * buy_unit
    for stop_name, stop in zip(stop_names, stops):
        is_average = stop_name == "next_avg"
        standing = hard if is_average else stop
        pending = (ema_exit | avg_exit) if is_average else ema_exit
        day = _first(traded & ((lo <= standing[:, None]) | pending))
        at = (row, day.clip(max=horizon-1))
        gap = op[at] <= standing
        close_order = pending[at] & ~gap
        next_avg = close_order & is_average & avg_exit[at]
        stop_event = day * 6 + np.select([gap, close_order], [0, 1], default=3)
        stop_reason = np.select([gap, next_avg, close_order], [STOP_OPEN, NEXT_AVG, EMA_OPEN], default=STOP_TOUCH)
        risk = close - stop
        price_tol = 4 * np.spacing(close)
        for target_name, target, (target_event, target_gap) in zip(target_names, targets, target_events):
            win = target_event < stop_event
            first = np.minimum(target_event, stop_event)
            timeout = first >= horizon * 6
            held = np.minimum(first // 6 + 1, horizon)
            at_exit = (row, held - 1)
            reason = np.where(timeout, LIMIT, np.where(win, np.where(target_gap, TARGET_OPEN, TARGET_TOUCH), stop_reason))
            outcome = np.select([timeout, win, reason == EMA_OPEN], [TIMEOUT, TARGET, EMA50], default=STOP)
            exit_price = np.select([timeout, reason == TARGET_TOUCH, reason == STOP_TOUCH],
                                   [cl[at_exit], target, standing], default=op[at_exit])
            # Allow a few price ulps for algebraically exact 2:1 ATR pairs.
            reward = target - close
            rr_ok = reward + price_tol >= fixed["min_reward_risk"] * risk
            # planned risk >= min_risk_atr x ATR (review §14); if 1 ATR exceeds the 8% cap the trade is not taken
            risk_ok = risk + price_tol >= cfg.get("min_risk_atr", 0.0) * atr
            # decided 2026-12-01: if the entry day opens at or above the target, the target is gone — no trade
            below_target = entry < target
            valid = (complete & (risk > price_tol) & risk_ok & below_target & (reward > 0) & rr_ok & np.isfinite(target)
                     & traded[at_exit] & np.isfinite(exit_price))
            cash_back = qty * exit_price * sell_factor[days[at_exit]] - costs.dp
            with np.errstate(divide="ignore", invalid="ignore"):
                realized = (cash_back / buy_value - 1) / (risk / close)
            pair = f"{stop_name}__{target_name}"
            for field, values in (("outcome", outcome), ("hit", win & ~timeout),
                                  ("exit_reason", reason), ("sessions", held)):
                out[f"{pair}__{field}"] = pa.array(values.astype("int8"), mask=~valid)
            out[f"{pair}__r"] = pa.array(realized.astype("float32"), mask=~valid)
    return pa.table(out)


def _stock_inputs(isin, first, study):
    pivots = study["labels"]["targets_pivot"]
    columns = ["pivot_in_forecast_window", *(f"{prefix}_{p}" for prefix in ("pp_m", "ppf_m") for p in pivots)]
    frames = []
    for folder, fields in [("adjusted/day", [*OHLC, "exchange", "series", "bad_price"]),
                           ("features/core/day", [*ORDER, "atr_14"]), ("features/pivots", columns)]:
        frames.append(_read(DATA / folder / f"{isin}.parquet", ["date", *fields], ML_STUDY_CUTOFF, first))
    bars, core, piv = frames
    # 50-day average ATR% (the core indicators ATR14 / close), as the pattern detectors gate; read ~6 months earlier for its history
    early = _read(DATA / "features/core/day" / f"{isin}.parquet", ["date", "atr_14"], ML_STUDY_CUTOFF,
                  first - pd.Timedelta(days=200))
    close = _read(DATA / "adjusted/day" / f"{isin}.parquet", ["date", "close"], ML_STUDY_CUTOFF,
                  first - pd.Timedelta(days=200))
    hist = early.merge(close, on="date", how="inner").sort_values("date")
    hist["atr_pct_50"] = (hist.atr_14 / hist.close).rolling(50, min_periods=20).mean()
    out = bars.merge(core, on="date", how="left", validate="1:1").merge(piv, on="date", how="left", validate="1:1")
    return out.merge(hist[["date", "atr_pct_50"]], on="date", how="left", validate="1:1")


def _report(path, study, off_calendar):
    """Aggregate the persisted labels in bounded batches, including every configured pair."""
    stops, targets = _names(study["labels"])
    pairs = [f"{stop}__{target}" for stop in stops for target in targets]
    starts = pd.DatetimeIndex(study["validation"]["blocks"], tz=ZONE)
    count = np.zeros((len(starts), len(pairs)), dtype=np.int64)
    hits = np.zeros_like(count)
    total_r = np.zeros_like(count, dtype=float)
    forward = study["labels"]["forward_returns"]
    coverage = np.zeros((len(starts), 1 + len(forward)), dtype=np.int64)
    columns = ["date", *(f"forward_{n}" for n in forward),
               *(f"{p}__{field}" for p in pairs for field in ("hit", "r"))]
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=16000):
        frame = batch.to_pandas()
        block = starts.searchsorted(frame.date, side="right") - 1
        if (block < 0).any():
            raise ValueError("Signal predates study")
        for i, group in frame.groupby(block):
            coverage[i] += [len(group), *(group[f"forward_{n}"].count() for n in forward)]
            h = group[[f"{p}__hit" for p in pairs]].to_numpy(float)
            r = group[[f"{p}__r" for p in pairs]].to_numpy(float)
            if not np.array_equal(np.isfinite(h), np.isfinite(r)):
                raise ValueError("Hit and realized R coverage differ")
            count[i] += np.isfinite(h).sum(axis=0)
            hits[i] += np.nansum(h, axis=0).astype("int64")
            total_r[i] += np.nansum(r, axis=0)

    rows = coverage[:, 0].sum()
    cfg = study["labels"]
    fixed = study["fixed"]
    costs = _costs(cfg["slippage_bps"])
    lines = ["# the label grid stop and target labels", "",
             f"{rows:,} the candidate build × {len(pairs)} pairs give {rows*len(pairs):,} possible labels. "
             f"{count.sum():,} have an outcome and net R through {ML_STUDY_CUTOFF}. "
             "The tables describe the study sample. Pair selection belongs inside each training fold.", "",
             "## Reading the Parquet", "",
             "Join on `isin` and signal `date`. Each `stop__target__field` column holds one value per candidate. "
             "The integer fields are nullable int8. R and the simple forward returns are nullable float32.", "",
             "Outcome codes are 1 target, 2 stop, 3 EMA50 and 4 timeout. Hit is 1 only for a target. "
             "Sessions include both the entry and exit sessions. Exit reason codes are " +
             ", ".join(f"{i} {reason}" for i, reason in enumerate(REASONS, 1)) + ".", "",
             f"ATR(14), pivot targets and planned risk use the signal close. Forecast-window signals use developing "
             f"monthly pivots. A positive risk and reward/risk ≥ {fixed['min_reward_risk']:g} are required. "
             f"Every pair has an intraday floor {fixed['max_loss']:.0%} below the signal close. "
             "Differences within four float64 price spacings are treated as rounding at zero risk and at the RR boundary. "
             "Small positive risks above this tolerance are retained and can give extreme R on next-open exits. "
             "The next-average pair follows the setup screener' rider or first eligible support average and WIDE_NEXT. "
             "Its signal-day level sets planned risk, and its subsequent closes trigger next-open sales. "
             "When both averages break, the higher breached average determines the reason, with EMA50 first on a tie.", "",
             "Opening stop gaps take priority, then a pending close exit, then opening target gaps. "
             "An intraday touch of both levels resolves to the stop. A close exit waits for a tradable open. "
             f"The {cfg['horizon']}th session closes a remaining trade. "
             "Bad and absent candles cannot supply a fill or endpoint close.", "",
             f"Pair labels require all {cfg['horizon']} NSE sessions to fall inside the study calendar, including "
             "for early exits. Each forward return independently uses its horizon close divided by the candidate build entry open "
             "minus one, before costs. Missing endpoint prices leave that return empty. "
             f"{off_calendar:,} candidates with a signal or entry outside consecutive NIFTY 50 sessions retain their "
             "keys and have empty labels.", "",
             f"R divides the net cash return on the actual buy debit by planned risk as a fraction of signal close. "
             f"Each hypothetical trade uses a fixed ₹{costs.budget:,.0f} allocation (the strategy backtest starting cash per slot), "
             f"whole shares, the backtest engine delivery charges, one ₹{costs.dp:g} DP debit per sale and {cfg['slippage_bps']} bp "
             "adverse slippage per side. Each fill uses its dated exchange and the BSE group tariff where recorded.", "",
             "## Coverage by signal date", "",
             "| Block | First signal date in block | Candidates | " + " | ".join(f"{n}-session returns" for n in forward) + " |",
             "| --- | --- | ---: | " + " | ".join("---:" for _ in forward) + " |"]
    for i, first in enumerate(starts):
        lines.append(f"| {i+1} | {first.date()} | " + " | ".join(f"{v:,}" for v in coverage[i]) + " |")
    lines.extend(["", "Hit rates and mean R use the count of populated labels for that pair and block. "
                  "Every candidate has equal weight.", ""])
    for title, counts, wins, sums in [
        ("All blocks", count.sum(axis=0), hits.sum(axis=0), total_r.sum(axis=0)),
        *((f"Block {i+1} from {start.date()}", count[i], hits[i], total_r[i]) for i, start in enumerate(starts)),
    ]:
        lines.extend([f"## {title}", "", "| Stop | Target | Labels | Hit rate | Mean R |",
                      "| --- | --- | ---: | ---: | ---: |"])
        for pair, n, won, summed in zip(pairs, counts, wins, sums):
            stop, target = pair.split("__")
            values = f"{won/n:.2%} | {summed/n:.4f}" if n else "— | —"
            lines.append(f"| {stop} | {target} | {n:,} | {values} |")
        lines.append("")
    return "\n".join(lines)


def build():
    study = study_settings()
    c = _read(CANDIDATES, INPUT, ML_STUDY_CUTOFF)
    if c.duplicated(KEY).any():
        raise ValueError("Duplicate the candidate build")
    dates = _read(ROOT / "data/raw/day/NSE_NIFTY 50.parquet", ["date"], ML_STUDY_CUTOFF)
    sessions = pd.DatetimeIndex(dates.date.dt.normalize().unique()).sort_values()
    signal, entry = sessions.get_indexer(c.date), sessions.get_indexer(c.entry_date)
    off_calendar = np.count_nonzero((signal < 0) | (entry != signal + 1))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as temp:
        path = Path(temp) / OUTPUT.name
        batch = []
        batch_rows = written = 0
        schema = None
        with ExitStack() as stack:
            for i, (isin, group) in enumerate(c.groupby("isin", sort=True), 1):
                first = group.date.min()
                bars = _stock_inputs(isin, first, study)
                table = stock_labels(group, bars, sessions[sessions >= first], study)
                if schema is None:
                    schema = table.schema
                    writer = stack.enter_context(pq.ParquetWriter(path, schema, compression="zstd"))
                batch.append(table)
                batch_rows += len(table)
                if batch_rows >= 12000:
                    writer.write_table(pa.concat_tables(batch))
                    written += batch_rows
                    batch, batch_rows = [], 0
                if i % 400 == 0:
                    print(f"{i:,} stocks labelled", flush=True)
            if batch:
                writer.write_table(pa.concat_tables(batch))
                written += batch_rows
        if written != len(c):
            raise ValueError("Output coverage differs from the candidate build")
        report = _report(path, study, off_calendar)
        path.replace(OUTPUT)
        REPORT.write_text(report)
    print(f"{written:,} candidate rows written", flush=True)


if __name__ == "__main__":
    build()
