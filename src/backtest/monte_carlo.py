"""Monte Carlo risk ranges for the frozen the price-only rerun walk-forward history."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "data/price_only/root/data/processed/ml"
INPUT = ML / "holdout/backtests/2017-01-01_2025-11-23_1000000.0_dividends"
OUTPUT = ML / "monte_carlo"
REPORT = ROOT / "results/ml/monte_carlo.md"
METHODS = ("reshuffle", "resample", "monthly_block")
QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)
CAPITAL = 1_000_000.0


def dates_of(values):
    return pd.DatetimeIndex(values).tz_localize(None).normalize()


def load_history():
    from src.config import ML_STUDY_CUTOFF

    daily = pd.read_parquet(INPUT / "daily.parquet", columns=["equity"]).sort_index()
    trades = pd.read_parquet(INPUT / "trades.parquet", columns=["exit", "pnl", "buy_debit"])
    dates = dates_of(daily.index)
    exits = dates_of(trades.exit)
    order = exits.argsort(kind="stable")
    equity = daily.equity.to_numpy()
    returns = (trades.pnl / trades.buy_debit).to_numpy()[order]
    if (dates.has_duplicates or dates.hasnans or not exits.isin(dates).all()
            or dates[-1].date() > pd.Timestamp(ML_STUDY_CUTOFF).date()
            or not np.isfinite(equity).all() or np.any(equity <= 0)
            or not np.isfinite(returns).all() or np.any(trades.buy_debit <= 0)
            or np.any(1 + 0.1 * returns <= 0)):
        raise ValueError("Invalid the price-only rerun history or observations outside the study window")
    return dates, equity, exits[order], returns


def draw_trades(returns, count, method, rng):
    rows = np.broadcast_to(returns, (count, len(returns)))
    if method == "reshuffle":
        return rng.permuted(rows, axis=1)
    if method == "resample":
        return rng.choice(returns, size=rows.shape)
    raise ValueError(method)


def sequential_equity(returns):
    return CAPITAL * np.cumprod(1 + 0.1 * returns, axis=1)


def losing_streak(returns):
    idx = np.arange(1, returns.shape[1] + 1)
    last_nonloss = np.maximum.accumulate(np.where(returns < 0, 0, idx), axis=1)
    return (idx - last_nonloss).max(axis=1)


def measures(equity, dates, observed=None):
    """Rows are paths, column zero is starting capital, ties recover a peak."""
    days = (dates - dates[0]).days.to_numpy()
    peak = np.maximum.accumulate(equity, axis=1)
    at_peak = equity >= peak
    if observed is None:
        observed = np.ones(len(days), dtype=bool)
    last_peak = np.maximum.accumulate(np.where(at_peak & observed, days, 0), axis=1)
    # Include the recovery date and any outstanding drawdown at path end.
    duration = np.where(~at_peak[:, :-1], days[1:] - last_peak[:, :-1], 0)
    open_duration = np.where(at_peak, 0, days - last_peak)
    growth = equity[:, -1] / equity[:, 0]
    out = {
        "growth": growth,
        "cagr": growth ** (365.25 / days[-1]) - 1,
        "max_drawdown": (equity / peak - 1).min(axis=1),
        "underwater_days": np.maximum(duration.max(axis=1), open_duration.max(axis=1)),
    }
    starts = np.searchsorted(days, days - 365, side="right") - 1
    valid = starts >= 0
    rolling = equity[:, valid] / equity[:, starts[valid]] - 1
    rolling = np.where(observed[..., valid], rolling, np.inf)
    worst = rolling.min(axis=1, initial=np.inf)
    out["worst_12m"] = np.where(np.isfinite(worst), worst, np.nan)
    ends = np.flatnonzero(np.r_[dates.year[:-1] != dates.year[1:], True])
    prior = 0
    for end in ends:
        if end > 0:
            out[f"year_{dates[end].year}"] = equity[:, end] / equity[:, prior] - 1
        prior = end
    return pd.DataFrame(out)


def trade_measures(paths, dates, exits):
    values = sequential_equity(paths)
    equity = np.column_stack((np.full(len(paths), CAPITAL), values, values[:, -1]))
    timeline = dates[:1].append(exits).append(dates[-1:])
    out = measures(equity, timeline)
    out["losing_streak"] = losing_streak(paths)
    # Include cash-only years even when no trade exited in the year.
    previous = equity[:, 0]
    for year in range(dates[0].year, dates[-1].year + 1):
        end = timeline.year.searchsorted(year, side="right") - 1
        out[f"year_{year}"] = equity[:, end] / previous - 1
        previous = equity[:, end]
    return out


def month_blocks(dates, equity):
    factors = equity / np.r_[CAPITAL, equity[:-1]]
    periods = dates.to_period("M")
    return [(dates[periods == p].day.to_numpy(), factors[periods == p])
            for p in periods.unique()]


def block_paths(blocks, choices, first_month):
    """Transplant each sampled month's ordered daily factors onto its target month."""
    months = pd.period_range(first_month, periods=choices.shape[1], freq="M")
    dates = pd.date_range(months[0].start_time - pd.Timedelta(days=1),
                          months[-1].end_time.normalize())
    factors = np.ones((len(choices), len(dates)))
    observed = np.zeros(factors.shape, dtype=bool)
    observed[:, 0] = True
    offset = 0
    for month, selected in zip(months, choices.T):
        length = month.days_in_month
        for source in np.unique(selected):
            days, values = blocks[source]
            # Reserve a distinct day for every remaining bar in a shorter month.
            target = np.minimum(days, length - np.arange(len(days) - 1, -1, -1))
            cells = np.ix_(selected == source, offset + target)
            factors[cells] = values
            observed[cells] = True
        offset += length
    return CAPITAL * factors.cumprod(axis=1), dates, observed


def run(paths=10_000, seed=49):
    if paths < 1:
        raise ValueError("paths must be positive")
    dates, equity, exits, returns = load_history()
    blocks = month_blocks(dates, equity)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for method, stream in zip(METHODS, np.random.SeedSequence(seed).spawn(3)):
        rng = np.random.default_rng(stream)
        batches = []
        for start in range(0, paths, 128):
            count = min(128, paths - start)
            if method == "monthly_block":
                choices = rng.integers(len(blocks), size=(count, 108))
                batch = measures(*block_paths(blocks, choices, dates[0].to_period("M")))
                batch["losing_streak"] = np.nan
            else:
                batch = trade_measures(draw_trades(returns, count, method, rng), dates, exits)
            batches.append(batch)
        pd.concat(batches, ignore_index=True).to_parquet(OUTPUT / f"{method}.parquet", index=False)


def probabilities(frame):
    years = frame[sorted(c for c in frame if c.startswith("year_"))].to_numpy() < 0
    result = {f"Max DD below −{pct}%": (frame.max_drawdown < -pct / 100).mean()
              for pct in (20, 25, 30)}
    result["Any losing year"] = years.any(axis=1).mean()
    result["Two consecutive losing years"] = (years[:, 1:] & years[:, :-1]).any(axis=1).mean()
    result["Growth below 1.166⁹"] = (frame.growth < 1.166 ** 9).mean()
    return result


def distribution(series, actual):
    values = series.dropna()
    if values.empty:
        return [np.nan] * 6
    return [*values.quantile(QUANTILES), ((values < actual).mean() +
                                         0.5 * (values == actual).mean())]


def formatted(value, spec):
    return "n/a" if pd.isna(value) else format(value, spec)


def report():
    dates, equity, exits, returns = load_history()
    actual = measures(np.r_[CAPITAL, equity][None, :], dates[:1].append(dates)).iloc[0].copy()
    actual["losing_streak"] = losing_streak(returns[None, :])[0]
    identity = trade_measures(returns[None, :], dates, exits).iloc[0]
    lines = ["# the Monte Carlo study risk ranges", "", "## Sequential-model approximation", "",
             "| History | Final equity (₹) | CAGR | Max drawdown |",
             "|---|---:|---:|---:|"]
    for label, row in [("Actual daily equity", actual), ("Actual trade order", identity),
                       ("Model minus actual", identity - actual)]:
        lines.append(f"| {label} | {CAPITAL * row.growth:,.0f} | {row.cagr:.2%} | {row.max_drawdown:.2%} |")
    lines += ["", "Annual returns include partial calendar years. The monthly bootstrap samples "
              "observed months, including the partial final month, into 108 calendar months. "
              "Rolling returns use the last equity at or before the 365-day lookback date. "
              "Actual percentiles use midranks, with ties given half weight."]
    for method in METHODS:
        frame = pd.read_parquet(OUTPUT / f"{method}.parquet")
        lines += ["", f"## {method} ({len(frame):,} paths)", "",
                  "| Measure | P5 | P25 | P50 | P75 | P95 | Actual | Actual percentile |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for col in frame:
            quantiles = distribution(frame[col], actual[col])
            spec = ".2f" if col in ("growth", "underwater_days", "losing_streak") else ".2%"
            cells = [formatted(v, spec) for v in quantiles[:5]]
            cells += [formatted(actual[col], spec) if frame[col].notna().any() else "n/a",
                      formatted(quantiles[-1], ".1%")]
            lines.append("| " + " | ".join([col, *cells]) + " |")
        lines += ["", "| Event | Probability |", "|---|---:|"]
        for event, prob in probabilities(frame).items():
            lines.append(f"| {event} | {prob:.2%} |")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    simulation = sub.add_parser("run")
    simulation.add_argument("--paths", type=int, default=10_000)
    simulation.add_argument("--seed", type=int, default=49)
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "run":
        run(args.paths, args.seed)
    else:
        report()
