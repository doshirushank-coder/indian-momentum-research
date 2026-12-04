"""The breadth-variant study robustness study. Run with the price-only rerun-only sandbox on PYTHONPATH."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.backtest import ml_holdout as h, ml_portfolio as p


# Import the data root from the active portfolio module, including when this script
# is invoked by absolute path from inside the price-only rerun sandbox.
ROOT = p.ROOT
OUTPUT = ROOT / "data/processed/ml/breadth_variants"
REPORT = ROOT / "results/ml/breadth_variants.md"
VARIANTS = ("30", "40", "50", "55", "60", "65", "70", "R1", "R2")
CAPITAL = 1_000_000
BREADTH = "breadth_above_ema50_pct"
# Five equal calendar blocks of 2017-01-01 .. 2025-11-23: only ~3.5 of the five blocked-CV blocks
# fall inside the walk-forward backtest, so the reviewed '4 of 5 blocks' rule is applied to equal blocks of the test period.
BLOCK_STARTS = ('2017-01-01', '2018-10-12', '2020-07-23', '2022-05-04', '2024-02-13')
PHASES = {
    "2018": ("2018-01-01", "2018-12-31"),
    "COVID": ("2020-01-20", "2020-08-31"),
    "2022": ("2022-01-01", "2022-12-31"),
    "Sep 2024–Mar 2025": ("2024-09-01", "2025-03-31"),
}
SEED = 47


def session_breadth(sessions, scores):
    if not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Expected unique sessions in date order")
    values = scores[["date", BREADTH]].drop_duplicates()
    if values.date.duplicated().any() or not values.date.isin(sessions).all():
        raise ValueError("Expected one breadth value per prediction session")
    if not values[BREADTH].between(0, 100).all():
        raise ValueError("Missing or invalid breadth on a prediction day")
    return values.set_index("date")[BREADTH].reindex(sessions)


def gate(breadth, variant):
    if variant in VARIANTS[:7]:
        return breadth.ge(int(variant))
    if variant == "the price-only rerun":  # Reproduction check only.
        return breadth.ge([p.THRESHOLDS[year] for year in breadth.index.year])
    if variant == "R1":
        window = 20
        rebound = breadth - breadth.rolling(window, min_periods=1).min()
        recovery = breadth.ge(40) & rebound.ge(15)
        recovery.iloc[:window - 1] = False
        return breadth.ge(60) | recovery
    if variant == "R2":
        window = 10
        mean = breadth.rolling(window, min_periods=1).mean()
        recovery = breadth.ge(40) & breadth.gt(mean)
        recovery.iloc[:window - 1] = False
        return recovery
    raise ValueError(f"Unknown variant {variant!r}")


def replay(variant, start=h.BT_START, end=h.STUDY_END):
    if not h.BT_START <= start <= end <= h.STUDY_END:
        raise ValueError("the breadth-variant study replay outside the ML study period")
    sessions = p.calendar(start, end)
    scores = p.predictions(start, end)
    on = gate(session_breadth(sessions, scores), variant)
    encoded = scores.copy()
    encoded[BREADTH] = 100 * encoded.date.map(on).astype(int)
    daily, trades = h.simulate(sessions, encoded, threshold=60, capital=CAPITAL, dividends=True)
    return daily.assign(gate_on=on), trades


def book_paths(variant):
    directory = OUTPUT / variant
    return directory / "daily.parquet", directory / "trades.parquet"


def run(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}")
    daily_path, trades_path = book_paths(variant)
    if daily_path.is_file() and trades_path.is_file():
        return daily_path.parent
    daily, trades = replay(variant)
    daily_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=daily_path.parent) as tmp:
        stage = Path(tmp)
        h.save_book(stage, daily, trades)
        for path in (trades_path, daily_path):
            (stage / path.name).replace(path)
    return daily_path.parent


def switches(on):
    """Charge a switch to its session, including the first day of a new block/year."""
    return on.ne(on.shift(fill_value=on.iloc[0]))


def month_bootstrap(difference):
    """Paired full calendar-month blocks, drawn with replacement; weight by days."""
    if difference.empty or not np.isfinite(difference).all():
        raise ValueError("Expected finite, aligned daily differences")
    groups = difference.groupby([difference.index.year, difference.index.month]).agg(["sum", "size"])
    draws = np.random.default_rng(SEED).integers(len(groups), size=(2_000, len(groups)))
    means = groups["sum"].to_numpy()[draws].sum(axis=1) / groups["size"].to_numpy()[draws].sum(axis=1)
    return np.quantile(252 * means, [0.025, 0.975])


def decision(wins, block_count, lower, dd_difference):
    """Drawdown is signed (negative). Differences and CI limits are fractions."""
    if lower <= 0 or dd_difference < -0.03 - 1e-12:
        return "Fail"
    if block_count != 5:
        return "Unresolved (block count)"
    return "Pass" if wins >= 4 else "Fail"


def returns(daily):
    return daily.equity.div(daily.equity.shift(1, fill_value=CAPITAL)).sub(1)


def phase_stats(daily, trades, start, end):
    on = daily.gate_on
    starts = on & ~on.shift(fill_value=False)
    forward = daily.equity.shift(-20).div(daily.equity).sub(1)
    part = daily.loc[start:end]
    episodes = starts.loc[part.index]
    outcomes = forward.loc[episodes.index[episodes]]
    ret = (1 + returns(daily).loc[part.index]).prod() - 1
    count = trades.exit.isin(part.index).sum()
    return [100 * ret, count, len(outcomes), outcomes.count(), outcomes.lt(0).sum()]


def periods(index):
    yield "Overall", "Study", index
    for n, start in enumerate(BLOCK_STARTS):
        end = (p.local_day(BLOCK_STARTS[n + 1]) - pd.Timedelta(days=1)
               if n + 1 < len(BLOCK_STARTS) else h.STUDY_END)
        label = f"{start} to {end.date()}"
        yield "Blocked CV", label, index[(index >= p.local_day(start)) & (index <= end)]
    for year in index.year.unique():
        yield "Year", str(year), index[index.year == year]


def benchmark_curves(sessions):
    start = sessions[0] - pd.Timedelta(days=30)
    price = p.read_days(p.PRICE_INDEX, ["close"], start, sessions[-1]).set_index("date").close
    tri = p.read_days(p.TRI, ["tri"], start, sessions[-1]).set_index("date").tri
    prior = price.index[price.index < sessions[0]].max()
    dates = sessions.insert(0, prior)
    bench = pd.DataFrame({"Price": price, "TRI": tri}).reindex(dates)
    if bench.isna().any().any():
        raise ValueError("Missing NIFTY benchmark close on a study session")
    return bench


def period_stats(daily, trades, dates, changed, bench):
    first = bench.index.get_loc(dates[0])
    prior = bench.index[first - 1]
    opening = CAPITAL if first == 1 else daily.equity.at[prior]
    curve = pd.concat([pd.Series([opening], index=[prior]), daily.equity.loc[dates]])
    metrics = p.stats(curve)
    part = trades.loc[trades.exit.isin(dates)]
    count, streak, mean, median = p.trade_stats(part)
    ret = curve.iloc[-1] / opening - 1
    dd = metrics["max_drawdown"]
    r = curve.pct_change().iloc[1:]
    downside = np.sqrt(r.clip(upper=0).pow(2).mean())
    benchmarks = 100 * (bench.loc[dates[-1]] / bench.loc[prior] - 1)
    row = [100 * ret, 100 * metrics["cagr"], 100 * dd, streak, count, mean, median,
           daily.gate_on.loc[dates].sum(), changed.loc[dates].sum(), *benchmarks,
           100 * metrics["volatility"], metrics["sharpe"],
           r.mean() * np.sqrt(252) / downside if downside else np.nan,
           100 * part.r.gt(0).mean(), daily.gross_traded.loc[dates].sum() / curve.mean()]
    return ret, dd, row


def report():
    missing = [v for v in VARIANTS if not all(path.is_file() for path in book_paths(v))]
    if missing:
        raise ValueError(f"Run missing variants first: {', '.join(missing)}")
    sessions = p.calendar(h.BT_START, h.STUDY_END)
    bench = benchmark_curves(sessions)
    groups = list(periods(sessions))
    tables = {kind: [] for kind, _, _ in groups}
    baseline = pd.read_parquet(book_paths("60")[0])
    baseline_returns = returns(baseline)
    diffs = pd.DataFrame(index=sessions)
    block_returns = {}
    drawdowns = {}
    bear = []
    for variant in VARIANTS:
        dp, tp = book_paths(variant)
        daily = baseline if variant == "60" else pd.read_parquet(dp)
        if not daily.index.equals(sessions) or daily.gate_on.isna().any():
            raise ValueError(f"Incomplete session history for {variant}")
        trades = pd.read_parquet(tp)
        changed = switches(daily.gate_on)
        diffs[variant] = returns(daily) - baseline_returns
        block_returns[variant] = {}
        for kind, label, dates in groups:
            ret, dd, row = period_stats(daily, trades, dates, changed, bench)
            tables[kind].append([variant, label, *row])
            if kind == "Blocked CV":
                block_returns[variant][label] = ret
            if kind == "Overall":
                drawdowns[variant] = dd
        if variant in ("R1", "R2"):
            for phase, (start, end) in PHASES.items():
                bear.append([variant, phase, start, end, *phase_stats(daily, trades, start, end)])

    comparisons = []
    outcomes = {}
    for variant in VARIANTS:
        diff = diffs[variant]
        low, high = month_bootstrap(diff)
        wins = [key.split()[0] for key, ret in block_returns[variant].items()
                if ret > block_returns["60"][key]]
        dd_difference = drawdowns[variant] - drawdowns["60"]
        outcome = ("Baseline" if variant == "60" else
                   decision(len(wins), len(block_returns[variant]), low, dd_difference))
        outcomes[variant] = outcome
        comparisons.append([variant, 100 * diff.mean(), 25200 * diff.mean(), 100 * low,
                            100 * high, len(wins), ", ".join(wins) or "—", 100 * dd_difference, outcome])

    lines = ["# the breadth-variant study-gate variants", "",
             f"9 variants tested over {sessions[0].date()} to {sessions[-1].date()}. "
             "All use the price-only rerun, credited dividends, ₹10 lakh and 10 slots. Fixed 60% is the baseline.",
             "", "Gate decisions use the signal close. Sessions without candidates are gate-off. "
             "R1/R2 use observed breadth within the trailing 20/10 exchange sessions, including today. "
             "The rolling condition starts after a full window of sessions. Missing breadth on a "
             "no-candidate day contributes neither a zero nor an observation to the minimum or mean.",
             "", "Returns and drawdowns include the preceding close. Trades are counted on exit. "
             "Switches count changes from the prior session across period boundaries. "
             "The first observed gate state initializes the switch count.", ""]
    headers = ["Variant", "Period", "Return %", "CAGR %", "Max DD %", "Longest losing streak",
               "Trades", "Mean R", "Median R", "Gate-on days", "Switches", "NIFTY price %",
               "NIFTY TRI %", "Vol %", "Sharpe", "Sortino", "Win %", "Turnover ×"]
    for title, rows in tables.items():
        lines += [f"## {title}", "", *p.table(headers, rows)]
    lines += ["## Comparison with fixed 60%", "",
              f"Paired month-block bootstrap with 2,000 resamples and seed {SEED}. Each draw samples "
              "whole calendar months with replacement. Annual differences are 252 times the pooled "
              "mean daily return difference. Positive drawdown differences indicate smaller losses.", "",
              *p.table(["Variant", "Mean daily Δ pp", "Annual Δ pp", "95% low pp", "95% high pp",
                        "Blocks won", "Winning block starts", "Max DD Δ pp", "Decision"], comparisons),
              "## R1 and R2 bear phases", "",
              "Episodes are off-to-on transitions within the phase (including an initially on study gate). "
              "Failure means a negative close-to-close portfolio return over the next 20 sessions. "
              "A window may finish after its phase. Only complete study windows are assessed.", "",
              *p.table(["Variant", "Phase", "Start", "End", "Return %", "Trades", "Episodes",
                        "Assessed", "Failed"], bear), "## Decision", "",
              "A variant qualifies with at least 4 wins in 5 blocks, a positive bootstrap lower bound, "
              "and max drawdown at most 3 percentage points worse than fixed 60%.", ""]
    if len(BLOCK_STARTS) != 5:
        lines += [f"The specified dates define {len(BLOCK_STARTS)} blocks including the partial block. "
                  "The five-block criterion needs the missing boundary.", ""]
    passed = [v for v in VARIANTS if outcomes[v] == "Pass"]
    if passed:
        lines += [f"Shadow portfolio qualification: {', '.join(passed)}. Keep the frozen strategy unchanged."]
    elif any(result.startswith("Unresolved") for result in outcomes.values()):
        lines += ["No shadow addition pending resolution of the block dates. Keep the frozen strategy unchanged."]
    else:
        lines += ["No variant qualifies. Change nothing."]
    lines += ["", "## Daily return differences versus fixed 60% (percentage points)", "",
              *p.table(["Session", *VARIANTS],
                       ([day.date(), *(f"{100 * x:.8f}" for x in row)]
                        for day, *row in diffs.itertuples(name=None)))]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=REPORT.parent) as tmp:
        stage = Path(tmp) / REPORT.name
        stage.write_text("\n".join(lines) + "\n", encoding="utf-8")
        stage.replace(REPORT)
    return REPORT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run").add_argument("--variant", required=True, choices=VARIANTS)
    commands.add_parser("report")
    args = parser.parse_args()
    if (ROOT / "data/price_only/root").is_dir():
        parser.error("Run inside data/price_only/root with PYTHONPATH=. to use the price-only rerun-only inputs")
    print(run(args.variant) if args.command == "run" else report())


if __name__ == "__main__":
    main()
