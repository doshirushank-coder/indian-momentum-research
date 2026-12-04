"""The strategy backtest base backtest of the momentum setup strategy.

    python -m src.backtest.strategy_run

the setup screener candidates (`data/processed/strategy/candidates.parquet`, base = variant A: wide stops) -> the exit simulator
(config/exits.toml: 10 slots, 8% hard stop, 5% trail start, R3 target / R2 when > 25% away, fake breakout at the close,
max 4 per sector) on the adjusted prices daily bars with the core indicators averages and the volume features fake-breakout flag, the backtest engine delivery costs.
Sessions = the NSE calendar (NIFTY 50 trading days); stray BSE-only dates are dropped (the strategy backtest check, 2026-11-29).
Research period only (to the cutoff).
Benchmarks (docs/methodology.md): NIFTY 50 and NIFTY 500, TRI and price index, over the same dates.
Outputs: `results/base_report.md`, `data/processed/strategy/base_{nav,fills,trades}.parquet`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.simulator import Settings, simulate
from src.config import RESEARCH_CUTOFF

ROOT = Path(__file__).resolve().parents[2]
FEAT = ROOT / "data/processed/features"
OUT = ROOT / "data/processed/strategy"
REPORT = ROOT / "results/base_report.md"
INITIAL_CASH = 10_000_000.0          # ₹1 crore
AVG = ["ema_21", "wma_50", "ema_50", "ema_100", "ema_200", "atr_14"]


def nse_sessions() -> pd.DatetimeIndex:
    d = pd.read_parquet(ROOT / "data/raw/day/NSE_NIFTY 50.parquet", columns=["date"])
    return pd.DatetimeIndex(d.date.dt.tz_convert("Asia/Kolkata").dt.normalize().unique())


def load_bars(isins, start) -> pd.DataFrame:
    sessions = nse_sessions()
    frames = []
    for isin in sorted(isins):
        a = pd.read_parquet(ROOT / f"data/processed/adjusted/day/{isin}.parquet",
                            columns=["date", "open", "high", "low", "close", "exchange", "bad_price"])
        c = pd.read_parquet(FEAT / f"core/day/{isin}.parquet", columns=["date", *AVG])
        v = pd.read_parquet(FEAT / f"volume/day/{isin}.parquet", columns=["date", "fake_breakout_day"])
        d = a.merge(c, on="date", how="left").merge(v, on="date", how="left")
        d = d[(d.date >= start) & (d.date.dt.date <= RESEARCH_CUTOFF) & d.date.dt.normalize().isin(sessions)]
        d["fake_breakout_day"] = d.fake_breakout_day.astype("boolean").fillna(False).astype(bool)
        d["bad_price"] = d.bad_price.astype(bool)
        frames.append(d.assign(instrument=isin))
    bars = pd.concat(frames, ignore_index=True)
    bars["exchange"] = bars.exchange.where(bars.exchange.isin(["NSE", "BSE"]), "NSE")
    return bars


def benchmark(name: str, kind: str, dates: pd.DatetimeIndex) -> pd.Series:
    if kind == "tri":
        s = pd.read_parquet(ROOT / f"data/raw/tri/{name}.parquet").set_index("date").tri
    else:
        s = pd.read_parquet(ROOT / f"data/raw/day/NSE_{name}.parquet", columns=["date", "close"])
        s["date"] = s.date.dt.tz_convert("Asia/Kolkata").dt.normalize()
        s = s.drop_duplicates("date").set_index("date").close
    s.index = s.index.tz_convert("Asia/Kolkata").normalize()
    return s.reindex(dates).ffill()


def yearly_returns(series: pd.Series, start_value: float | None = None) -> pd.Series:
    """Calendar-year returns: each year's last value over the previous year's last (first year: start value)."""
    last = series.groupby(series.index.year).last()
    base = last.shift(1)
    base.iloc[0] = start_value if start_value is not None else series.iloc[0]
    return last / base - 1


def stats(equity: pd.Series) -> dict:
    r = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    dd = (equity / equity.cummax() - 1).min()
    vol = r.std() * np.sqrt(252)
    return dict(cagr=(equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1, volatility=vol,
                sharpe=r.mean() * 252 / vol if vol else np.nan, max_drawdown=dd)


def run() -> dict:
    cands = pd.read_parquet(OUT / "candidates.parquet")
    start = cands.date.min()
    bars = load_bars(cands.instrument.unique(), start)
    result = simulate(bars, cands, initial_cash=INITIAL_CASH, settings=Settings.load())
    nav = result.bars
    nav.to_parquet(OUT / "base_nav.parquet")
    result.fills.to_parquet(OUT / "base_fills.parquet")
    result.trades.to_parquet(OUT / "base_trades.parquet")
    dates = nav.index
    rows = {"Strategy": stats(nav.equity)}
    yearly = {"Strategy": yearly_returns(nav.equity, INITIAL_CASH)}
    for name in ("NIFTY 50", "NIFTY 500"):
        for kind in ("tri", "price"):
            s = benchmark(name, kind, dates).dropna()
            label = f"{name} {'TRI' if kind == 'tri' else 'price'}"
            rows[label] = stats(s)
            yearly[label] = yearly_returns(s)
    summary = pd.DataFrame(rows).T
    yr = pd.DataFrame(yearly)
    m = result.metrics
    invested = (result.positions != 0).sum(axis=1)
    lines = ["# the strategy backtest base backtest — momentum setup strategy (first result, NOT final)", "",
             f"Research period {dates[0].date()} → {dates[-1].date()} (cutoff {RESEARCH_CUTOFF}); ₹1 crore start; 10 equal slots, "
             "max 4 per sector; Zerodha delivery costs + 5 bp slippage (the backtest engine). Base = variant A (wider stops, 8% hard stop); "
             "configurations tested so far: see `results/configurations_report.md`.", "",
             "**Caveats:** prices adjusted for splits/bonuses (the adjusted prices quick adjustment) but not dividends, rights terms or "
             "demergers (the corporate-action adjustment); sector labels are today's (ChartsMaze); size groups before 2018 by traded value. "
             "Independent checks: `results/setup_review.md`, `exit_review.md`, `strategy_review.md`. Not out-of-sample.", "",
             "## Summary", "", "| | CAGR | Volatility | Sharpe | Max drawdown |", "|---|---:|---:|---:|---:|",
             *[f"| {k} | {v.cagr:.1%} | {v.volatility:.1%} | {v.sharpe:.2f} | {v.max_drawdown:.1%} |" for k, v in summary.iterrows()],
             "", "## Strategy statistics", "",
             f"- Final equity ₹{nav.equity.iloc[-1]:,.0f}; total return {m.total_return:.1%}; Sortino {m.sortino:.2f}",
             f"- Completed trades {int(m.number_of_trades):,}; win rate {m.win_rate:.1%}; fills {int(m.number_of_fills):,}",
             f"- Turnover (sum over the period) {m.turnover:.1f}×; total costs ₹{m.total_cost:,.0f}",
             f"- Average positions held {invested.mean():.1f} of 10; days fully in cash {(invested == 0).mean():.0%}",
             "", "## By year (return)", "", "| Year | " + " | ".join(yr.columns) + " |", "|---|" + "---:|" * len(yr.columns),
             *[f"| {y} | " + " | ".join(f"{v:.1%}" if pd.notna(v) else "" for v in r) + " |" for y, r in yr.iterrows()], ""]
    exits = result.fills[result.fills.shares < 0].reason.value_counts()
    lines += ["## Exit reasons (sell fills)", "", *[f"- {k}: {v:,}" for k, v in exits.items()], ""]
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return dict(summary=summary, yearly=yr)


if __name__ == "__main__":
    run()
