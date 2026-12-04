"""The strategy backtest variants A, B, B2 and A+B against the base, one change at a time.

    python -m src.backtest.strategy_variants

A  wider stops: the setup screener stop_mode="wide" (the further of 1.5 x ATR(14) and a close below the next average; 21 EMA -> 50 WMA,
   50 WMA -> 50 EMA, 50 EMA -> 50 EMA), 8% intraday hard stop; reward/risk uses this stop.
B  size-index momentum gate: new entries only when the stock's size index (the size groups: large -> NIFTY 50, mid -> NIFTY MIDCAP
   150, small -> NIFTY SMLCAP 250; no group yet -> NIFTY 500) has close > 10 EMA > 14 EMA > 21 EMA at the signal close.
B2 B, and existing positions are sold at the next open once the gate is off (simulator "universe" exit, gate of t-1).
A+B both. Everything else identical to the base. Research period only; the holdout is not touched.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.simulator import Settings, simulate
from src.backtest.strategy_run import INITIAL_CASH, OUT, ROOT, load_bars, stats
from src.config import RESEARCH_CUTOFF
from src.features.ta import ema
from src.strategies.momentum_setup import SETTINGS, build as build_candidates

GATE_INDEX = {"large": "NIFTY 50", "mid": "NIFTY MIDCAP 150", "small": "NIFTY SMLCAP 250"}
BROAD = "NIFTY 500"
REPORT = ROOT / "results/strategy_variants.md"


def index_gate(name: str) -> pd.Series:
    d = pd.read_parquet(ROOT / f"data/raw/day/NSE_{name}.parquet", columns=["date", "close"])
    d["date"] = d.date.dt.tz_convert("Asia/Kolkata").dt.normalize()
    c = d.drop_duplicates("date").set_index("date").close
    c = c[c.index.date <= RESEARCH_CUTOFF]
    e10, e14, e21 = ema(c, 10), ema(c, 14), ema(c, 21)
    return ((c > e10) & (e10 > e14) & (e14 > e21)).rename(name)


def attach_gate(rows: pd.DataFrame, key: str = "isin") -> pd.Series:
    """Gate (bool) for rows with (date, key) from the stock's size group in force that day."""
    size = pd.read_parquet(ROOT / "data/processed/features/size_groups.parquet")
    size = size.assign(effective_from=pd.to_datetime(size.effective_from).astype("datetime64[ns]"),
                       effective_to=pd.to_datetime(size.effective_to).astype("datetime64[ns]"))
    day = rows.date.dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    left = pd.DataFrame({"_day": day, "isin": rows[key].to_numpy(), "_order": np.arange(len(rows))}).sort_values("_day")
    merged = pd.merge_asof(left, size.sort_values("effective_from")[["isin", "effective_from", "effective_to", "group"]],
                           left_on="_day", right_on="effective_from", by="isin", direction="backward")
    merged.loc[merged._day > merged.effective_to, "group"] = np.nan
    merged = merged.sort_values("_order")
    index = merged.group.map(GATE_INDEX).fillna(BROAD).to_numpy()
    gates = {name: index_gate(name) for name in set(index)}
    dates = rows.date.dt.tz_convert("Asia/Kolkata").dt.normalize().to_numpy()
    out = np.zeros(len(rows), bool)
    for name, g in gates.items():
        mask = index == name
        out[mask] = g.reindex(pd.DatetimeIndex(dates[mask])).fillna(False).to_numpy(dtype=bool)
    return pd.Series(out, index=rows.index)


def summarise(result) -> dict:
    nav = result.bars
    s = stats(nav.equity)
    m = result.metrics
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    invested = (result.positions != 0).sum(axis=1)
    return dict(cagr=s["cagr"], sharpe=s["sharpe"], max_drawdown=s["max_drawdown"], trades=int(m.number_of_trades),
                win_rate=m.win_rate, turnover_per_year=m.turnover / years, total_costs=m.total_cost,
                days_in_cash=(invested == 0).mean(), avg_invested=(1 - nav.cash / nav.equity).mean(),
                final=nav.equity.iloc[-1])


def run() -> pd.DataFrame:
    base_c = pd.read_parquet(OUT / "candidates.parquet")
    wide_path = OUT / "candidates_A.parquet"
    a_c = build_candidates({**SETTINGS, "stop_mode": "wide", "hard_stop": 0.08}, output=wide_path)
    names = set(base_c.instrument) | set(a_c.instrument)
    start = min(base_c.date.min(), a_c.date.min())
    bars = load_bars(names, start)
    base_s = Settings.load()
    a_s = replace(base_s, hard_stop_pct=0.08)
    gate_b = attach_gate(base_c, "instrument"); gate_a = attach_gate(a_c, "instrument")
    bars_gate = attach_gate(bars, "instrument")
    b2_bars = bars.assign(universe=bars_gate.groupby(bars.instrument).shift(1).fillna(False).astype(bool))
    runs = {
        "Base": (bars, base_c, base_s),
        "A wider stops": (bars, a_c, a_s),
        "B size-index gate": (bars, base_c[gate_b.to_numpy()], base_s),
        "B2 gate + sell when off": (b2_bars, base_c[gate_b.to_numpy()], base_s),
        "A + B": (bars, a_c[gate_a.to_numpy()], a_s),
    }
    rows = {}
    for label, (b, c, s) in runs.items():
        rows[label] = summarise(simulate(b, c, initial_cash=INITIAL_CASH, settings=s))
        print(label, {k: round(v, 4) if isinstance(v, float) else v for k, v in rows[label].items()})
    table = pd.DataFrame(rows).T
    lines = ["# the strategy backtest variants vs the base (first pass, not final)", "",
             f"Research period {start.date()} → {RESEARCH_CUTOFF}; ₹1 crore; everything except the named change identical to "
             "the base (the setup screener/the exit simulator settings). Holdout untouched. Same caveats as `results/base_report.md`.", "",
             "| Run | CAGR | Sharpe | Max drawdown | Trades | Win rate | Turnover / year | Total costs | Days fully in cash | Avg invested |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
             *[f"| {k} | {v.cagr:.1%} | {v.sharpe:.2f} | {v.max_drawdown:.1%} | {int(v.trades):,} | {v.win_rate:.1%} | "
               f"{v.turnover_per_year:.1f}× | ₹{v.total_costs / 1e7:.2f} cr | {v.days_in_cash:.1%} | {v.avg_invested:.0%} |"
               for k, v in table.iterrows()],
             "", f"Candidates: base {len(base_c):,}; A {len(a_c):,}; with the gate: base {int(gate_b.sum()):,}, A {int(gate_a.sum()):,}.", ""]
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return table


if __name__ == "__main__":
    run()
