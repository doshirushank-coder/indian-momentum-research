"""Build the liquidity universe from the data cleaning daily files. Run: python -m src.universe [--recalibrate]"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RESEARCH_CUTOFF
from src.universe.bands import official_panel
from src.universe.liquidity import CONFIG_PATH, infer_band, load_config, universe, write_calibration

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DAY = ROOT / "data/processed/clean/day"
OUTPUT = ROOT / "data/processed/universe.parquet"
RESULTS = ROOT / "results"
COLUMNS = ["date", "symbol", "exchange", "close", "volume", "is_sme", "series", "superseded_by", "bad_price",
           "zero_ohlc", "partly_zero_ohlc", "migration_date", "observed_return"]


def load_long(directory: Path = CLEAN_DAY) -> pd.DataFrame:
    frames = []
    for path in sorted(directory.glob("IN*.parquet")):
        d = pd.read_parquet(path, columns=COLUMNS)
        d = d[d.date.dt.date <= RESEARCH_CUTOFF]
        if d.empty:
            continue
        # Old-ISIN rows already covered by the current ISIN would count a company twice.
        d = d[d.superseded_by.isna()]
        good = ~(d.bad_price.astype(bool) | d.zero_ohlc.astype(bool) | d.partly_zero_ohlc.astype(bool))
        d = d[good].assign(isin=path.stem)
        d["prev_close"] = d.close.shift()
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def make_panels(long: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    dates = pd.DatetimeIndex(sorted(long.date.unique()))
    def panel(values, dtype="float64"):
        return long.pivot(index="date", columns="isin", values=values).reindex(dates).astype(dtype)
    traded = (long.close * long.volume).rename("tv")
    long = long.assign(tv=traded.astype("float64"), ttt=long.series.isin(["BE", "BZ"]).astype("float64"),
                       sme=long.is_sme.astype("float"), traded=(long.volume > 0).astype("float64"))
    panels = dict(traded_value=panel("tv"), returns=panel("observed_return"), prev_close=panel("prev_close"),
                  is_sme=panel("sme"), trade_to_trade=panel("ttt"))
    # History counts every valid candle; activity needs a real trade (volume > 0).
    panels["has_row"] = panels["traded_value"].notna()
    panels["traded"] = panel("traded").eq(1.0)
    present = panels["traded_value"].notna()
    panels["is_sme"] = panels["is_sme"].where(present)
    panels["trade_to_trade"] = panels["trade_to_trade"].where(present)
    migration = long.dropna(subset=["migration_date"]).groupby("isin").migration_date.first()
    panels["migration"] = migration
    close = panel("close")
    codes = long.assign(sym=long.symbol.astype("category"), ex=long.exchange.astype("category"))
    labels = (codes.pivot(index="date", columns="isin", values="sym").reindex(dates).ffill(),
              codes.pivot(index="date", columns="isin", values="ex").reindex(dates).ffill())
    return panels, close, labels


def _markdown(frame: pd.DataFrame) -> str:
    """Plain Markdown table (no tabulate dependency)."""
    def cell(v):
        return f"{v:,.0f}" if isinstance(v, (float, np.floating)) and abs(v) >= 100 else (
            f"{v:,.2f}" if isinstance(v, (float, np.floating)) else str(v))
    head = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---:" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def band_accuracy(inferred: pd.DataFrame, official: pd.DataFrame, population: pd.DataFrame) -> pd.DataFrame:
    """Inferred vs official band on ranked stock-days that have an official band (2020 onward)."""
    mask = official.notna() & population
    def label(frame, missing):
        return frame.where(mask).stack().map(lambda v: {2.0: "2%", 5.0: "5%"}.get(v, missing))
    off = official.where(mask).stack().map(lambda v: {2.0: "2%", 5.0: "5%"}.get(v, "other (10/20/40/no band)"))
    inf = inferred.reindex_like(official).where(mask).stack(future_stack=True).reindex(off.index)
    inf = inf.map(lambda v: {2.0: "2%", 5.0: "5%"}.get(v, "not inferred"))
    table = pd.crosstab(inf.rename("inferred"), off.rename("official"))
    years = off.index.get_level_values(0).year
    by_year = pd.DataFrame({"year": years, "inferred": inf.to_numpy(), "official": off.to_numpy()})
    return table, by_year


def momentum_portfolio(close: pd.DataFrame, member: pd.DataFrame) -> pd.DataFrame:
    """Top decile by 12-1 month return (252 to 21 sessions back, up to t-1) among universe members,
    formed on the first session of each month and held for that month."""
    px = close.ffill()
    mom = px.shift(1 + 21) / px.shift(1 + 252) - 1
    months = close.index.to_period("M")
    first = ~pd.Series(months, index=close.index).duplicated().to_numpy()
    held = pd.DataFrame(False, index=close.index, columns=close.columns)
    for day in close.index[first]:
        score = mom.loc[day].where(member.loc[day]).dropna()
        if len(score) >= 10:
            top = score[score >= score.quantile(0.9)].index
            held.loc[(months == day.to_period("M")), top] = True
    return held


def build(recalibrate: bool = False) -> dict:
    cfg = load_config()
    long = load_long()
    panels, close, (symbols, exchanges) = make_panels(long)
    reference = pd.Timestamp(cfg.reference_date or RESEARCH_CUTOFF, tz="Asia/Kolkata")
    if reference not in close.index:
        reference = close.index[close.index <= reference][-1]
    need = recalibrate or cfg.entry_percentile is None
    official, coverage = official_panel(close.index, close.columns)
    member, liq, pct, pop, band, cfg = universe(panels, cfg, calibrate_on=reference if need else None,
                                                official_band=official)
    inferred = infer_band(panels["returns"], panels["prev_close"], panels["trade_to_trade"], cfg)
    accuracy = band_accuracy(inferred, official, pop)
    if need:
        write_calibration(CONFIG_PATH, reference.date(), cfg.entry_percentile, cfg.exit_percentile)

    # Universe table: every ranked stock-day, with its liquidity, percentile and inferred band.
    keep = (pop | member).stack()
    keep = keep[keep].index
    table = pd.DataFrame(index=keep).reset_index()
    table.columns = ["date", "isin"]
    def take(frame):
        return frame.stack(future_stack=True).reindex(keep).to_numpy()
    table["symbol"] = take(symbols.astype(str)); table["exchange"] = take(exchanges.astype(str))
    table["liquidity_inr"] = take(liq); table["percentile"] = take(pct)
    table["band"] = take(band)
    source = pd.DataFrame(np.where(official.notna(), "official", np.where(band.notna(), "inferred", None)),
                          index=band.index, columns=band.columns)
    table["band_source"] = take(source)
    table["in_universe"] = take(member).astype(bool)
    table.to_parquet(OUTPUT, index=False)

    # Per-year report.
    rows = []
    for year, days in member.groupby(member.index.year).groups.items():
        last = days[-1]
        ranked = liq.loc[last].where(pop.loc[last]).dropna()
        p = pct.loc[last].where(pop.loc[last]).dropna()
        m = member.loc[days]
        b = band.loc[days].where(m)
        rows.append(dict(year=year,
                         entry_cutoff_inr=float(ranked[p >= cfg.entry_percentile - 1e-12].min()) if len(ranked) else np.nan,
                         exit_cutoff_inr=float(ranked[p >= cfg.exit_percentile - 1e-12].min()) if len(ranked) else np.nan,
                         members_year_end=int(member.loc[last].sum()), members_avg=float(m.sum(axis=1).mean()),
                         ranked_avg=float(pop.loc[days].sum(axis=1).mean()),
                         band2_members_avg_daily=float(b.eq(2).sum(axis=1).mean()),
                         band5_members_avg_daily=float(b.eq(5).sum(axis=1).mean()),
                         band2_stocks=int(b.eq(2).any().sum()), band5_stocks=int(b.eq(5).any().sum())))
    by_year = pd.DataFrame(rows)
    by_year.to_csv(RESULTS / "universe_by_year.csv", index=False)

    # Breaks (the data cleaning) while in the universe, and momentum-portfolio overlap.
    breaks = pd.read_csv(RESULTS / "breaks.csv", parse_dates=["break_start", "break_end"])
    held = momentum_portfolio(close, member)
    def at(frame, isin, day):
        return bool(isin in frame and day in frame.index and frame.at[day, isin])
    breaks["in_universe"] = [at(member, i, d) for i, d in zip(breaks["isin"], breaks.break_start)]
    breaks["in_momentum"] = [at(held, i, d) for i, d in zip(breaks["isin"], breaks.break_start)]
    breaks = breaks[breaks.break_start.dt.date <= RESEARCH_CUTOFF]
    summary = dict(
        breaks=len(breaks), stocks_with_break=breaks["isin"].nunique(),
        breaks_in_universe=int(breaks.in_universe.sum()), stocks_in_universe=breaks.loc[breaks.in_universe, "isin"].nunique(),
        breaks_in_momentum=int(breaks.in_momentum.sum()), stocks_in_momentum=breaks.loc[breaks.in_momentum, "isin"].nunique(),
        entry_percentile=cfg.entry_percentile, exit_percentile=cfg.exit_percentile, reference=str(reference.date()))
    breaks[breaks.in_universe].to_csv(RESULTS / "universe_breaks.csv", index=False)
    lines = ["# the liquidity universe: summary", "",
             f"Reference date {summary['reference']}: ₹3 crore = percentile {cfg.entry_percentile:.4f}, "
             f"₹2 crore = percentile {cfg.exit_percentile:.4f} of the ranking population; floor ₹25 lakh/day.",
             "Universe built from the data cleaning daily series up to the research cutoff; membership on t uses data up to t-1.",
             "", "## Per year", "", _markdown(by_year), "",
             "## Trading breaks over 60 days (the data cleaning) and momentum", "",
             f"- Breaks up to the cutoff: {summary['breaks']:,} in {summary['stocks_with_break']:,} stocks.",
             f"- Started while the stock was in the universe: {summary['breaks_in_universe']:,} breaks in "
             f"{summary['stocks_in_universe']:,} stocks (`results/universe_breaks.csv`).",
             f"- Of those, held in the momentum portfolio when the break started: {summary['breaks_in_momentum']:,} "
             f"breaks in {summary['stocks_in_momentum']:,} stocks.",
             "- Momentum portfolio (definition for this report): top decile by 12-1 month return (close 21 "
             "sessions back over close 252 sessions back, data up to t-1) among universe members, formed on the "
             "first session of each month, held for the month.",
             "- Returns use the data cleaning closes: documented corporate actions (including those below 3×) and Kite's "
             "2015-01-01 level breaks are rescaled or their returns excluded (the data cleaning).",
             "", "## Price bands", "",
             f"Official NSE security-wise band files: {coverage['files']:,} days from {coverage['first']} "
             f"({coverage['mapped']:,} of {coverage['rows']:,} equity rows mapped to an ISIN; the unmapped ones are "
             "almost all ETFs). From then on the official band is used wherever the stock is listed "
             "(`band_source = official`); before that, and where a stock is missing, the band is inferred from data "
             "up to t-1 (`band_source = inferred`). See `results/universe_band_accuracy.md` for how accurate the "
             f"inference is. Filter in config: `exclude_bands = {list(cfg.exclude_bands)}` (off = []).", ""]
    table, by_year = accuracy
    def scores(frame):
        out = {}
        for band in ("2%", "5%"):
            tp = ((frame.inferred == band) & (frame.official == band)).sum()
            out[f"{band} precision"] = tp / max((frame.inferred == band).sum(), 1)
            out[f"{band} recall"] = tp / max((frame.official == band).sum(), 1)
            out[f"official {band} days"] = int((frame.official == band).sum())
            out[f"inferred {band} days"] = int((frame.inferred == band).sum())
        return out
    yearly = pd.DataFrame([{"year": y, **scores(g)} for y, g in by_year.groupby("year")])
    yearly = yearly[(yearly["official 2% days"] + yearly["official 5% days"]) > 0]   # only years with files
    overall = scores(by_year)
    acc = ["# Inferred vs official price bands (2020–2026, ranked stock-days)", "",
           "Precision: of the days the inference says 2% (5%), the share where the official band is 2% (5%). "
           "Recall: of the official 2% (5%) days, the share the inference caught.", "",
           "| | 2% band | 5% band |", "|---|---:|---:|",
           f"| Precision | {overall['2% precision']:.1%} | {overall['5% precision']:.1%} |",
           f"| Recall | {overall['2% recall']:.1%} | {overall['5% recall']:.1%} |",
           f"| Official days | {overall['official 2% days']:,} | {overall['official 5% days']:,} |",
           f"| Inferred days | {overall['inferred 2% days']:,} | {overall['inferred 5% days']:,} |", "",
           "## Inferred (rows) vs official (columns), stock-days", "",
           "| inferred \\ official | " + " | ".join(table.columns) + " |", "|---|" + "---:|" * len(table.columns),
           *["| " + str(i) + " | " + " | ".join(f"{v:,}" for v in row) + " |" for i, row in table.iterrows()],
           "", "## By year", "", _markdown(yearly), ""]
    (RESULTS / "universe_band_accuracy.md").write_text("\n".join(acc) + "\n")
    summary["band_accuracy"] = {k: round(float(v), 4) for k, v in overall.items()}
    (RESULTS / "universe_summary.md").write_text("\n".join(lines) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recalibrate", action="store_true", help="recompute the percentiles on the reference date")
    args = parser.parse_args(argv)
    print(build(args.recalibrate))


if __name__ == "__main__":
    main()
