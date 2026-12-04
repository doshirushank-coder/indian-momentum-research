"""The size groups groups (large / mid / small) over time, point-in-time.

    python -m src.features.size_groups

- From AMFI's half-yearly lists (`data/raw/amfi/`, official SEBI categorisation: large = top 100, mid = 101-250,
  small = the rest by 6-month average full market cap), each list in force from the 1st of the second month after
  its window ends (Jun 30 -> Aug 1, Dec 31 -> Feb 1): AMFI publishes in early July / January, so this never uses a
  list before it was public.
- Before the first AMFI list (and for stocks missing from a list): the same rule on 6-month average daily traded
  value (native close x volume from the data cleaning, a session without a trade counts as 0), same windows and dates. Variant: traded value throughout (`source = traded_value`), for comparison.
- Stocks with no group yet (listed after the last window) have no group until the next rebalance.
Output: `data/processed/features/size_groups.parquet` (isin, effective_from, effective_to, group, rank, value,
source) and `results/size_groups_report.md`.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import RESEARCH_CUTOFF, research_only
from src.data._storage import atomic_output
from src.data.quality_levels import LEVEL_DATE
from src.features.xlsx import read_rows

ROOT = Path(__file__).resolve().parents[2]
AMFI_DIR = ROOT / "data/raw/amfi"
CLEAN_DAY = ROOT / "data/processed/clean/day"
OUTPUT = ROOT / "data/processed/features/size_groups.parquet"
REPORT = ROOT / "results/size_groups_report.md"
LARGE, MID = 100, 250
SIZE_INDEX = {"large": "NIFTY 100", "mid": "NIFTY MIDCAP 150", "small": "NIFTY SMLCAP 250"}
CATEGORY = {"large cap": "large", "mid cap": "mid", "small cap": "small"}


def window_end_from_name(name: str) -> date:
    year = int(re.findall(r"(20\d\d)", name)[-1])
    return date(year, 12, 31) if "dec" in name.lower() else date(year, 6, 30)


def effective_from(window_end: date) -> date:
    """1st of the second month after the window ends (Jun 30 -> Aug 1, Dec 31 -> Feb 1)."""
    return date(window_end.year, 8, 1) if window_end.month == 6 else date(window_end.year + 1, 2, 1)


def read_amfi(directory: Path = AMFI_DIR) -> pd.DataFrame:
    frames = []
    for path in sorted(directory.glob("*.xlsx")):
        rows = read_rows(path)
        head = next(i for i, r in enumerate(rows) if any(isinstance(v, str) and v.strip().upper() == "ISIN" for v in r))
        cols = [str(c).strip().lower() if c is not None else "" for c in rows[head]]
        i_isin = cols.index("isin")
        i_cat = next(i for i, c in enumerate(cols) if c.startswith("categori"))
        i_val = next(i for i, c in enumerate(cols) if c.startswith("average of all"))
        out = []
        for r in rows[head + 1:]:
            if len(r) <= max(i_isin, i_cat) or not isinstance(r[i_isin], str):
                continue
            group = CATEGORY.get(str(r[i_cat]).strip().lower())
            if group:
                out.append((r[i_isin].strip().upper(), group, r[i_val] if len(r) > i_val else None))
        end = window_end_from_name(path.name)
        frames.append(pd.DataFrame(out, columns=["isin", "group", "value"]).assign(window_end=end))
    amfi = pd.concat(frames, ignore_index=True)
    return amfi.drop_duplicates(["window_end", "isin"])


def windows(first: date, last: date) -> list[tuple[date, date]]:
    """Half-year windows (start, end) whose list takes effect on or before `last`."""
    out, year = [], first.year
    while True:
        for start, end in ((date(year, 1, 1), date(year, 6, 30)), (date(year, 7, 1), date(year, 12, 31))):
            if end < first:
                continue
            if effective_from(end) > last:
                return out
            out.append((start, end))
        year += 1


def traded_value_groups(daily: pd.DataFrame, calendar: pd.DatetimeIndex, start: date, end: date) -> pd.DataFrame:
    """Average daily traded value on the window's common market sessions (no trade = zero)."""
    rows, sessions = _measurement(daily, calendar, start, end)
    return _rank_turnover(rows, sessions)


def _measurement(daily, calendar, start, end):
    lower = pd.Timestamp(start, tz=calendar.tz)
    upper = pd.Timestamp(end, tz=calendar.tz) + pd.Timedelta(days=1)
    days = daily.date
    return daily.loc[(days >= lower) & (days < upper)], ((calendar >= lower) & (calendar < upper)).sum()


def _rank_turnover(inside, sessions):
    if not sessions:
        return pd.DataFrame(columns=["isin", "group", "rank", "value"])
    key = "dated_isin" if "dated_isin" in inside else "isin"
    values = inside.groupby(key, observed=True, sort=False).traded.sum()
    # Dictionary order from the parquet scan is arbitrary. Break exact ties by literal ISIN.
    values.index = values.index.astype(object)
    values = values[values > 0].sort_index().sort_values(ascending=False, kind="stable")
    rank = np.arange(1, len(values) + 1)
    groups = np.where(rank <= LARGE, "large", np.where(rank <= MID, "mid", "small"))
    return pd.DataFrame({"isin": values.index, "group": groups, "rank": rank,
                         "value": values.to_numpy() / sessions})


def _latest_ids(rows: pd.DataFrame) -> dict:
    active = rows[["date", "isin", "dated_isin"]].dropna(subset=["dated_isin"]).reset_index(drop=True)
    latest = active.loc[active.groupby("isin", observed=True).date.idxmax()]
    return dict(zip(latest["isin"], latest.dated_isin))


def _window_inputs(daily: pd.DataFrame, last: date):
    days = pd.DatetimeIndex(daily.date)
    calendar = days.unique().sort_values()
    if calendar.empty:
        return
    known = {}
    for start, end in windows(calendar[0].date(), last):
        inside, sessions = _measurement(daily, calendar, start, end)
        proxy = _rank_turnover(inside, sessions).assign(source="traded_value")
        aliases = []
        if "dated_isin" in daily:
            known.update(_latest_ids(inside))
            # A predecessor can become identifiable during AMFI's publication month.
            # Carry an already-ranked security across that link without adding any later turnover.
            effective_day = pd.Timestamp(effective_from(end), tz=days.tz)
            gap = daily.loc[(days > pd.Timestamp(end, tz=days.tz)) & (days <= effective_day)]
            as_of = known | _latest_ids(gap)
            aliases = [(file, traded) for identities in (known, as_of) for file, traded in identities.items()
                       if file != traded]
        yield end, proxy, pd.DataFrame(aliases, columns=["isin", "dated_isin"]).drop_duplicates()


def _periods(ranked, amfi: pd.DataFrame | None, last: date) -> pd.DataFrame:
    rows = []
    for end, proxy, aliases in ranked:
        frame = proxy
        if amfi is not None:
            a = amfi.loc[amfi.window_end == end, ["isin", "group", "value"]].copy()
            a["rank"] = a.value.rank(ascending=False, method="first")
            a["source"] = "amfi"
            frame = pd.concat([a, proxy[~proxy["isin"].isin(a["isin"])]], ignore_index=True)
        frame = frame.assign(rank_isin=frame["isin"])
        if not aliases.empty:
            copies = aliases.merge(frame.drop(columns="isin"), left_on="dated_isin", right_on="rank_isin")
            # Retain a published successor entry if the predecessor has only a proxy.
            official = frame.loc[frame.source == "amfi", "isin"]
            copies = copies[(copies.source == "amfi") | ~copies["isin"].isin(official)]
            # AMFI takes precedence. Within a source prefer the identity from the measurement window.
            copies = copies.sort_values("source", kind="stable").drop_duplicates("isin")
            frame = pd.concat([frame[~frame["isin"].isin(copies["isin"])],
                               copies.drop(columns="dated_isin")], ignore_index=True)
        eff = effective_from(end)
        stop = (pd.Timestamp(eff) + pd.DateOffset(months=6) - pd.Timedelta(days=1)).date()
        rows.append(frame.assign(effective_from=eff, effective_to=min(last, stop), window_end=end))
    columns = ["isin", "effective_from", "effective_to", "window_end", "group", "rank", "value", "source", "rank_isin"]
    return pd.concat(rows, ignore_index=True)[columns] if rows else pd.DataFrame(columns=columns)


def build_periods(daily: pd.DataFrame, amfi: pd.DataFrame | None, last: date, *, use_amfi: bool = True) -> pd.DataFrame:
    return _periods(_window_inputs(daily, last), amfi if use_amfi else None, last)


def group_on(periods: pd.DataFrame, day) -> pd.Series:
    """ISIN -> group in force on `day` (no group before a stock's first rebalance)."""
    day = pd.Timestamp(day).date()
    live = periods[(periods.effective_from <= day) & (periods.effective_to >= day)]
    return live.set_index("isin").group


def load_daily(directory: Path = CLEAN_DAY) -> pd.DataFrame:
    # A July–December 2014 measurement is used in February 2015, after the repair.
    last_pre_break = windows(date(LEVEL_DATE.year - 1, 1, 1), LEVEL_DATE.date())[-1][1]
    until = pd.Timestamp(RESEARCH_CUTOFF, tz="Asia/Kolkata") + pd.Timedelta(days=1)
    with duckdb.connect(config={"threads": 3}) as con:
        con.execute("SET TimeZone='Asia/Kolkata'")
        table = con.sql("""
            SELECT date, isin,
                   CASE WHEN identity = 'mismatch' THEN NULL
                        WHEN identity = 'old_isin' THEN identity_isin ELSE isin END AS dated_isin,
                   CASE WHEN date::DATE <= ? THEN close / history_price_factor * coalesce(archive_factor, 1)
                            * CASE WHEN exchange = 'NSE' THEN volume_nse ELSE volume_bse END
                        ELSE close * volume END AS traded
            FROM read_parquet(?) WHERE date < ? AND NOT bad_price AND superseded_by IS NULL
        """, params=[last_pre_break, str(directory / "IN*.parquet"), until]).to_arrow_table()
    # Retain mismatches as calendar observations only. Dictionary encoding keeps repeated IDs compact.
    return table.to_pandas(categories=["isin", "dated_isin"])


def build() -> pd.DataFrame:
    daily = load_daily()
    ranked = list(_window_inputs(daily, RESEARCH_CUTOFF))
    del daily
    amfi = research_only(read_amfi(), "window_end")
    periods = _periods(ranked, amfi, RESEARCH_CUTOFF)
    tv_only = _periods(ranked, None, RESEARCH_CUTOFF)
    with atomic_output(OUTPUT) as path:
        periods.to_parquet(path, index=False)
    with atomic_output(OUTPUT.with_name("size_groups_traded_value.parquet")) as path:
        tv_only.to_parquet(path, index=False)
    # Agreement of the traded-value rule with AMFI, where both exist.
    lines = ["# the size groups", "",
             f"Rebalances: {periods.effective_from.nunique()} (first {periods.effective_from.min()}, last "
             f"{periods.effective_from.max()}). AMFI lists: {amfi.window_end.nunique()} windows "
             f"({min(amfi.window_end)} → {max(amfi.window_end)}), in force from the 1st of the second month after each window.",
             "", "Rankings use the ISIN that traded during the measurement window. the data cleaning identity mismatches contribute "
             "only to the session calendar. Before the 2015 price repair became known, turnover uses the original "
             "exchange shares and price basis. Successor files inherit classifications through identities known by "
             "the effective date. The `rank_isin` column identifies the security behind each lookup.", "",
             "Agreement counts each dated ISIN once, before adding successor lookups.",
             "", "## Traded-value rule vs AMFI (same window, stocks in both)", "",
             "| Window end | Stocks | Same group | AMFI large found large by traded value | AMFI mid found mid |",
             "|---|---:|---:|---:|---:|"]
    for end, proxy, _ in ranked:
        a = amfi[amfi.window_end == end]
        if a.empty:
            continue
        t = proxy.set_index("isin").group
        both = a[a["isin"].isin(t.index)]
        same = (both.group.to_numpy() == t.reindex(both["isin"]).to_numpy()).mean() if len(both) else np.nan
        lg = both[both.group == "large"]; md = both[both.group == "mid"]
        lines.append(f"| {end} | {len(both):,} | {same:.1%} | "
                     f"{(t.reindex(lg['isin']) == 'large').mean():.1%} | {(t.reindex(md['isin']) == 'mid').mean():.1%} |")
    with atomic_output(REPORT) as path:
        path.write_text("\n".join(lines) + "\n")
    print(f"{len(periods):,} period rows -> {OUTPUT}")
    return periods


if __name__ == "__main__":
    build()
