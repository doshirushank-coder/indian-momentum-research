"""Build offline the data cleaning outputs. Run from the project root with python -m src.data.quality_build."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import RESEARCH_CUTOFF, load
from src.data._storage import atomic_output
from src.data.quality import FLAGS, clean_daily, weekly_bars
from src.data.quality_levels import read_level_references
from src.data.stitch import TZ, default_listing_files, listing_dates, read_daily
from src.data.validate_daily import validate

DATA = Path("data")
RESULTS = Path("results")
CLEAN = DATA / "processed/clean"
CALENDAR = RESULTS / "action_calendar.csv"
BC_CALENDAR = RESULTS / "action_calendar_bc.csv"


def raw_checks(data, results, listings, main_isins):
    """Read-only Kite audit, including dated SME trades under prior share classes."""
    master = pd.read_parquet(data / "processed/securities.parquet")
    listing_map = master[["nse_symbol", "isin"]].dropna().copy()
    listing_map["listing_date"] = listing_map["isin"].map(listings)
    listing_map["main_board"] = listing_map["isin"].isin(main_isins)
    listing_map["file"] = "NSE_" + listing_map.nse_symbol + ".parquet"
    with duckdb.connect() as db:
        db.execute("SET TimeZone='Asia/Kolkata'")
        db.execute("""CREATE TEMP TABLE early AS
            SELECT r.filename, l.isin, r.date, l.listing_date,
                l.main_board AND EXISTS (SELECT 1 FROM read_parquet(?) s WHERE s.date=r.date
                AND s.series IN ('SM','ST') AND (s.isin=l.isin OR
                (s.symbol=l.nse_symbol AND left(s.isin,7)=left(l.isin,7)))) pre_listing_sme
            FROM read_parquet(?, filename=true) r JOIN listing_map l
            ON parse_filename(r.filename)=l.file WHERE r.date::DATE < l.listing_date
            AND r.date::DATE <= ?""", [str(data / "processed/nse_sessions.parquet"),
                                       str(data / "raw/day/*.parquet"), RESEARCH_CUTOFF])
        early = db.sql("SELECT * FROM early ORDER BY filename,date").df()
        early["pre_listing_error"] = ~early.pre_listing_sme
        early.to_parquet(results / "kite_pre_listing.parquet", index=False)
        cfg = load()["quality"]
        raw = db.execute("""
            WITH prices AS (SELECT *, (open=0)::INT + (high=0)::INT + (low=0)::INT + (close=0)::INT z,
                lag(close) OVER w prev, lag(date) OVER w prev_date
                FROM read_parquet(?, filename=true) WHERE date::DATE <= ?
                WINDOW w AS (PARTITION BY filename ORDER BY date)),
            runs AS (SELECT *, count(*) FILTER (WHERE prev IS DISTINCT FROM close OR
                date_diff('day',prev_date,date)>?) OVER (PARTITION BY filename ORDER BY date) run FROM prices),
            marked AS (SELECT *, row_number() OVER (PARTITION BY filename,run ORDER BY date) streak FROM runs)
            SELECT filename, count(*) AS rows, count_if(z=4) zero_ohlc, count_if(z BETWEEN 1 AND 3) partly_zero_ohlc,
                count_if(z=4 AND volume>0) zero_ohlc_positive_volume, count_if(close<1) adjusted_close_below_one,
                count_if(volume=0) zero_volume, count_if(streak>=?) stale_price,
                count_if(prev>0 AND close>0 AND abs(close/prev-1)>?) extreme_jump,
                count_if(least(open,high,low,close)<=0 OR high<greatest(open,low,close)
                    OR low>least(open,high,close) OR NOT isfinite(open+high+low+close)
                    OR open+high+low+close IS NULL) bad_price
            FROM marked GROUP BY filename ORDER BY filename""",
            [str(data / "raw/day/*.parquet"), RESEARCH_CUTOFF, cfg["break_days"],
             cfg["stale_sessions"], cfg["extreme_return"]]).df()
        raw = raw.join(early.groupby("filename")[["pre_listing_sme","pre_listing_error"]].sum(), on="filename")
        raw.fillna(0).to_csv(results / "kite_counts.csv", index=False)
        sessions = db.execute("""SELECT DISTINCT date FROM read_parquet(?) WHERE date::DATE <= ?
                              ORDER BY date""", [str(data / "raw/day/*.parquet"), RESEARCH_CUTOFF]).df().date
    return pd.DatetimeIndex(sessions)


def _init(settings, listings, actions, sessions, main_isins, bse_symbols):
    global CFG, LISTINGS, ACTIONS, SESSIONS, MAIN_ISINS
    global BSE_SYMBOLS
    BSE_SYMBOLS = bse_symbols
    MAIN_ISINS = main_isins
    CFG, LISTINGS, ACTIONS, SESSIONS = settings, listings, actions, sessions


def _one(path):
    frame = read_daily(path)
    refs = partial(read_level_references, DATA, bse_symbol=BSE_SYMBOLS.get(path.stem),
                   window_days=CFG["level_window_days"])
    result = clean_daily(frame, CFG, listing=LISTINGS.get(path.stem), main_listing=path.stem in MAIN_ISINS,
                         actions=ACTIONS.get(path.stem[:7]), level_references=refs)
    bars = result.daily
    ranks = SESSIONS.searchsorted(bars.date)
    bars["missing_sessions"] = np.maximum(0, np.diff(ranks, prepend=ranks[0]) - 1)
    week = weekly_bars(bars)
    for directory, table in [("day", bars), ("week", week)]:
        with atomic_output(CLEAN / directory / path.name) as temporary:
            table.to_parquet(temporary, index=False)
    counts = dict(isin=path.stem, input_rows=len(frame), rows=len(bars), weeks=len(week),
                  removed=len(result.removed), gaps=int(bars.missing_sessions.gt(0).sum()),
                  **bars[FLAGS].sum().astype(int).to_dict())
    breaks = bars.loc[bars.break_end, ["isin", "date", "break_length_days"]].rename(columns={"date":"break_end"})
    breaks["break_start"] = bars.date.shift()[bars.break_end]
    jumps = bars.loc[bars.observed_return.abs().gt(0.5), ["isin", "symbol", "exchange", "date", "close",
                     "observed_return", "clean_return", "price_link_unverified", "adjusted_close_below_one", "break_end", "corporate_action_jump"]].copy()
    jumps["previous_date"] = bars.date.shift().reindex(jumps.index)
    # Cite endpoint prices on their original the exchange stitching scale in the sample ledger.
    native = bars.close.div(bars.history_price_factor)
    jumps["previous_close"] = native.shift().reindex(jumps.index)
    jumps["close"] = native.reindex(jumps.index)
    return (counts, result.removed.to_dict("records"), result.events, result.actions,
            breaks.to_dict("records"), result.levels, jumps.to_dict("records"))


def build():
    dirs = [DATA / "raw/day", DATA / "raw/bhavcopy_day", DATA / "processed/day"]
    RESULTS.mkdir(exist_ok=True, parents=True)
    checks = [dict(directory=str(d), **validate(d)) for d in dirs]
    pd.DataFrame(checks).to_csv(RESULTS / "validation_report.csv", index=False)
    refs = default_listing_files(DATA)
    listings = listing_dates(refs)
    main_isins = set(listing_dates([p for p in refs if "nse_equity" in p.name]))
    sessions = raw_checks(DATA, RESULTS, listings, main_isins)
    cal = pd.read_csv(CALENDAR)
    if BC_CALENDAR.exists():   # NSE PR-zip corporate actions the main calendar lacks (src.data.quality_bc)
        cal = pd.concat([cal, pd.read_csv(BC_CALENDAR)], ignore_index=True)
    cal = cal.dropna(subset=["isin"])
    cal["date"] = pd.to_datetime(cal.date).dt.tz_localize(TZ)
    actions = dict(tuple(cal.groupby(cal["isin"].str[:7])))
    cfg = load()["quality"]
    files = sorted(dirs[-1].glob("*.parquet"))
    master = pd.read_parquet(DATA / "processed/securities.parquet", columns=["isin", "bse_symbol"])
    bse_symbols = master.set_index("isin").bse_symbol.to_dict()
    outputs = [[] for _ in range(7)]
    with ProcessPoolExecutor(max_workers=4, initializer=_init,
                             initargs=(cfg, listings, actions, sessions, main_isins, bse_symbols)) as pool:
        for i, (counts, *logs) in enumerate(pool.map(_one, files, chunksize=12), start=1):
            outputs[0].append(counts)
            for dest, rows in zip(outputs[1:], logs):
                dest.extend(rows)
            if i % 1000 == 0:
                print(f"Built {i}/{len(files)}", flush=True)
    for name, records in zip(["counts", "removed", "events", "actions_checked", "breaks", "level_breaks_2015"], outputs):
        table = pd.DataFrame(records)
        if name == "events":
            table[~table.large_move].to_csv(RESULTS / "sub3_actions.csv", index=False)
            table = table[table.large_move]
            name = "restructures"
        table.to_csv(RESULTS / f"t5_{name}.csv", index=False)
    jumps = pd.DataFrame(outputs[-1]).sort_values(["isin", "date"], ignore_index=True)
    sample = jumps.sample(min(20, len(jumps)), random_state=cfg["sample_seed"])
    sample.to_csv(RESULTS / "jump_sample.csv", index=False)
    print(f"{len(jumps)} remaining jumps, {len(sample)} sampled", flush=True)
    return checks


if __name__ == "__main__":
    build()
