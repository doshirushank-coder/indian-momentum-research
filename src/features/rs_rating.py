"""Daily cross-sectional MAPRS research features. Run with python -m src.features.rs_rating."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import tomllib

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import RESEARCH_CUTOFF, research_only
from src.data._storage import atomic_output
from src.data.adjusted import PRICE_ACTION, SHARE_ACTIONS
from src.data.quality_bc import normalise_purpose
from src.data.securities import BSE_EQUITY_GROUPS, SHARE_ISIN
from src.data.stitch import TZ, read_daily

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/rs.toml"
OUTPUT = ROOT / "data/processed/features/rs/daily.parquet"


def settings(path=CONFIG):
    with open(path, "rb") as stream:
        cfg = tomllib.load(stream)["rs"]
    h, w = cfg["horizons"], cfg["weights"]
    if not h or len(h) != len(w) or any(type(n) is not int or n < 1 for n in h):
        raise ValueError("Invalid RS horizons")
    if min(w) < 0 or not np.isclose(sum(w), 1) or cfg["high_window"] < 1:
        raise ValueError("Invalid RS weights or high window")
    limits = np.asarray(cfg["fixed_thresholds"])
    if len(limits) != 99 or not np.isfinite(limits).all() or not (np.diff(limits) > 0).all():
        raise ValueError("Expected the 99 increasing thresholds in the MAPRS source")
    return cfg


def _share_terms(subject, factor):
    """Separate face-value changes from bonus entitlements on combined filings."""
    subject = normalise_purpose(subject)
    if re.search(PRICE_ACTION, subject):
        return {}
    split = any(re.search(SHARE_ACTIONS[k], subject) for k in ("split", "consolidation"))
    bonus = "bonus" in subject
    terms = {}
    if bonus:
        m = re.search(r"bonus\s*(?:issue)?\s*[-:]?\s*(\d+)\s*:\s*(\d+)", subject)
        if m and int(m[2]) > 0:
            terms["bonus"] = int(m[2]) / (int(m[1]) + int(m[2]))
        elif subject in ("two-for-one split and one-for-four bonus",
                         "ten-for-one split and five-for-one bonus"):
            # Two documented composite terms in the data cleaning curated action ledger.
            terms["bonus"] = 0.8 if subject.startswith("two") else 1 / 6
        elif not split and pd.notna(factor):
            terms["bonus"] = factor
    if split:
        if pd.notna(factor) and (not bonus or "bonus" in terms):
            terms["split"] = factor / terms.get("bonus", 1.)
        else:
            m = re.search(
                r"(?:split|division|consolidation).*?(\d+(?:\.\d+)?).*?\bto\s*"
                r"(?:face value|rs\.?|re\.?)?\s*(\d+(?:\.\d+)?)", subject,
            )
            if m and float(m[1]) > 0:
                terms["split"] = float(m[2]) / float(m[1])
    return terms


def action_factors(records):
    """Ex-date multipliers for raw closes and for restoring non-formal share events to the adjusted prices."""
    records = research_only(records)
    result = {}
    for (isin, day), group in records.groupby(["isin", "date"]):
        by_kind = {}
        for row in group.itertuples(index=False):
            for kind, factor in _share_terms(row.subject, row.factor).items():
                if np.isfinite(factor) and factor > 0:
                    by_kind.setdefault(kind, set()).add(round(factor, 12))
        if any(len(v) > 1 for v in by_kind.values()):
            continue  # conflicting terms cannot establish a conversion
        split = next(iter(by_kind.get("split", {1.})))
        ratio = max(split, 1 / split)
        whole = round(ratio) if ratio >= 1.5 and np.isclose(ratio, round(ratio), rtol=1e-8) else 1
        formal = (whole if split < 1 else 1 / whole)
        residual = next(iter(by_kind.get("bonus", {1.}))) * (1 if whole != 1 else split)
        if formal != 1 or residual != 1:
            result.setdefault(isin, []).append((day, formal, residual))
    return result


def _calendar(results, cutoff):
    tables = [pd.read_csv(results / name, usecols=["isin", "date", "subject", "factor"])
              for name in ("action_calendar.csv", "action_calendar_bc.csv")]
    # Infer additional predecessor/successor identities only when the data cleaning observed the match.
    matched = pd.read_csv(results / "actions_checked.csv",
                          usecols=["isin", "date", "ex_date", "subject", "terms_factor"])
    matched = matched.rename(columns={"terms_factor": "factor"})
    for table in [*tables, matched]:
        table["date"] = pd.to_datetime(table.date.str[:10]).dt.tz_localize(TZ)
    official = research_only(pd.concat(tables, ignore_index=True), cutoff=cutoff)
    matched = research_only(matched, cutoff=cutoff).copy()
    matched["ex_date"] = pd.to_datetime(matched.ex_date.str[:10]).dt.tz_localize(TZ)
    matched["date"] = matched[["date", "ex_date"]].max(axis=1)
    matched = matched.sort_values("date").drop_duplicates(["isin", "ex_date", "subject", "factor"])
    # the data cleaning can match more than one description of the same delayed event. Where the
    # calendar already resolves the action, apply it just once, on the ex-date.
    official_events = action_factors(official)
    resolved = {(isin, day) for isin, events in official_events.items() for day, _, _ in events}
    keep = [day == observed or (isin, day) not in resolved
            for isin, day, observed in matched[["isin", "ex_date", "date"]].itertuples(index=False, name=None)]
    return action_factors(pd.concat([official, matched.loc[keep]], ignore_index=True))


def stock_features(bars, events, cfg):
    """Score one equity in bar order, retaining flags for reconstructed returns and the adjusted prices estimates.

    'age' in Pine is bar_index since the first real trade. A zero-volume bar after
    listing can be a lagged price but can never receive a rating on that day.
    """
    bars = research_only(bars)
    dates = pd.DatetimeIndex(bars.date)
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Expected unique, ordered stock dates")
    traded = bars.volume.to_numpy(dtype=float) > 0
    first = np.flatnonzero(traded)
    if not len(first):
        return pd.DataFrame()
    bars = bars.iloc[first[0]:]
    traded = traded[first[0]:]
    dates = dates[first[0]:]
    raw = bars.raw_close.to_numpy(dtype=float, na_value=np.nan)
    kite = bars.kite_close.to_numpy(dtype=float, na_value=np.nan)
    venue = bars.exchange.to_numpy()
    adj = bars.adj_close.to_numpy(dtype=float, na_value=np.nan)
    raw = np.where(np.isfinite(raw) & (raw > 0), raw, np.nan)
    kite = np.where(np.isfinite(kite) & (kite > 0), kite, np.nan)
    adj = np.where(np.isfinite(adj) & (adj > 0), adj, np.nan)
    formal, residual = np.ones(len(bars)), np.ones(len(bars))
    for day, split, other in events:
        i = dates.searchsorted(day)
        if 0 < i < len(dates):
            formal[i] *= split
            residual[i] *= other
    split_basis = formal.cumprod()
    nonformal_basis = residual.cumprod()
    normalized = raw * split_basis
    # Kite has already neutralised splits and bonuses. On one venue its price ratio
    # cancels any later adjustment; restore documented bonuses and fractional splits.
    kite = kite * nonformal_basis
    proxy = adj * nonformal_basis
    age = np.arange(len(bars))
    # Link a Kite-only endpoint to exchange units using a paired archive quote on
    # the same venue. Prefer the last pair at that endpoint. If only a later pair
    # exists it becomes usable for a historical lag on/after the pair's own date.
    pair_at = np.full(len(bars), len(bars))
    for exchange in np.unique(venue):
        positions = age[venue == exchange]
        pairs = positions[np.isfinite(normalized[positions]) & np.isfinite(kite[positions])]
        if pairs.size:
            previous = pairs.searchsorted(positions, side="right") - 1
            pair_at[positions] = pairs[np.maximum(0, previous)]
    paired_scale = (normalized / kite)[np.minimum(pair_at, len(bars) - 1)]
    linked = np.where(np.isfinite(raw), normalized, kite * paired_scale)
    available = np.where(np.isfinite(raw), age, pair_at)
    score = np.zeros(len(bars))
    adjusted_score = np.zeros(len(bars))
    uses_proxy = np.zeros(len(bars), dtype=bool)
    reconstructed = np.zeros(len(bars), dtype=bool)
    for horizon, weight in zip(cfg["horizons"], cfg["weights"], strict=True):
        lag = np.maximum(0, age - horizon)
        exact = np.isfinite(raw) & np.isfinite(raw[lag])
        same_feed = (venue == venue[lag]) & np.isfinite(kite) & np.isfinite(kite[lag])
        linked_pair = (np.isfinite(linked) & np.isfinite(linked[lag]) &
                       (available <= age) & (available[lag] <= age))
        reconstructed |= ~exact & (same_feed | linked_pair)
        perf = np.where(linked_pair, linked / linked[lag], proxy / proxy[lag])
        perf = np.where(same_feed, kite / kite[lag], perf)
        score += weight * np.where(exact, normalized / normalized[lag], perf)
        adjusted_score += weight * (adj / adj[lag])
        uses_proxy |= ~(exact | same_feed | linked_pair)

    # The saved RS line is in contemporaneous rupees per index point. Compare all
    # bars for high flags on a consistent split basis. Never fill a missing index.
    bench = bars.benchmark.to_numpy(dtype=float, na_value=np.nan)
    line = raw / np.where(np.isfinite(bench) & (bench > 0), bench, np.nan)
    comparable_line = line * split_basis
    window = cfg["high_window"]
    line_max = pd.Series(comparable_line).rolling(window).max().to_numpy()
    price_max = pd.Series(normalized).rolling(window).max().to_numpy()
    high = pd.array(comparable_line >= line_max, dtype="boolean")
    high[np.isnan(line_max)] = pd.NA
    below_high = pd.array(normalized < price_max, dtype="boolean")
    below_high[np.isnan(price_max)] = pd.NA
    before = high & below_high
    before[np.isnan(line_max)] = pd.NA
    fixed = pd.array(np.searchsorted(cfg["fixed_thresholds"], score, side="right").clip(1, 99),
                     dtype="UInt8")
    fixed[(dates.date < cfg["fixed_available_from"]) | uses_proxy | ~np.isfinite(score)] = pd.NA
    return pd.DataFrame(dict(
        date=dates, isin=bars["isin"].to_numpy(), symbol=bars.symbol.to_numpy(),
        exchange=bars.exchange.to_numpy(), rs_score=np.where(uses_proxy, np.nan, score),
        rs_score_estimated=score, rs_reconstructed=reconstructed, rs_uses_proxy=uses_proxy,
        rs_score_adjusted=adjusted_score, rs_rating_fixed=fixed, rs_line=line,
        rs_new_high=high, rs_new_high_before_price=before,
    ), index=bars.index).loc[traded]


def _load_bse(db, directory, cutoff):
    db.execute("""CREATE TABLE bse(
        date TIMESTAMPTZ, isin VARCHAR, symbol VARCHAR, close DOUBLE, volume BIGINT)""")
    if directory is None:
        return
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    for path in sorted(directory.glob("[0-9]" * 8 + ".csv")):
        day = pd.to_datetime(path.stem, format="%Y%m%d")
        if day.date() > cutoff:
            continue
        data = pd.read_csv(path, usecols=lambda col: col in {
            "ISIN", "TckrSymb", "SctySrs", "ClsPric", "TtlTradgVol"
        })
        if "TtlTradgVol" not in data:
            data["TtlTradgVol"] = np.nan
        stocks = data[data.SctySrs.isin(BSE_EQUITY_GROUPS) &
                      data.ISIN.str.fullmatch(SHARE_ISIN, na=False)].copy()
        stocks["date"] = day.tz_localize(TZ)
        db.execute("""INSERT INTO bse SELECT date, ISIN, TckrSymb, ClsPric, TtlTradgVol
                      FROM stocks QUALIFY row_number() OVER (
                      PARTITION BY ISIN ORDER BY TtlTradgVol DESC, ends_with(TckrSymb,'#'), TckrSymb) = 1""")


def _prepare(db, data, cutoff, bse_cache):
    end = pd.Timestamp(cutoff, tz=TZ) + pd.Timedelta(days=1)
    _load_bse(db, bse_cache, cutoff)
    db.execute("""CREATE TABLE stitched AS
        SELECT date, isin, symbol, exchange, source, close, volume, archive_factor,
               superseded_by, identity, bse_in_nse_gap
        FROM read_parquet(?) WHERE date < ?""", [str(data / "processed/day/*.parquet"), end])
    db.execute("""CREATE TABLE nse AS
        SELECT a.date, coalesce(s.superseded_by, a.isin) isin, a.symbol, a.close, a.volume
        FROM read_parquet(?) a LEFT JOIN stitched s ON a.isin=s.isin AND a.date=s.date
        WHERE a.date < ?
        QUALIFY row_number() OVER (PARTITION BY coalesce(s.superseded_by, a.isin), a.date
            ORDER BY (a.volume > 0) DESC, CASE a.series WHEN 'EQ' THEN 1 WHEN 'BE' THEN 2
            WHEN 'BZ' THEN 3 WHEN 'SM' THEN 4 ELSE 5 END, a.volume DESC, a.symbol, a.isin)=1""",
               [str(data / "processed/nse_sessions.parquet"), end])
    db.execute("""CREATE TABLE first_nse AS SELECT isin, min(date) AS first_nse
        FROM (SELECT isin, date FROM nse WHERE volume>0 UNION ALL
              SELECT s.isin, s.date FROM stitched s ANTI JOIN nse USING (isin,date)
              WHERE s.exchange='NSE' AND s.volume>0
                AND s.superseded_by IS NULL AND s.identity IS DISTINCT FROM 'mismatch')
        GROUP BY isin""")
    db.execute("""CREATE TABLE bars AS
        WITH native AS (
            SELECT date, isin, symbol, 'NSE' exchange, close AS raw_close, volume, 1 priority FROM nse
            UNION ALL
            SELECT b.date, b.isin, b.symbol, 'BSE', b.close, coalesce(b.volume,s.volume), 2 FROM bse b
            LEFT JOIN first_nse n USING (isin)
            LEFT JOIN stitched s ON b.isin=s.isin AND b.date=s.date
            WHERE (n.first_nse IS NULL OR b.date<n.first_nse)
              AND s.superseded_by IS NULL AND (s.exchange IS NULL OR s.exchange='BSE')
              AND coalesce(b.volume,s.volume) IS NOT NULL
            UNION ALL
            SELECT date, s.isin, symbol, exchange,
                   CASE WHEN starts_with(source, 'bhav') THEN close*coalesce(archive_factor,1) END,
                   volume, 3 FROM stitched s LEFT JOIN first_nse n USING (isin)
            WHERE superseded_by IS NULL AND identity IS DISTINCT FROM 'mismatch'
              AND NOT bse_in_nse_gap AND (exchange='NSE' OR n.first_nse IS NULL OR date<n.first_nse)
        ), by_exchange AS (
            SELECT * FROM native QUALIFY row_number() OVER (
                PARTITION BY isin, date, exchange ORDER BY priority)=1
        ), chosen AS (
            SELECT * FROM by_exchange QUALIFY row_number() OVER (
                PARTITION BY isin, date ORDER BY (volume>0) DESC, priority)=1
        ), adjusted AS (
            SELECT date, isin, CASE WHEN NOT bad_price THEN close END AS adj_close
            FROM read_parquet(?) WHERE date < ? AND superseded_by IS NULL
              AND identity IS DISTINCT FROM 'mismatch'
        )
        SELECT c.date, c.isin, c.symbol, c.exchange, c.raw_close, c.volume, a.adj_close,
               CASE WHEN starts_with(s.source,'kite_') AND s.exchange=c.exchange AND
                         s.superseded_by IS NULL AND s.identity IS DISTINCT FROM 'mismatch'
                    THEN s.close END AS kite_close
        FROM chosen c LEFT JOIN adjusted a USING (isin, date)
        LEFT JOIN stitched s ON s.isin=c.isin AND s.date=c.date""",
               [str(data / "processed/adjusted/day/*.parquet"), end])


def _rank_year(db, year):
    # Counting today's linearly interpolated 1st..99th percentile thresholds
    # passed (including equality) is equivalent to using the last rank of a tie.
    return db.sql("""WITH population AS (
        SELECT *, count(*) OVER d AS traded_population, count(rs_score) OVER d AS rs_population,
               count(rs_score_estimated) OVER d AS rs_population_estimated,
               count(rs_score_adjusted) OVER d AS rs_population_adjusted,
               count(rs_score) OVER (PARTITION BY date ORDER BY rs_score) AS r,
               count(rs_score_estimated) OVER (PARTITION BY date ORDER BY rs_score_estimated) AS re,
               count(rs_score_adjusted) OVER (PARTITION BY date ORDER BY rs_score_adjusted) AS ra
        FROM scores WHERE year(date)=? WINDOW d AS (PARTITION BY date)
    ) SELECT * EXCLUDE(r,re,ra),
        CASE WHEN rs_score IS NOT NULL THEN
             CASE WHEN rs_population=1 THEN 99 ELSE
             greatest(1,least(99,100*(r-1)//(rs_population-1))) END END::UTINYINT rs_rating,
        CASE WHEN rs_score_estimated IS NOT NULL THEN
             CASE WHEN rs_population_estimated=1 THEN 99 ELSE
             greatest(1,least(99,100*(re-1)//(rs_population_estimated-1))) END END::UTINYINT rs_rating_estimated,
        CASE WHEN rs_score_adjusted IS NOT NULL THEN
             CASE WHEN rs_population_adjusted=1 THEN 99 ELSE
             greatest(1,least(99,100*(ra-1)//(rs_population_adjusted-1))) END END::UTINYINT rs_rating_adjusted
        FROM population ORDER BY date, isin""", params=[year]).to_arrow_table()


RATING_COLUMNS = ["rs_rating", "rs_rating_estimated", "rs_rating_adjusted", "rs_rating_fixed"]


def mask_thin_days(frame: pd.DataFrame, history: list, share: float = 0.5, window: int = 20):
    """Blank the ratings on days whose ranking population is below `share` x the median population of the
    previous `window` days (e.g. NSE holidays when only a few BSE stocks traded: 18-40 stocks).
    `history` carries earlier days' populations across calls. Adds `rs_thin_day`."""
    pops = frame.groupby("date")["rs_population"].max().sort_index()
    thin = set()
    for day, pop in pops.items():
        recent = history[-window:]
        if len(recent) >= 5 and pop < share * float(np.median(recent)):
            thin.add(day)
        else:
            history.append(pop)
    frame = frame.copy()
    frame["rs_thin_day"] = frame["date"].isin(thin)
    for column in RATING_COLUMNS:
        if column in frame:
            frame.loc[frame["rs_thin_day"], column] = np.nan
    return frame


def build(data=ROOT / "data", results=ROOT / "results", output=OUTPUT, *, bse_cache=None,
          config=CONFIG, cutoff=RESEARCH_CUTOFF):
    """Publish one date/ISIN table atomically after all cross-sectional ranks finish."""
    if cutoff > RESEARCH_CUTOFF:
        raise ValueError("Requested end falls after the research cutoff")
    cfg = settings(config)
    events = _calendar(results, cutoff)
    index = read_daily(data / "raw/day/NSE_NIFTY 500.parquet", columns=["date", "close"])
    benchmark = research_only(index, cutoff=cutoff).set_index("date").close
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp, duckdb.connect(str(Path(temp) / "rs.db")) as db:
        db.execute("SET TimeZone='Asia/Kolkata'")
        db.execute("SET threads=2")
        db.execute("SET memory_limit='850MB'")
        db.execute("SET preserve_insertion_order=false")
        _prepare(db, data, cutoff, bse_cache)
        has_scores = False
        for partition in range(32):
            bars = db.execute("""SELECT * FROM bars WHERE hash(isin)%32=? ORDER BY isin,date""",
                              [partition]).df()
            bars["benchmark"] = bars.date.map(benchmark)
            frames = [stock_features(group, events.get(isin, ()), cfg)
                      for isin, group in bars.groupby("isin", sort=False)]
            frames = [frame for frame in frames if not frame.empty]
            if not frames:
                continue
            batch = pd.concat(frames, ignore_index=True)
            if not has_scores:
                db.execute("CREATE TABLE scores AS SELECT * FROM batch WHERE false")
                has_scores = True
            db.execute("INSERT INTO scores SELECT * FROM batch")
        if not has_scores:
            raise ValueError("No research trades to rank")
        years = db.sql("SELECT DISTINCT year(date) FROM scores ORDER BY 1").fetchall()
        with atomic_output(output) as stage:
            writer = None
            history = []
            try:
                for (year,) in years:
                    table = pa.Table.from_pandas(mask_thin_days(_rank_year(db, year).to_pandas(), history),
                                                 preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(stage, table.schema, compression="zstd")
                    writer.write_table(table, row_group_size=64000)
            finally:
                if writer is not None:
                    writer.close()
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bse-cache", type=Path, help="local dated BSE bhavcopy CSV extracts (YYYYMMDD.csv)")
    args = parser.parse_args()
    print(build(bse_cache=args.bse_cache))
