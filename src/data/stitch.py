"""Offline ISIN-based daily history. Run python -m src.data.stitch --help."""
from __future__ import annotations

import argparse
import fcntl
from math import isclose
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.config import RESEARCH_CUTOFF, load, research_only
from src.data._storage import atomic_output
from src.data.securities import SHARE_ISIN

ROOT = Path(__file__).resolve().parents[2]
TZ = "Asia/Kolkata"
OHLC = ["open", "high", "low", "close"]
SOURCES = {"kite_bse", "kite_nse", "bhav_nse", "bhav_nse_sme", "bhav_bse", "bhav_bse_sme"}
AUDIT_COLUMNS = [
    "isin", "rows", "first_date", "last_date", "first_nse", "listing_date", "listing_check",
    "switch_date", "pre_nse_rows", "pre_nse_years", "sme_rows", "unknown_segment_rows",
    "migration_date", "pre_main_sme_years", "kite_pairs", "bhav_pairs", "median_abs_gap",
    "max_abs_gap", "price_gap_flag", "switch_calibration", "overlap_pairs", "switch_ratio",
    "max_ratio_deviation", "isin_conflict_rows", "listing_gap_days", "gap_type", "bse_rows_used",
    "segment_from_bhavcopy_rows", "segment_assumed_rows", "identity_confirmed_rows",
    "identity_old_isin_rows", "identity_mismatch_rows", "identity_unverified_rows", "superseded_rows",
    "pre_listing_kite_rows_dropped", "bse_returns_usable", "nse_archive_rows_before_switch",
    "archive_fill", "archive_fill_reason", "archive_rows_filled", "archive_factor_segments",
    "bse_gap_rows",
]
FULL_ISIN_ARCHIVE = pd.Timestamp("2011-06-22", tz="Asia/Kolkata")  # first NSE bhavcopy with ISINs (fallback)
HISTORY_START = pd.Timestamp("2011-01-01").date()
SME_SERIES = {"SM", "ST"}


@dataclass(frozen=True)
class Settings:
    volume_warmup_sessions: int
    median_gap: float
    single_day_gap: float
    overlap_sessions: int
    min_overlap_pairs: int
    max_ratio_deviation: float
    archive_min_pairs: int
    archive_step_ratio: float
    archive_required_share: float
    archive_pair_tolerance: float
    archive_max_deviation: float
    archive_gap_sessions: int

    def __post_init__(self):
        if not 1 <= self.min_overlap_pairs <= self.overlap_sessions:
            raise ValueError("Invalid overlap window or minimum pair count")
        if min(self.volume_warmup_sessions, self.median_gap, self.single_day_gap,
               self.max_ratio_deviation) < 0:
            raise ValueError("Stitch settings must be nonnegative")
        if (self.archive_min_pairs < 1 or self.archive_step_ratio <= 1 or self.archive_gap_sessions < 0
                or not 0 < self.archive_required_share <= 1
                or not 0 <= self.archive_pair_tolerance <= self.archive_max_deviation < 1):
            raise ValueError("Invalid archive fill settings")


def read_daily(path: Path, columns=None) -> pd.DataFrame:
    end = pd.Timestamp(RESEARCH_CUTOFF, tz=TZ) + pd.Timedelta(days=1)
    frame = pd.read_parquet(path, columns=columns, filters=[("date", "<", end)])
    frame["date"] = frame["date"].dt.tz_convert(TZ)
    return research_only(frame)


def _quotes(candles: pd.DataFrame) -> pd.DataFrame:
    """Choose Kite OHLCV on overlap. Borrow only same-session segment evidence from archives."""
    if not candles["source"].isin(SOURCES).all():
        raise ValueError("Unknown daily candle source")
    if not candles.date.eq(candles.date.dt.normalize()).all():
        raise ValueError("Expected one midnight candle per local trading date")
    candles = candles.assign(exchange=candles.source.str.split("_").str[1].str.upper(),
                             archive=candles.source.str.startswith("bhav"))
    keys = ["exchange", "date"]
    if candles.duplicated(keys + ["archive"]).any():
        raise ValueError("Ambiguous quotes for one ISIN, exchange, feed and date")
    archive = candles.loc[candles.archive].set_index(keys)
    selected = candles.sort_values("archive", kind="stable").drop_duplicates(keys).set_index(keys)
    selected["is_sme"] = archive.source.str.endswith("_sme").astype("boolean").reindex(selected.index)
    selected["segment_source"] = pd.Series("archive", index=archive.index, dtype="string").reindex(selected.index)
    if "evidence_sme" in selected:
        # Dated evidence attached to Kite rows: NSE bhavcopy series, or a BSE SME listing that is SME today.
        found = selected.is_sme.isna() & selected.evidence_sme.notna()
        selected.loc[found, "is_sme"] = selected.loc[found, "evidence_sme"].astype("boolean")
        selected.loc[found, "segment_source"] = selected.loc[found, "evidence_source"]
    # A dated segment takes precedence over a Kite symbol (which may be today's alias).
    if "series" in archive:
        selected["series"] = archive.series.reindex(selected.index)
    selected["symbol"] = archive.symbol.reindex(selected.index).combine_first(selected.symbol)
    return selected.reset_index().sort_values("date", kind="stable")


def _exceeds(value, threshold):
    # A mathematical boundary such as 105 / 100 - 1 can round one ULP above 5%.
    return value > threshold and not isclose(value, threshold, rel_tol=1e-12, abs_tol=1e-14)


def _date(ts):
    return ts.date() if pd.notna(ts) else None


def _archive_factors(period, bse_close, cfg):
    """Resolve every archive trade to a segment median, or reject the whole period."""
    raw = period.set_index("date").close.sort_index()
    reference = bse_close.reindex(raw.index)
    ratios = raw[raw.gt(0)].div(reference[reference.gt(0)]).dropna()
    ratios = ratios[np.isfinite(ratios)]
    minimum = cfg.archive_min_pairs
    if len(ratios) < minimum:
        return None, 0, f"Only {len(ratios)} positive overlap pairs (minimum {minimum})"

    values = ratios.to_numpy()
    jumps = np.abs(np.diff(np.log(values))) >= np.log(cfg.archive_step_ratio) - 1e-12
    cuts = [0]
    for i in np.flatnonzero(jumps) + 1:
        left = np.median(values[max(cuts[-1], i - minimum):i])
        right = np.median(values[i:i + minimum])
        direction = np.sign(values[i] - values[i - 1])
        if direction * np.log(right / left) < np.log(cfg.archive_step_ratio) - 1e-12:
            continue
        if raw.index.get_loc(ratios.index[i]) - raw.index.get_loc(ratios.index[i - 1]) > 1:
            return None, 0, f"Step at {ratios.index[i].date()} spans unpaired archive trades"
        cuts.append(i)
    factors = pd.Series(index=raw.index, dtype=float)
    for start, end in zip(cuts, [*cuts[1:], len(values)]):
        segment = values[start:end]
        day = ratios.index[start]
        if len(segment) < minimum:
            return None, 0, f"Segment at {day.date()} has {len(segment)} overlap pairs (minimum {minimum})"
        factor = np.median(segment)
        deviation = np.abs(segment / factor - 1)
        share = np.mean(deviation <= cfg.archive_pair_tolerance + 1e-12)
        if share < cfg.archive_required_share or _exceeds(deviation.max(), cfg.archive_max_deviation):
            return None, 0, (f"Segment at {day.date()}: {share:.1%} within tolerance, "
                             f"maximum deviation {deviation.max():.1%}")
        factors.loc[raw.index[0] if start == 0 else day] = factor
    return factors.ffill(), len(cuts), ""


def _archive_gaps(nse_dates, first_kite, calendar, limit):
    """Open intervals between consecutive NSE trades up to and including the Kite handoff."""
    dates = nse_dates[nse_dates <= first_kite]
    missing = calendar.searchsorted(dates[1:], side="left") - calendar.searchsorted(dates[:-1], side="right")
    return [(dates[i], dates[i + 1]) for i in np.flatnonzero(missing > limit)]


def stitch(candles: pd.DataFrame, cfg: Settings, listing_date=None, *, archive_period=None,
           session_calendar=None) -> tuple[pd.DataFrame, dict]:
    """Stitch one ISIN. Archive-fill medians are retrospective price-basis adjustments."""
    candles = research_only(candles)
    if candles.empty or candles["isin"].nunique(dropna=False) != 1:
        raise ValueError("Expected research candles for exactly one ISIN")
    fill_status, fill_reason, segments = "none", "", 0
    factors = None
    if archive_period is not None:
        archive_period = research_only(archive_period)
        if len(archive_period):
            bse_close = candles.loc[candles.source.eq("kite_bse")].set_index("date").close
            factors, segments, fill_reason = _archive_factors(archive_period, bse_close, cfg)
            fill_status = "unstable" if factors is None else "filled"
            if factors is not None:
                candles = pd.concat([candles, archive_period], ignore_index=True)
    # The same publication can appear in both the delisted-stock recovery and a supplemental archive.
    candles = candles.drop_duplicates(["date", "source", "symbol", *OHLC, "volume"])
    quotes = _quotes(candles)
    bse = quotes[quotes.exchange.eq("BSE")].set_index("date")
    nse = quotes[quotes.exchange.eq("NSE")].set_index("date")
    first_nse = nse.index.min()
    pre = bse if nse.empty else bse[bse.index < first_nse]
    gap_rows = []
    restarts = []
    if factors is not None:
        first_kite = nse.index[nse.source.eq("kite_nse")].min()
        for left, right in _archive_gaps(nse.index, first_kite, session_calendar, cfg.archive_gap_sessions):
            gap_rows.append(bse[(bse.index > left) & (bse.index < right)])
            restarts.append(right)
    out = pd.concat([pre, *gap_rows, nse]).sort_index()
    switch = bool(len(pre) and len(nse))
    out["bse_in_nse_gap"] = out.exchange.eq("BSE") & (out.index >= first_nse)
    out["is_switch_day"] = out.exchange.eq("NSE") & out.exchange.shift().eq("BSE")
    out["volume_warmup"] = False
    for day in ([first_nse] if switch else []) + restarts:
        start = nse.index.get_loc(day)
        out.loc[nse.index[start:start + cfg.volume_warmup_sessions], "volume_warmup"] = True
    for venue, frame in (("bse", bse), ("nse", nse)):
        out[f"volume_{venue}"] = frame.volume.astype("Int64").reindex(out.index)

    sme = out.is_sme.fillna(False)
    main = out.is_sme.eq(False).fillna(False)
    migrations = out.index[main & sme.cummax()]
    migration = migrations.min()
    out["migration_date"] = pd.Series(pd.NaT, dtype=out.index.dtype, index=out.index)
    if pd.notna(migration):
        out.loc[migration:, "migration_date"] = migration
    # The snapshot master cannot establish segment membership on historical Kite-only days.
    # Unadjusted archive returns and price links at every provider/basis boundary need review.
    out["price_basis"] = np.where(out.archive, "unadjusted", "kite_adjusted")
    out["archive_factor"] = np.nan
    out["volume"] = out.volume.astype(float)
    if factors is not None:
        out["archive_factor"] = factors.reindex(out.index)
        out[OHLC] = out[OHLC].astype(float)
        out.loc[factors.index, OHLC] = out.loc[factors.index, OHLC].div(factors, axis=0)
        out.loc[factors.index, "volume"] *= factors
        out.loc[factors.index, "price_basis"] = "kite_bse_adjusted"
    out["price_link_unverified"] = out.exchange.ne(out.exchange.shift()) | out.price_basis.ne(out.price_basis.shift())
    out.iloc[0, out.columns.get_loc("price_link_unverified")] = False

    # Compare actual prices on both exchanges, even when a higher-priority feed won selection.
    ratios = {}
    for feed in ("kite", "bhav"):
        sample = candles[candles.source.str.startswith(feed)]
        ns = sample[sample.source.str.startswith(feed + "_nse")].set_index("date").close
        bs = sample[sample.source.str.startswith(feed + "_bse")].set_index("date").close
        valid = ns[ns > 0].div(bs[bs > 0]).dropna().sort_index()
        ratios[feed] = valid
    gaps = pd.concat([x.sub(1).abs() for x in ratios.values()])
    # Evaluate each price basis independently so one feed cannot dilute the other's median.
    med_gap = max((float(x.sub(1).abs().median()) for x in ratios.values() if len(x)), default=np.nan)
    max_gap = gaps.max()
    out["bse_scale_asof"] = np.nan
    calibration = "no_switch"
    near = pd.Series(dtype=float)
    ratio = deviation = np.nan
    if switch or factors is not None:
        calibration = "incompatible_basis"
        if factors is not None or pre.archive.iloc[-1] == nse.archive.iloc[0]:
            feed = "kite" if factors is not None or not nse.archive.iloc[0] else "bhav"
            calibration_rows = nse[nse.source.eq("kite_nse")] if factors is not None else nse
            window = calibration_rows.iloc[:cfg.overlap_sessions]
            near = ratios[feed].reindex(window.index).dropna()
            ratio = near.median()
            deviation = near.div(ratio).sub(1).abs().max()
            calibration = "insufficient_overlap"
            if len(window) == cfg.overlap_sessions and len(near) >= cfg.min_overlap_pairs:
                calibration = "unstable" if _exceeds(deviation, cfg.max_ratio_deviation) else "stable"
                if calibration == "stable":
                    out.loc[window.index[-1]:, "bse_scale_asof"] = ratio

    listing = pd.Timestamp(listing_date).date() if pd.notna(listing_date) else None
    check = "no_nse" if nse.empty else "unavailable"
    gap_days = np.nan
    if listing and len(nse):
        gap_days = (first_nse.date() - listing).days
        if listing == first_nse.date():
            check = "match"
        elif listing < HISTORY_START:
            check = "listed_before_history"
        else:
            check = "mismatch"
    first_sme = out.index[sme].min()
    leading_sme = bool(sme.iloc[0] and pd.notna(migration))
    pre_years = (first_nse - pre.index[0]).days / 365.2425 if switch else np.nan
    sme_years = (migration - first_sme).days / 365.2425 if leading_sme else np.nan
    info = dict(isin=out["isin"].iat[0], rows=len(out), first_date=_date(out.index.min()),
                last_date=_date(out.index.max()), first_nse=_date(first_nse), listing_date=listing,
                listing_check=check, switch_date=_date(first_nse) if switch else None,
                pre_nse_rows=len(pre) if switch else 0, pre_nse_years=pre_years,
                sme_rows=int(sme.sum()), unknown_segment_rows=int(out.is_sme.isna().sum()),
                migration_date=_date(migration), pre_main_sme_years=sme_years,
                kite_pairs=len(ratios["kite"]), bhav_pairs=len(ratios["bhav"]),
                median_abs_gap=med_gap, max_abs_gap=max_gap,
                price_gap_flag=bool(_exceeds(med_gap, cfg.median_gap) or _exceeds(max_gap, cfg.single_day_gap)),
                switch_calibration=calibration, overlap_pairs=len(near), switch_ratio=ratio,
                max_ratio_deviation=deviation, listing_gap_days=gap_days,
                gap_type=("level" if _exceeds(med_gap, cfg.median_gap)
                          else "spikes" if _exceeds(max_gap, cfg.single_day_gap) else ""),
                bse_rows_used=int(out.exchange.eq("BSE").sum()),
                # Returns across the switch are usable when the BSE history is rescaled (stable) or
                # already on NSE's level (unstable, but the median ratio is within the median-gap limit).
                archive_fill=fill_status, archive_fill_reason=fill_reason,
                archive_rows_filled=len(factors) if factors is not None else 0,
                archive_factor_segments=segments, bse_gap_rows=int(out.bse_in_nse_gap.sum()),
                bse_returns_usable=(None if not switch and factors is None else bool(
                    calibration == "stable"
                    or (calibration == "unstable" and pd.notna(ratio) and not _exceeds(abs(ratio - 1), cfg.median_gap)))))
    for col, dtype in [("series", "string"), ("isin_inferred", "boolean"), ("isin_conflict_with", "string"),
                       ("segment_source", "string"), ("identity", "string"), ("identity_isin", "string"),
                       ("superseded_by", "string")]:
        out[col] = out[col].astype(dtype) if col in out else pd.Series(pd.NA, index=out.index, dtype=dtype)
    info["isin_conflict_rows"] = int(out.isin_conflict_with.notna().sum())
    info["segment_from_bhavcopy_rows"] = int(out.segment_source.isin(["archive", "nse_bhavcopy"]).sum())
    info["segment_assumed_rows"] = int(out.segment_source.eq("current_bse_sme").sum())
    for label in ("confirmed", "old_isin", "mismatch", "unverified"):
        info[f"identity_{label}_rows"] = int(out.identity.eq(label).sum())
    info["superseded_rows"] = int(out.superseded_by.notna().sum())
    fields = ["isin", "symbol", "exchange", "source", "series", "is_sme", "segment_source", "isin_inferred",
              "isin_conflict_with", "identity", "identity_isin", "superseded_by", *OHLC, "volume", "volume_bse", "volume_nse", "is_switch_day",
              "volume_warmup", "migration_date", "price_basis", "archive_factor", "bse_in_nse_gap",
              "price_link_unverified", "bse_scale_asof"]
    if "oi" in out:
        fields.append("oi")
    return out[fields].reset_index(), info


def prices_asof(daily: pd.DataFrame, asof) -> pd.DataFrame:
    """Price view of the selected history using adjustments known by the requested close.

    Until Kite NSE starts, the full archive-only period cannot be certified. Use
    native archive candles then, and expose BSE gap history only after NSE returns.
    """
    day = pd.Timestamp(asof)
    day = day.tz_localize(TZ) if day.tz is None else day.tz_convert(TZ)
    view = research_only(daily).loc[lambda x: x.date <= day].copy()
    filled = view["archive_factor"].notna() if "archive_factor" in view else None
    if filled is not None and filled.any() and not view.source.eq("kite_nse").any():
        view.loc[filled, OHLC] = view.loc[filled, OHLC].mul(view.loc[filled, "archive_factor"], axis=0)
        view.loc[filled, "volume"] = view.loc[filled, "volume_nse"].to_numpy(dtype=float)
        view.loc[filled, "price_basis"] = "unadjusted"
        view.loc[filled, "archive_factor"] = np.nan
        view.loc[filled, "price_link_unverified"] = True
        last_nse = view.loc[view.exchange.eq("NSE"), "date"].max()
        return view[~(view.bse_in_nse_gap & view.date.gt(last_nse))]
    if view.empty or pd.isna(factor := view.bse_scale_asof.iat[-1]):
        return view
    if filled is not None and filled.any():
        first_kite = view.loc[view.source.eq("kite_nse"), "date"].iloc[0]
        adjusted = view.date.lt(first_kite) & (view.source.eq("kite_bse") | view.archive_factor.notna())
        view[OHLC] = view[OHLC].astype(float)
        view.loc[adjusted, OHLC] *= factor
        linked = adjusted | view.date.eq(first_kite)
        view.loc[linked & adjusted.shift(fill_value=False), "price_link_unverified"] = False
        return view
    switch = view[view.is_switch_day].iloc[0]
    # A factor for the final BSE feed only calibrates the contiguous tail on that basis.
    prior = view[view.date < switch.date]
    other = prior.loc[prior.price_basis.ne(switch.price_basis), "date"]
    adjusted = view.date.lt(switch.date)
    if len(other):
        adjusted &= view.date.gt(other.iloc[-1])
    view[OHLC] = view[OHLC].astype(float)
    view.loc[adjusted, OHLC] *= factor
    view.loc[view.is_switch_day, "price_link_unverified"] = False
    return view


def volume_feature(values: pd.Series, daily: pd.DataFrame) -> pd.Series:
    """Mask a computed volume-based feature, including rolling features, on warm-up sessions."""
    if not values.index.equals(daily.index):
        raise ValueError("Volume feature and daily rows must have identical indices")
    return values.mask(daily.volume_warmup)


def listing_dates(paths: list[Path]) -> dict:
    """Read official local NSE main/SME listing files (or normalized isin,listing_date CSVs)."""
    records = []
    for path in paths:
        data = pd.read_csv(path, dtype=str)
        data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_")
        data = data.rename(columns={"isin_number": "isin", "date_of_listing": "listing_date"})
        raw = data.listing_date.str.strip()
        iso = raw.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)
        dates = pd.to_datetime(raw.where(iso), format="%Y-%m-%d")
        dates.loc[~iso] = pd.to_datetime(raw[~iso], format="mixed", dayfirst=True)
        records.append(pd.DataFrame({"isin": data["isin"].str.strip(), "date": dates}))
    if not records:
        return {}
    return pd.concat(records).groupby("isin").date.min().to_dict()


def _archived_identities(inputs, master):
    """Flag same-session NSE symbol reuse across ISINs without asserting corporate continuity."""
    symbol_map = master.loc[master.nse_symbol.notna(), ["nse_symbol"]].reset_index()
    matches = []
    for paths in inputs.values():
        for path in paths:
            rows = read_daily(path, columns=["date", "source", "symbol", "isin"])
            rows = rows.loc[rows.source.str.startswith("bhav_nse"), ["date", "symbol", "isin"]]
            rows = rows.rename(columns={"isin": "archive_isin"}).merge(
                symbol_map, left_on="symbol", right_on="nse_symbol")
            other = rows.loc[rows.archive_isin.ne(rows["isin"]), ["isin", "date", "archive_isin"]]
            if len(other):
                matches.append(other)
    if not matches:
        return {}
    rows = pd.concat(matches, ignore_index=True).drop_duplicates().set_index(["isin", "date"])
    # A symbol can occur under multiple ISINs or series in one session.
    singles = rows[~rows.index.duplicated(keep=False)].archive_isin
    multiple = rows[rows.index.duplicated(keep=False)].archive_isin.groupby(level=[0, 1]).agg(
        lambda ids: ",".join(sorted(ids)))
    identifiers = pd.concat([singles, multiple])
    return {isin: group.droplevel("isin") for isin, group in identifiers.groupby(level="isin")}


def default_listing_files(data: Path) -> list[Path]:
    """Latest official NSE main-board and SME lists archived by the securities list (data/raw/reference)."""
    found = []
    for pattern in ("nse_equity_*.csv", "nse_sme_*.csv"):
        files = sorted((data / "raw/reference").glob(pattern))
        if files:
            found.append(files[-1])
    return found


def _same_security(kite_close: pd.Series, other_close: pd.Series, *, min_corr=0.7, windows=10,
                   tolerance=0.01, share=0.9, minimum=5):
    """True when two close series are one security (Kite is adjusted, bhavcopy is not); None if too short.

    Kite rounds back-adjusted prices (a stock adjusted ~100x shows 7.04, 7.00, 6.97 all as 7.0), so
    daily moves can't be compared directly. Primary test: correlation of non-overlapping 5-session
    returns, by rank (rounding noise is small next to 5-day moves; ranks ignore stray rows). With fewer than ``windows`` such returns,
    compare daily moves within ``tolerance``, but only when Kite's rounding is small (< 0.5%).
    """
    both = pd.concat([kite_close, other_close], axis=1, keys=["k", "o"], sort=True).dropna()
    both = both[(both > 0).all(axis=1)]
    weekly = both.iloc[::5].pct_change().dropna()
    if len(weekly) >= windows:
        # Rank correlation: a few stray rows (e.g. a ratio jumping 10 -> 1 at a split) cannot swing it.
        corr = weekly.k.corr(weekly.o, method="spearman")
        return bool(pd.notna(corr) and corr >= min_corr)
    rounding = 0.1 / both.k
    if len(both) < minimum + 1 or rounding.max() >= 0.005:
        return None
    daily = both.pct_change().iloc[1:]
    return bool((daily.k - daily.o).abs().lt(tolerance).mean() >= share)


def _identities(master: pd.DataFrame, data: Path, sessions: pd.DataFrame):
    """Check every Kite NSE candle against NSE's dated ISIN for that session.

    confirmed: the current ISIN traded on NSE that day. old_isin: the symbol traded under another
    ISIN that moves with Kite's prices (the same company before an ISIN change). mismatch: another
    ISIN whose prices do not match. unverified: no bhavcopy evidence. Returns per-ISIN frames and
    {old_isin: {date: new_isin}} for rows already covered by the current ISIN's Kite history.
    """
    own = {isin: frame.set_index("date") for isin, frame in sessions.groupby("isin", observed=True)}
    by_symbol = sessions.set_index(["symbol", "date"]).sort_index()
    # Old and new ISINs of one company share the issuer code (e.g. INE945H01013 VISHALRET -> INE945H01021
    # V2RETAIL), so a predecessor under a different symbol is still found.
    issuer = sessions["isin"].astype(str).str[:7]
    by_issuer = {code: frame.set_index("date") for code, frame in sessions.groupby(issuer, observed=True)}
    result, superseded = {}, defaultdict(dict)
    for isin, item in master.iterrows():
        if item.chosen_exchange != "NSE" or pd.isna(item.chosen_symbol):
            continue
        path = data / "raw/day" / f"NSE_{item.chosen_symbol}.parquet"
        if not path.is_file():
            continue
        kite = read_daily(path, columns=["date", "close"]).set_index("date").close
        mine = own.get(isin)
        known = kite.index.isin(mine.index) if mine is not None else np.zeros(len(kite), bool)
        frame = pd.DataFrame({"identity": np.where(known, "confirmed", "unverified"),
                              "identity_isin": pd.NA}, index=kite.index)
        symbol = item.nse_symbol if pd.notna(item.nse_symbol) else item.chosen_symbol
        missing = kite.index[~known]
        if len(missing):
            candidates = []
            if symbol in by_symbol.index.get_level_values(0):
                candidates.append(by_symbol.loc[symbol])
            if isin[:7] in by_issuer:
                candidates.append(by_issuer[isin[:7]].drop(columns="symbol", errors="ignore"))
            rows = (pd.concat(candidates)[["isin", "close"]] if candidates
                    else pd.DataFrame(columns=["isin", "close"]))
            rows = rows[rows.index.isin(missing) & rows["isin"].astype(str).ne(isin)]
            rows = rows.reset_index().drop_duplicates(["isin", "date"]).set_index("date")
            for other, group in rows.groupby("isin", observed=True):
                other = str(other)
                group = group[~group.index.duplicated()]
                same = _same_security(kite.reindex(group.index), group.close)
                label = {True: "old_isin", False: "mismatch", None: "unverified"}[same]
                # Never overwrite a date already matched to another predecessor.
                free = frame.loc[group.index, "identity"].ne("old_isin")
                dates = group.index[free.to_numpy()]
                frame.loc[dates, "identity"] = label
                frame.loc[dates, "identity_isin"] = other
                group = group.loc[dates]
                if same:
                    superseded[other].update({day: isin for day in group.index})
        result[isin] = frame
    return result, superseded


def build(data: Path, results: Path, *, archives=(), listings=()) -> pd.DataFrame:
    """Rebuild from permitted local sources. Publish staged files, then the audit manifest."""
    if not (data / "raw/day").is_dir():
        raise FileNotFoundError(data / "raw/day")
    master = pd.read_parquet(data / "processed/securities.parquet").set_index("isin")
    if not master.index.is_unique:
        raise ValueError("Duplicate ISIN in security master")
    inputs = defaultdict(list)
    for directory in [data / "raw/bhavcopy_day", *archives]:
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in directory.glob("*.parquet"):
            if not SHARE_ISIN.fullmatch(path.stem):
                raise ValueError(f"Expected ISIN filename: {path}")
            inputs[path.stem].append(path)
    conflicts = _archived_identities(inputs, master)
    dates = listing_dates(list(listings) or default_listing_files(data))
    sessions_path = data / "processed/nse_sessions.parquet"
    sessions = read_daily(sessions_path) if sessions_path.is_file() else None
    full_archive = FULL_ISIN_ARCHIVE
    calendar = None
    if sessions is not None:
        calendar = pd.DatetimeIndex(sessions.date.unique()).sort_values()
        own_sessions = sessions.groupby("isin", observed=True)
        explicit = sessions.loc[~sessions.isin_inferred.astype(bool), "date"]
        if len(explicit):
            full_archive = min(explicit.min(), FULL_ISIN_ARCHIVE)
        series_by_isin = {i: f.set_index("date").series.astype(str)
                          for i, f in own_sessions}
        sme_by_isin = {i: f for i, f in sessions[sessions.series.astype(str).isin(SME_SERIES)].groupby("isin", observed=True)}
        identities, superseded = _identities(master, data, sessions)
    else:
        series_by_isin, sme_by_isin, identities, superseded = {}, {}, {}, {}
    cfg = Settings(**load()["stitch"])
    output = data / "processed/day"
    output.mkdir(parents=True, exist_ok=True)
    report = results / "stitch_by_isin.csv"
    rows = []
    with (output / ".stitch.lock").open("a") as lock, TemporaryDirectory(dir=output) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stage = Path(tmp)
        for isin in sorted(set(master.index) | inputs.keys()):
            if not SHARE_ISIN.fullmatch(isin):
                raise ValueError(f"Invalid equity ISIN: {isin}")
            parts = []
            dropped = 0
            archive_period = None
            if isin in master.index:
                item = master.loc[isin]
                for ex, sym in (("BSE", item.bse_symbol), ("NSE", item.chosen_symbol)):
                    if pd.isna(sym) or (ex == "NSE" and item.chosen_exchange != "NSE"):
                        continue
                    if Path(sym).name != sym:
                        raise ValueError(f"Invalid symbol for {isin}")
                    path = data / "raw/day" / f"{ex}_{sym}.parquet"
                    if path.is_file():
                        bars = read_daily(path).reset_index(drop=True).assign(
                            isin=isin, source="kite_" + ex.lower(), symbol=sym)
                        if ex == "NSE" and isin in conflicts:
                            bars["isin_conflict_with"] = bars.date.map(conflicts[isin])
                        if ex == "NSE" and isin in identities:
                            ids = identities[isin]
                            bars["identity"] = bars.date.map(ids.identity)
                            bars["identity_isin"] = bars.date.map(ids.identity_isin)
                        if ex == "NSE":
                            # Segment from the dated NSE series of this ISIN, or of the predecessor ISIN
                            # the row was matched to (identity = old_isin).
                            series = pd.Series(pd.NA, index=bars.index, dtype="object")
                            if isin in series_by_isin:
                                series = bars.date.map(series_by_isin[isin])
                            if "identity" in bars:
                                pred = bars.identity.eq("old_isin")
                                for other, matched in bars[pred].groupby("identity_isin"):
                                    if other in series_by_isin:
                                        series.loc[matched.index] = matched.date.map(series_by_isin[other])
                            bars["evidence_sme"] = series.isin(SME_SERIES).where(series.notna())
                            bars["evidence_source"] = np.where(series.notna(), "nse_bhavcopy", None)
                            # Kite can hold NSE candles from before the security traded on NSE (e.g. a
                            # stock moving from BSE). Where the archive has full ISIN coverage, drop
                            # unverified candles dated before the first archive evidence of this security.
                            ids = identities.get(isin)
                            seen = ids.index[ids.identity.isin(["confirmed", "old_isin"])] if ids is not None else []
                            if len(seen) and seen.min() > full_archive:
                                early = bars.date.lt(seen.min()) & bars.identity.eq("unverified")
                                dropped = int(early.sum())
                                bars = bars[~early]
                            own = series_by_isin.get(isin)
                            if own is not None and own.index.min() < bars.date.min():
                                earlier = own_sessions.get_group(isin)
                                earlier = earlier.loc[earlier.date.lt(bars.date.min())].copy()
                                earlier["source"] = np.where(earlier.series.isin(SME_SERIES),
                                                             "bhav_nse_sme", "bhav_nse")
                                archive_period = earlier.astype({"isin": str, "symbol": str, "series": str})
                                if isin in superseded:
                                    archive_period["superseded_by"] = archive_period.date.map(superseded[isin])
                        if ex == "BSE" and item.chosen_exchange == "BSE" and bool(item.get("is_sme", False) is True or item.get("is_sme", False) == True):
                            # Migration only goes SME -> main board, so an SME listing today was SME before.
                            bars["evidence_sme"] = True
                            bars["evidence_source"] = "current_bse_sme"
                        parts.append(bars)
            if isin in sme_by_isin and isin in master.index:
                # Only current listings: non-current ISINs already carry these rows via the delisted-stock recovery (with markers).
                sme_rows = sme_by_isin[isin]
                kite_nse = set().union(*[set(x.date) for x in parts if (x.source == "kite_nse").any()])
                sme_rows = sme_rows[~sme_rows.date.isin(kite_nse)]
                if len(sme_rows):
                    sme_rows = sme_rows.assign(source="bhav_nse_sme")[
                        ["date", "isin", "symbol", "series", *OHLC, "volume", "isin_inferred", "source"]
                    ].astype({"isin": str, "symbol": str, "series": str})
                    if isin in superseded:
                        sme_rows["superseded_by"] = sme_rows.date.map(superseded[isin])
                    parts.append(sme_rows)
            for path in inputs[isin]:
                part = read_daily(path)
                if not part["isin"].eq(isin).all() or not part.source.str.startswith("bhav").all():
                    raise ValueError(f"ISIN or archive source mismatch: {path}")
                if isin in superseded:
                    part["superseded_by"] = part.date.map(superseded[isin])
                parts.append(part)
            parts = [p for p in parts if len(p)]
            if not parts:
                rows.append(dict(isin=isin, rows=0, listing_check="no_candles", archive_fill="none",
                                 archive_rows_filled=0, archive_factor_segments=0, bse_gap_rows=0))
                continue
            daily, info = stitch(pd.concat(parts, ignore_index=True), cfg, dates.get(isin),
                                 archive_period=archive_period, session_calendar=calendar)
            info["pre_listing_kite_rows_dropped"] = dropped
            # NSE archive trades of this ISIN dated before the stitched switch (Kite lacks them), e.g.
            # SAYAJIHOTL traded on NSE in 2012-2015 but Kite's NSE history starts in 2026.
            own_series = series_by_isin.get(isin)
            info["nse_archive_rows_before_switch"] = (
                int((own_series.index < pd.Timestamp(info["switch_date"], tz=TZ)).sum())
                if own_series is not None and info.get("switch_date") else 0)
            daily.to_parquet(stage / f"{isin}.parquet", index=False)
            rows.append(info)
        if not rows:
            raise ValueError("No equity ISINs found in the master or archives")
        audit = pd.DataFrame(rows, columns=AUDIT_COLUMNS)
        with atomic_output(report) as staged_report:
            audit.to_csv(staged_report, index=False)
            for path in stage.glob("*.parquet"):
                path.replace(output / path.name)
            # Only retire files from a previous the exchange stitching manifest, after the replacement build succeeds.
            if report.exists():
                old = pd.read_csv(report, usecols=["isin", "rows"])
                live = set(audit.loc[audit.rows.gt(0), "isin"])
                for isin in set(old.loc[old.rows.gt(0), "isin"]) - live:
                    if SHARE_ISIN.fullmatch(isin):
                        (output / f"{isin}.parquet").unlink(missing_ok=True)
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--archive-dir", action="append", type=Path, default=[],
                        help="additional normalized daily archive, <ISIN>.parquet with dated source and symbol")
    parser.add_argument("--listing-file", action="append", type=Path, default=[],
                        help="official NSE equity/SME CSV or normalized isin,listing_date CSV")
    args = parser.parse_args(argv)
    audit = build(args.data, args.results, archives=args.archive_dir, listings=args.listing_file)
    for label, field in [("Pre-NSE", "pre_nse_years"), ("Pre-main SME", "pre_main_sme_years")]:
        years = audit[field].dropna()
        print(f"{label}: {len(years)} ISINs, {years.mean():.3f} mean years gained")
    print(f"{audit.rows.gt(0).sum()} files, {audit.rows.sum()} candles. Audit in {args.results}")


if __name__ == "__main__":
    main()
