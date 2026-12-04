"""Compare the January 2015 Kite NSE boundary with two dated local feeds."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RESEARCH_CUTOFF
from src.data.stitch import TZ

LEVEL_DATE = pd.Timestamp("2015-01-01", tz=TZ)


def level_candidate(bars):
    """Include the exact 20% boundary for audit, and identify venue switches."""
    i = bars.date.searchsorted(LEVEL_DATE)
    if not 0 < i < len(bars) or bars.date.iat[i] != LEVEL_DATE or bars.source.iat[i] != "kite_nse":
        return None
    previous, current = bars.close.iloc[i-1:i+1]
    if previous > 0 and current > 0 and abs(current / previous - 1) >= 0.20 - 1e-12:
        return i
    return None


def read_level_references(data: Path, bars, bse_symbol, window_days):
    """Pair the archive on the traded share class, including predecessor ISINs."""
    radius = pd.Timedelta(days=window_days)
    start = LEVEL_DATE - radius
    end = min(LEVEL_DATE + radius, bars.date.max(), pd.Timestamp(RESEARCH_CUTOFF, tz=TZ))
    filters = [("date", ">=", start), ("date", "<=", end)]
    window = bars[bars.date.between(start, end)]
    ids = window.identity_isin.fillna(window["isin"])
    keys = pd.DataFrame({"date": window.date, "isin": ids})
    archive = pd.read_parquet(data / "processed/nse_sessions.parquet",
                              columns=["date", "isin", "close", "volume"],
                              filters=filters + [("isin", "in", ids.unique().tolist())])
    # Conflicting quotes on one session cannot identify the reference close.
    archive = archive[~archive.duplicated(["date", "isin"], keep=False)]
    ref = keys.merge(archive, how="left", on=["date", "isin"]).set_index("date")
    ref = ref.rename(columns={"close": "archive_close", "volume": "archive_volume"})
    ref["bse_close"] = np.nan
    if pd.notna(bse_symbol):
        bse = data / "raw/day" / f"BSE_{bse_symbol}.parquet"
        if bse.is_file():
            quotes = pd.read_parquet(bse, columns=["date", "close", "volume"], filters=filters)
            ref["bse_close"] = quotes.set_index("date").loc[lambda x: x.volume.gt(0), "close"]
    return ref


def level_decision(bars, i, refs, cfg):
    """Return scale multipliers and auditable evidence, using only the supplied prefix."""
    evidence = dict(action="exclude_return", reason="", applied_factor=1., volume_multiplier=1.)
    if bars.source.iat[i-1] != "kite_nse" or bars.price_basis.iat[i-1] != bars.price_basis.iat[i]:
        evidence["reason"] = "source or price basis changed at the boundary"
        return evidence
    edge = np.isclose(abs(bars.close.iat[i] / bars.close.iat[i-1] - 1), .20, atol=1e-12, rtol=0)
    if edge:
        evidence.update(action="keep_return", reason="exactly 20%, outside the strict screen")
    if refs is None:
        if not edge:
            evidence["reason"] = "reference feeds unavailable"
        return evidence

    radius = pd.Timedelta(days=cfg["level_window_days"])
    # Stop at a change of source, price basis or dated share class on either side.
    ids = bars.identity_isin.fillna(bars["isin"])
    segment = (bars.source.ne(bars.source.shift()) | bars.price_basis.ne(bars.price_basis.shift())
               | ids.ne(ids.shift())).fillna(True).astype(bool).cumsum()
    mask = (bars.date.between(LEVEL_DATE-radius, LEVEL_DATE+radius) & segment.eq(segment.iat[i])
            & ~bars.bad_price & bars.volume.gt(0))
    pairs = bars.loc[mask, ["date", "close", "volume"]].set_index("date").join(refs)
    for col in ("archive_close", "archive_volume", "bse_close"):
        pairs = pairs[pairs[col].gt(0) & np.isfinite(pairs[col])]
    n = cfg["level_pairs"]
    sides = [pairs[pairs.index < LEVEL_DATE].tail(n), pairs[pairs.index >= LEVEL_DATE].head(n)]
    evidence.update(pre_pairs=len(sides[0]), post_pairs=len(sides[1]))
    if len(sides[0]) < n or len(sides[1]) < n or bars.date.iat[i-1] not in sides[0].index or LEVEL_DATE not in sides[1].index:
        if not edge:
            evidence["reason"] = "insufficient paired trades including both endpoints"
        return evidence

    stable = True
    for side, pairs in zip(("pre", "post"), sides):
        evidence[f"{side}_from"] = pairs.index.min()
        evidence[f"{side}_to"] = pairs.index.max()
        for label, native, reference, tolerance in (
                ("archive", "close", "archive_close", cfg["level_archive_tolerance"]),
                ("bse", "close", "bse_close", cfg["level_bse_tolerance"]),
                ("volume", "volume", "archive_volume", cfg["level_archive_tolerance"])):
            ratios = pairs[native] / pairs[reference]
            median = ratios.median()
            deviation = (ratios / median - 1).abs().max()
            evidence[f"{side}_{label}_ratio"] = median
            evidence[f"{side}_{label}_deviation"] = deviation
            stable &= deviation <= tolerance
    previous, current = sides[0].iloc[-1], sides[1].iloc[0]
    for col in ("archive_close", "bse_close"):
        evidence[f"{col}_return"] = current[col] / previous[col] - 1
    factor = evidence["post_archive_ratio"] / evidence["pre_archive_ratio"]
    bse_factor = evidence["post_bse_ratio"] / evidence["pre_bse_ratio"]
    volume_step = evidence["post_volume_ratio"] / evidence["pre_volume_ratio"]
    if edge:
        return evidence
    if not stable:
        evidence["reason"] = "unstable paired ratios"
    elif abs(factor - 1) <= cfg["level_bse_tolerance"] or abs(bse_factor / factor - 1) > cfg["level_bse_tolerance"]:
        evidence["reason"] = "reference feeds do not confirm the same level shift"
    elif abs(volume_step - 1) <= cfg["level_archive_tolerance"]:
        evidence.update(action="rescale", reason="price shift, archive volume basis continuous", applied_factor=factor)
    elif abs(volume_step * factor - 1) <= cfg["level_archive_tolerance"]:
        evidence.update(action="rescale", reason="reciprocal price and volume shifts",
                        applied_factor=factor, volume_multiplier=1 / factor)
    else:
        evidence["reason"] = "unresolved archive volume basis"
    return evidence
