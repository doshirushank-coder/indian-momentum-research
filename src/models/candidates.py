"""Build the candidate build stock-days from the local the liquidity universe, the adjusted prices, the size groups, the core indicators and the pivot levels snapshots.

Run with python -m src.models.candidates [--workers N].
"""
from __future__ import annotations

import argparse
import tomllib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.config import ML_STUDY_CUTOFF, research_only
from src.features import channel
from src.features.channel_batch import lower_lines

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
OUTPUT = DATA / "ml/candidates.parquet"
REPORT = ROOT / "results/ml/candidates_report.md"
ZONE = "Asia/Kolkata"
PIVOT = ["pivot_in_forecast_window", "pp_m_P", "ppf_m_P"]
AVERAGES = [*channel.RIDERS, "ema_100"]


def study_settings():
    with (ROOT / "config/ml_study.toml").open("rb") as handle:
        return tomllib.load(handle)


def stage_two(frame, cfg):
    sma = frame[f"sma_{cfg['sma']}"]
    return (frame.close.gt(sma) & sma.gt(sma.shift(cfg["rising_bars"]))
            & frame[f"ema_{cfg['ema']}"].gt(sma)
            & frame.distance_52w_high.le(cfg["max_from_52w_high"]))


def support_flags(close, levels, band):
    """Inclusive band, relative to each positive support. Keep every match."""
    return levels.gt(0) & levels.le(close, axis=0) & levels.mul(1 + band).ge(close, axis=0)


def stock_candidates(frame, days, sessions, study, tuned, isin, cutoff=ML_STUDY_CUTOFF):
    """One stock. Rolling features use the full pre-signal history, including nonmembers."""
    d = research_only(frame, cutoff=cutoff).sort_values("date", ignore_index=True)
    session = sessions.get_indexer(d.date)
    if d.date.duplicated().any():
        raise ValueError(f"Duplicate price date for {isin}")
    # A fill requires a genuine opening price on the immediately following market session.
    entry = d.open.where(~d.bad_price & d.open.gt(0) & np.isfinite(d.open)).shift(-1)
    next_session = pd.Series(session).shift(-1).eq(session + 1)
    start = pd.Timestamp(study["validation"]["blocks"][0], tz=ZONE)
    gate = (stage_two(d, study["stage2"]) & d.date.ge(start) & d.date.isin(days)
            & ~d.bad_price & (session >= 0) & next_session & entry.notna())
    ends = np.flatnonzero(gate)
    if not len(ends):
        return pd.DataFrame()
    hi, lo, cl, atr = (d[name].to_numpy(float) for name in ["high", "low", "close", "atr_14"])
    levels = d.loc[gate, channel.RIDERS].copy()
    levels["pivot_P"] = d.pp_m_P.where(~d.pivot_in_forecast_window.fillna(False), d.ppf_m_P)
    levels["channel_lower"] = lower_lines(hi, lo, cl, atr, ends, tuned)

    averages = {name: d[name].to_numpy(float) for name in AVERAGES}
    names = []
    rider_level = np.full(len(ends), np.nan)
    for j, end in enumerate(ends):
        # k earlier bars establish the first possible swing inside the rider window.
        span = slice(max(0, end + 1 - tuned["rider_window"] - tuned["swing_bars"]), end + 1)
        name = channel.rider(lo[span], cl[span], {k: v[span] for k, v in averages.items()},
                             averages["ema_50"][span], tuned)
        names.append(name)
        if name is not None:
            rider_level[j] = averages[name][end]
    levels["rider"] = rider_level
    cfg = study["candidates"]
    levels = levels[cfg["supports"]]
    flags = support_flags(d.close.loc[gate], levels, cfg["support_band"])
    qualified = flags.any(axis=1)
    if not qualified.any():
        return pd.DataFrame()
    out = d.loc[flags.index[qualified], ["date", "close"]].copy()
    out["isin"] = isin
    out["entry_date"] = d.date.shift(-1)
    out["entry_open"] = entry
    out["rider_name"] = pd.Series(names, index=ends, dtype="string")
    out = out.join(levels).join(flags.add_prefix("near_"))
    first = np.r_[True, np.diff(session[out.index]) > 5][:len(out)]
    out["episode_first"] = first
    out["episode_id"] = isin + "-" + out.date.where(first).ffill().dt.strftime("%Y%m%d")
    return out.reset_index(drop=True)


def _read(path, columns, cutoff, **kwargs):
    return pd.read_parquet(path, columns=columns,
                           filters=[("date", "<=", pd.Timestamp(cutoff, tz=ZONE))], **kwargs)


def _stock_job(job, *, sessions, study, tuned):
    isin, days = job
    s = study["stage2"]
    core = list(dict.fromkeys([*AVERAGES, f"sma_{s['sma']}", f"ema_{s['ema']}", "atr_14", "distance_52w_high"]))
    name = f"{isin}.parquet"
    bars = _read(channel.ADJUSTED / name, ["date", "open", "high", "low", "close", "bad_price"], ML_STUDY_CUTOFF)
    for path, cols in ((channel.CORE / name, core), (DATA / "features/pivots" / name, PIVOT)):
        features = _read(path, ["date", *cols], ML_STUDY_CUTOFF)
        bars = bars.merge(features, on="date", how="left", validate="one_to_one")
    return stock_candidates(bars, days, sessions, study, tuned, isin)


def size_groups(rows, periods):
    """the size groups closed effective intervals on the signal date. Retain unclassified rows."""
    sizes = periods.rename(columns={"group": "size_group"}).copy()
    for col in ("effective_from", "effective_to"):
        sizes[col] = pd.to_datetime(sizes[col]).dt.tz_localize(ZONE).astype(rows.date.dtype)
    out = pd.merge_asof(rows.sort_values("date"), sizes.sort_values("effective_from"), by="isin",
                        left_on="date", right_on="effective_from", direction="backward")
    out["size_group"] = out.size_group.where(out.date <= out.effective_to).fillna("unknown")
    return out.drop(columns=["effective_from", "effective_to"]).sort_values(["date", "isin"], ignore_index=True)


def _report(rows, study):
    supports = study["candidates"]["supports"]
    cfg = study["stage2"]
    band = study["candidates"]["support_band"]
    lines = ["# the candidate build stock-days", "",
             f"From {study['validation']['blocks'][0]} through the study cutoff of {ML_STUDY_CUTOFF}, "
             f"{len(rows):,} stock-days qualified across {rows['isin'].nunique():,} ISINs and "
             f"{rows.episode_first.sum():,} episodes. The last signal was {rows.date.max().date()} "
             f"and the last entry was {rows.entry_date.max().date()}.", "",
             f"the liquidity universe members qualify at the close when their band is outside the excluded "
             f"{study['fixed']['exclude_bands']}% bands (unknown bands retained), their close and EMA{cfg['ema']} "
             f"both exceed SMA{cfg['sma']}, the SMA is above its level {cfg['rising_bars']} stock bars earlier, "
             f"and the close is within {cfg['max_from_52w_high']:.0%} of the core indicators trailing 52-week highest close.", "",
             f"Each close must lie between a support and {1+band:.2f} times that support, inclusive. "
             "Channel and rider use the channel fit. Monthly P uses the pivot levels' developing level during its forecast "
             "window and the confirmed level otherwise. Prices are the adjusted prices. Entry requires an observed, valid "
             "open on the next the liquidity universe market date. Session distances above five begin a new episode within an ISIN. "
             "Size is the size groups effective on the signal date.", ""]
    def table(title, label, counts):
        lines.extend([f"## {title}", "", f"| {label} | Stock-days |", "| --- | ---: |"])
        lines.extend(f"| {key} | {n:,} |" for key, n in counts.items())
        lines.append("")
    table("Signal year", "Year", rows.groupby(rows.date.dt.year).size())
    table("Qualifying supports", "Support", {s: rows["near_" + s].sum() for s in supports})
    lines.extend(["A stock-day contributes to every support it qualifies against.", ""])
    table("Size on signal day", "Size group", rows.size_group.value_counts().sort_index())
    return "\n".join(lines)


def build(workers):
    study = study_settings()
    tuned = channel.settings(section="channel_tuned")
    filters = [("date", ">=", pd.Timestamp(study["validation"]["blocks"][0], tz=ZONE)),
               ("date", "<=", pd.Timestamp(ML_STUDY_CUTOFF, tz=ZONE))]
    path = DATA / "universe.parquet"
    sessions = pd.DatetimeIndex(pd.read_parquet(path, columns=["date"], filters=filters).date.unique()).sort_values()
    universe = pd.read_parquet(path, columns=["date", "isin", "band"], filters=filters + [("in_universe", "==", True)])
    universe = universe[~universe.band.isin(study["fixed"]["exclude_bands"])]
    jobs = [(isin, pd.DatetimeIndex(group.date)) for isin, group in universe.groupby("isin")]
    del universe
    work = partial(_stock_job, sessions=sessions, study=study, tuned=tuned)
    frames = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for count, result in enumerate(pool.map(work, jobs, chunksize=2), 1):
            if not result.empty:
                frames.append(result)
            if count % 200 == 0:
                print(f"{count}/{len(jobs)} stocks", flush=True)
    rows = pd.concat(frames, ignore_index=True)
    sizes = pd.read_parquet(DATA / "features/size_groups.parquet", columns=["isin", "effective_from", "effective_to", "group"],
                            filters=[("effective_from", "<=", ML_STUDY_CUTOFF)])
    rows = size_groups(rows, sizes)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as staging:
        parquet = Path(staging) / OUTPUT.name
        rows.to_parquet(parquet, index=False)
        parquet.replace(OUTPUT)
    REPORT.write_text(_report(rows, study))
    print(f"{len(rows):,} stock-days written", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    build(parser.parse_args().workers)
