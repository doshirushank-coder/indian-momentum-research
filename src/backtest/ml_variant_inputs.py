"""The portfolio-rules study inputs using the frozen the candidate build/the label grid/the factor table algorithms and separate outputs."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType

import numpy as np
import pandas as pd

from src.backtest.ml_portfolio import DATA, FixedRules, ML_STUDY_CUTOFF, local_day, read_days
from src.models import candidates as cand_mod, factors as factor_mod, labels as label_mod

KEY = label_mod.KEY
RISK = "next_avg__risk_pct"
REWARD = "R3__reward_pct"
PAIR_FIELDS = [RISK, REWARD, *["next_avg__R3__" + suffix for suffix in
                                ("outcome", "hit", "exit_reason", "sessions", "r")]]


def study_rows(path, start, end, stocks=(), columns=None):
    filters = [("date", ">=", start), ("date", "<=", end)]
    if stocks:
        filters.append(("isin", "in", list(stocks)))
    if end > local_day(ML_STUDY_CUTOFF):
        raise ValueError("End exceeds ML study cutoff")
    return pd.read_parquet(path, filters=filters, columns=columns)


def _with_dependencies(fn, **changes):
    """Bind the candidate build gate callbacks locally without mutating its module (including in workers)."""
    bound = FunctionType(fn.__code__, {**fn.__globals__, **changes}, fn.__name__,
                         fn.__defaults__, fn.__closure__)
    bound.__kwdefaults__ = fn.__kwdefaults__
    return bound


def _all_stage_days(frame, cfg):
    return pd.Series(True, index=frame.index)


def _all_support_days(close, levels, band):
    """Band off: every positive support at or below the close counts, at any distance (the factor table needs one to exist)."""
    return levels.gt(0) & levels.le(close, axis=0)


def candidate_builder(*, stage_two=True, support_band=True):
    callbacks = {}
    if not stage_two:
        callbacks["stage_two"] = _all_stage_days
    if not support_band:
        callbacks["support_flags"] = _all_support_days
    return _with_dependencies(cand_mod.stock_candidates, **callbacks) if callbacks else cand_mod.stock_candidates


def stock_candidates(frame, days, sessions, study, tuned, isin, cutoff=ML_STUDY_CUTOFF, *,
                     stage_two=True, support_band=True):
    builder = candidate_builder(stage_two=stage_two, support_band=support_band)
    rows = builder(frame, days, sessions, study, tuned, isin, cutoff)
    if not support_band and not rows.empty:
        # the factor table still receives the actual 3% proximity of every individual support.
        flags = cand_mod.support_flags(rows.close, rows[factor_mod.SUPPORTS], study["candidates"]["support_band"])
        rows[factor_mod.NEAR] = flags.to_numpy()
    return rows


def candidate_job(job, *, sessions, variant):
    builder = partial(stock_candidates, stage_two=variant != "a", support_band=variant != "b")
    loader = _with_dependencies(cand_mod._stock_job, stock_candidates=builder)
    return loader(job, sessions=sessions, study=cand_mod.study_settings(),
                  tuned=cand_mod.channel.settings(section="channel_tuned"))


def eligible_members(members, study):
    return members.loc[~members.band.isin(study["fixed"]["exclude_bands"])]


def build_candidates(variant, start, end, stocks, workers):
    if variant not in ("a", "b"):
        return study_rows(cand_mod.OUTPUT, start, end, stocks)
    # the candidate build uses the liquidity universe dates for next-session entries, including exceptional trading Saturdays.
    dates = read_days(DATA / "universe.parquet", [], None, local_day(ML_STUDY_CUTOFF)).date
    sessions = pd.DatetimeIndex(dates.unique()).sort_values()
    extra = [("in_universe", "==", True)]
    if stocks:
        extra.append(("isin", "in", list(stocks)))
    members = read_days(DATA / "universe.parquet", ["isin", "band"], start, end, extra)
    members = eligible_members(members, cand_mod.study_settings())
    jobs = [(isin, pd.DatetimeIndex(group.date)) for isin, group in members.groupby("isin")]
    worker = partial(candidate_job, sessions=sessions, variant=variant)
    if workers == 1:
        frames = list(map(worker, jobs))
    else:
        with ProcessPoolExecutor(workers) as pool:
            frames = list(pool.map(worker, jobs, chunksize=4))
    frames = [frame for frame in frames if frame is not None and not frame.empty]
    if not frames:
        return study_rows(cand_mod.OUTPUT, start, end, stocks).iloc[:0]
    rows = pd.concat(frames, ignore_index=True)
    periods = pd.read_parquet(DATA / "features/size_groups.parquet",
                             filters=[("effective_from", "<=", end.date())])
    return cand_mod.size_groups(rows, periods)[[*rows.columns, "size_group"]].sort_values(KEY).reset_index(drop=True)


def label_settings(study, rules):
    cfg = deepcopy(study)
    if not rules.max_loss:
        # All admitted trade prices are positive, so a floor of zero cannot trigger.
        cfg["fixed"]["max_loss"] = 1.0
    if not rules.min_reward_risk:
        cfg["fixed"]["min_reward_risk"] = -np.inf
    return cfg


def stock_labels(candidates, bars, sessions, study, rules=FixedRules(), **kwargs):
    return label_mod.stock_labels(candidates, bars, sessions, label_settings(study, rules), **kwargs)


def missing_rows(rows, existing):
    keys = pd.MultiIndex.from_frame(existing[KEY])
    if keys.has_duplicates or rows.duplicated(KEY).any():
        raise ValueError("Duplicate stock-day")
    return rows.loc[~pd.MultiIndex.from_frame(rows[KEY]).isin(keys)]


def build_labels(rows, variant, rules, start, end, stocks, sessions):
    original = study_rows(label_mod.OUTPUT, start, end, stocks, [*KEY, *PAIR_FIELDS])
    if variant in ("c", "d"):
        original = original.iloc[:0]
    original = rows[KEY].merge(original, validate="1:1")
    missing = missing_rows(rows, original)
    parts = [original]
    study = cand_mod.study_settings()
    study["labels"].update(stops_atr=[], targets_atr=[], targets_pivot=["R3"])
    for isin, group in missing.groupby("isin"):
        bars = label_mod._stock_inputs(isin, group.date.min(), study)
        table = stock_labels(group[label_mod.INPUT], bars, sessions, study, rules)
        parts.append(table.select([*KEY, *PAIR_FIELDS]).to_pandas())
    return pd.concat(parts, ignore_index=True)


def build_factors(rows, start, end, stocks, workers, directory):
    original = study_rows(factor_mod.OUTPUT, start, end, stocks)
    original = rows[KEY].merge(original, validate="1:1")
    missing = missing_rows(rows, original)
    if missing.empty:
        return original
    with TemporaryDirectory(dir=directory) as tmp:
        root = Path(tmp)
        stock, pattern, market = [root / step for step in ("stock", "pattern", "market")]
        for path in (stock, pattern, market):
            path.mkdir()
        signals = missing[factor_mod.SIGNAL_INPUTS]
        factor_mod.stock_step(signals, workers, stock)
        factor_mod.pattern_step(signals[KEY], workers, pattern)
        # the factor table ranks against all traded equities and uses the entire the liquidity universe breadth denominator,
        # even when only a few stocks have requested output rows.
        fresh = factor_mod.join_exact(factor_mod.read_parts(stock), factor_mod.market_step(signals, market))
        fresh = factor_mod.join_exact(fresh, factor_mod.read_parts(pattern))
    if set(fresh.columns) != set(original.columns):
        raise ValueError("New factor columns differ from frozen the factor table")
    fresh = fresh.astype(original.dtypes.to_dict())
    return pd.concat([original, fresh[original.columns]], ignore_index=True)
