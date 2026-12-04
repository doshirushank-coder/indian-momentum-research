"""The factor table close-time factors. Build with python -m src.models.factors [--patterns-only] [--workers N]."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.config import ML_STUDY_CUTOFF
from src.data._storage import atomic_output
from src.features import channel, patterns, volume
from src.features.channel_batch import channel_fits
from src.features.size_groups import SIZE_INDEX
from src.models.candidates import DATA, ROOT, ZONE, stage_two, study_settings

KEY = ["isin", "date"]
FEAT = DATA / "features"
OUTPUT = DATA / "ml/factors.parquet"
REPORT = ROOT / "results/ml/factors_report.md"
CANDIDATES = DATA / "ml/candidates.parquet"


def read(path, columns, end=ML_STUDY_CUTOFF, filters=()):
    upper = min(pd.Timestamp(end).date(), ML_STUDY_CUTOFF)
    return pd.read_parquet(path, columns=columns, filters=[
        ("date", "<=", pd.Timestamp(upper, tz=ZONE)), *filters])


def load_bars(isin, end):
    columns = ["date", "open", "high", "low", "close", "volume", "volume_warmup", "bad_price"]
    bars = read(channel.ADJUSTED / f"{isin}.parquet", columns, end).sort_values("date", ignore_index=True)
    if bars.date.duplicated().any():
        raise ValueError(f"Duplicate adjusted bar for {isin}")
    return bars


def recent_observation(event, sessions, prior):
    """Location of the latest true observation no more than prior market sessions ago."""
    latest = np.maximum.accumulate(np.where(event, np.arange(len(event)), -1))
    return np.where((latest >= 0) & (sessions - sessions[latest.clip(min=0)] <= prior), latest, -1)


def fake_breakouts(bars, det, sessions, cfg, eligible):
    """Date the failure evidence becomes observable. Flag volume excludes the pole and includes today."""
    prior_high = bars.high.to_numpy()[det.flag_top_idx.shift(fill_value=-1).clip(lower=0)]
    crossed = ((det.flag.shift(fill_value=False) & bars.close.gt(prior_high))
               | (bars.close.shift().le(det.res_level.shift()) & bars.close.gt(det.res_level.shift()))
               | bars.close.gt((det.dres_line_t + det.dres_slope).shift()))
    breakout = ((crossed & eligible.shift(fill_value=False) & eligible)
                | det.base_event | det.double_bottom_event | det.inverse_hs_event)
    previous = np.maximum.accumulate(np.where(breakout, sessions, -1000000))
    age = sessions - np.r_[-1000000, previous[:-1]]
    known = det.rvol.notna() & bars.volume.gt(0) & ~bars.volume_warmup & ~bars.bad_price
    red = bars.close.lt(bars.close.shift()) & det.rvol.ge(cfg["heavy_red_rvol"])
    after = (red & (age >= 1) & (age <= cfg["fake_breakout_sessions"])).astype("boolean").where(known)
    start = det.flag_top_idx.to_numpy() + 1
    end = np.arange(len(bars)) + 1

    def inside(condition):
        counts = np.r_[0, np.cumsum(condition.to_numpy(int))]
        return counts[end] - counts[start]

    heavy = inside(red & known) > 0
    flag_red = pd.Series(heavy, dtype="boolean").where(det.flag & (heavy | (inside(~known) == 0)))
    return after, flag_red


PATTERN_GROUPS = {
    "base_active": ["base_uptrend", "base_strong_red"],
    "base_breakout": ["base_breakout_rvol", "base_breakout_rvol_ok", "base_strong_red_prev"],
    "flag_active": ["pole_flag_ratio", "pole_bars", "pole_gain", "flag_retrace", "flag_double_bottom",
                    "flag_heavy_red"],
    "double_bottom_active": ["db_bars", "db_uptrend", "db_near_top", "db_weekly", "db_heavy_red",
                             "db_min_leg_atr", "db_peak_vs_close", "db_tilt_atr", "db_align_atr"],
    "inverse_hs_active": ["ihs_span", "ihs_head_depth", "ihs_neck_vs_close", "ihs_grade",
                          "ihs_min_leg_atr", "ihs_weekly"],
    "resistance_active": ["res_touches", "res_level_vs_close"],
    "falling_resistance_active": ["dres_touches", "dres_line_vs_close", "dres_slope_pct"],
}
PATTERN_VOLUME = ["base_strong_red", "base_breakout_rvol", "base_breakout_rvol_ok",
                  "base_strong_red_prev", "db_heavy_red", "flag_heavy_red", "fake_breakout_red"]


def pattern_factors(bars, calendar, study):
    """Rerunnable the pattern detectors step. Carry the latest detection as a unit, including its missing values."""
    det = patterns.detect(bars, study["patterns"])
    cfg = study["factors"]
    sessions = calendar.searchsorted(bars.date, side="right")
    close = bars.close
    good_vol = bars.volume.gt(0) & ~bars.volume_warmup & ~bars.bad_price
    usable = good_vol & det.rvol.notna()
    det["base_uptrend"] = det.uptrend
    starts = bars.date.searchsorted(det.base_start.fillna(bars.date.iloc[0]))
    unknown = np.r_[0, (~usable).cumsum()]
    det["base_strong_red"] = det.base_strong_red.where(unknown[1:] == unknown[starts])
    det["base_strong_red_prev"] = det.base_strong_red.shift()
    det["base_breakout_rvol"] = det.rvol.where(usable)
    det["base_breakout_rvol_ok"] = det.base_breakout_rvol_ok.where(usable)
    unknown_volume = np.r_[0, (~good_vol).cumsum()]
    det["db_heavy_red"] = det.db_heavy_red.where(
        unknown_volume[1:] == unknown_volume[(det.db_low1_idx - 20).clip(lower=0)])
    det["db_peak_vs_close"] = det.db_peak / close
    det["ihs_span"] = det.ihs_rs_idx - det.ihs_ls_idx
    low = bars.low.to_numpy()
    shoulders = np.minimum(low[det.ihs_ls_idx.clip(lower=0)], low[det.ihs_rs_idx.clip(lower=0)])
    det["ihs_head_depth"] = 1 - low[det.ihs_head_idx.clip(lower=0)] / np.where(shoulders > 0, shoulders, np.nan)
    det["ihs_neck_vs_close"] = det.ihs_neck_t / close
    det["res_level_vs_close"] = det.res_level / close
    det["dres_line_vs_close"] = det.dres_line_t / close
    det["dres_slope_pct"] = 100 * det.dres_slope / close
    eligible = det.atr_pct_50.ge(study["patterns"]["min_atr_pct"])
    after, det["flag_heavy_red"] = fake_breakouts(bars, det, sessions, cfg, eligible)
    events = [det.in_base & eligible, det.base_event, det.flag & eligible, det.double_bottom_event,
              det.inverse_hs_event, det.res_level.notna() & eligible, det.dres_line_t.notna() & eligible]
    out = pd.DataFrame({"date": bars.date, "atr_pct_50": 100 * det.atr_pct_50,
                        "efficiency_60": det.efficiency_60})
    for name in ("flag_event", "resistance_event", "falling_resistance_event"):
        out[name] = recent_observation(det[name], sessions, cfg["pattern_lookback_sessions"]) >= 0
    for (name, strengths), event in zip(PATTERN_GROUPS.items(), events, strict=True):
        ix = recent_observation(event, sessions, cfg["pattern_lookback_sessions"])
        out[name] = ix >= 0
        for col in strengths:
            values = det[col].to_numpy(dtype=float, na_value=np.nan)
            out[col] = np.where(ix >= 0, values[ix.clip(min=0)], np.nan)
    out["fake_breakout_red"] = after
    recent_red = recent_observation(after.fillna(False), sessions, cfg["pattern_lookback_sessions"]) >= 0
    recent_unknown = recent_observation(after.isna(), sessions, cfg["pattern_lookback_sessions"]) >= 0
    out["fake_breakout_red_recent"] = pd.Series(recent_red, dtype="boolean").where(
        good_vol & (recent_red | ~recent_unknown))
    out.loc[~good_vol, PATTERN_VOLUME] = np.nan
    return out


def pattern_job(job, *, calendar, study, directory):
    isin, dates = job
    bars = load_bars(isin, dates.max())
    result = pattern_factors(bars, calendar, study).set_index("date").loc[dates]
    result.assign(isin=isin).reset_index().to_parquet(directory / f"{isin}.parquet", index=False)


def run_jobs(fn, jobs, workers):
    if workers == 1:
        for job in jobs:
            fn(job)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(fn, jobs, chunksize=4), 1):
            if i % 250 == 0:
                print(f"{i}/{len(jobs)} instruments", flush=True)


def pattern_step(keys, workers, directory):
    calendar = pd.DatetimeIndex(read(DATA / "universe.parquet", ["date"]).date.unique()).sort_values()
    study = study_settings()
    jobs = [(isin, pd.DatetimeIndex(g.date)) for isin, g in keys.groupby("isin", sort=False)]
    run_jobs(partial(pattern_job, study=study, calendar=calendar, directory=directory), jobs, workers)


CORE = ["ma_stack_separate", "bars_since_wma_ema_cross", "distance_52w_high", "extension_atr",
        "atr_pct", "avg_traded_value"]
VOL = ["up_down_volume_ratio", "pp_signal", "relative_volume", "dry_up_red_day", "dry_up_in_base",
       "strong_red_day", "strong_red_in_base", "strong_red_last_20", "strong_red_last_40",
       "volume_high_year", "volume_high_ever", "shakeout_day", "fake_breakout_day"]
PIVOTS = ["pivot_expansion", "pivot_contraction", "pivot_mixed", "entry_pivot_contraction_streak"]
SUPPORTS = ["channel_lower", "rider", "pivot_P", "ema_21", "wma_50", "ema_50"]
NEAR = ["near_" + s for s in SUPPORTS]
SIGNAL_INPUTS = [*KEY, "size_group", "rider_name", *SUPPORTS, *NEAR]
RS = ["rs_rating", "rs_new_high", "rs_new_high_before_price"]


def base_shape(bars, cfg):
    starts = volume.base_start(bars, cfg.base_lookback, cfg.base_min_bars, cfg.base_max_depth)
    valid = starts.notna().to_numpy()
    pos = np.flatnonzero(valid)
    start = bars.date.searchsorted(starts[valid])
    close = bars.close.to_numpy(float)
    top = bars.high.to_numpy(float)[start]
    out = np.full((len(bars), 3), np.nan)
    for t, s, h in zip(pos, start, top, strict=True):
        values = close[s:t + 1]
        if h > 0 and values.min() > 0:
            out[t] = (len(values), 100 * (1 - values.min() / h), 100 * (values.max() / values.min() - 1))
    return pd.DataFrame(out, columns=["base_length", "base_depth_pct", "base_tightness_pct"], index=bars.index)


def rider_touches(frame, ends, names, cfg):
    """Count the channel fit qualifying confirmed swing lows for the selected rider, including its reset rule."""
    t = np.arange(len(frame))
    last_break = np.maximum.accumulate(np.where(frame.close < frame.ema_50, t, -1))
    start = np.maximum(last_break + 1, t - cfg["rider_window"] + 1).clip(min=0)
    k = cfg["swing_bars"]
    swings = patterns.swing_points(frame.low.to_numpy(), k, low=True)
    counts = np.full(len(ends), np.nan)
    for name in [*channel.RIDERS, "ema_100"]:
        mask = names.eq(name).fillna(False).to_numpy(bool)
        gap = (frame.low - frame[name]) / frame[name]
        cum = np.r_[0, (swings & gap.between(-cfg["touch_below"], cfg["touch_above"])).cumsum()]
        i = ends[mask]
        counts[mask] = cum[np.maximum(start[i], i - k + 1)] - cum[start[i]]
    return counts


def stock_factors(frame, rows, study, tuned, base_cfg):
    """Single ISIN, ordered complete bar history and the candidate build signal-close fields."""
    ends = pd.Index(frame.date).get_indexer(rows.date)
    if (ends < 0).any():
        raise ValueError("Candidate has no adjusted signal bar")
    d = frame.iloc[ends].reset_index(drop=True)
    out = rows[[*KEY, "size_group", "rider_name", *NEAR]].reset_index(drop=True).copy()
    out[CORE + VOL + PIVOTS] = d[CORE + VOL + PIVOTS]
    out["atr_pct"] *= 100
    out["distance_52w_high"] *= 100
    out["stage_2"] = stage_two(frame, study["stage2"]).iloc[ends].to_numpy()
    out["wma50_above_ema50"] = (d.wma_50 > d.ema_50).where(d.wma_50.notna() & d.ema_50.notna())
    out["close_vs_ema50_pct"] = 100 * (d.close / d.ema_50 - 1)
    drop = frame.close.shift() - frame.close
    strong = (drop.gt(frame.atr_14) & drop.gt(0) & frame.relative_volume.ge(study["patterns"]["strong_red_rvol"]))
    known = (frame.relative_volume.notna() & drop.notna() & frame.atr_14.notna()
             & ~frame.bad_price & ~frame.bad_price.shift(fill_value=True))
    out["strong_red_atr"] = strong.astype("boolean").where(known).iloc[ends].array
    out["rider_touches"] = rider_touches(frame, ends, out.rider_name, tuned)

    levels = rows[SUPPORTS].reset_index(drop=True)
    nearest = levels.where(levels.le(d.close, axis=0) & levels.gt(0))
    support = nearest.max(axis=1)
    if support.isna().any():
        raise ValueError("Candidate has no support at or below close")
    out["nearest_support"] = nearest.idxmax(axis=1)
    out["support_distance_pct"] = 100 * (d.close / support - 1)
    out["support_distance_atr"] = (d.close - support) / d.atr_14.where(d.atr_14 > 0)

    valid = levels.channel_lower.notna()
    out["channel_valid"] = valid
    arrays = [frame[c].to_numpy(float) for c in ("high", "low", "close", "atr_14")]
    fit = pd.DataFrame(channel_fits(*arrays, ends[valid], tuned), index=out.index[valid])
    if not np.allclose(fit.lower, levels.loc[valid, "channel_lower"], rtol=1e-9, atol=1e-10):
        raise ValueError("Tuned fit no longer matches the candidate build lower line")
    width = fit.upper - fit.lower
    out["channel_scale"] = fit.scale
    out["channel_travel"] = fit.travel
    out["channel_position"] = (d.close - fit.lower) / width
    out["channel_width_atr"] = width / d.atr_14.where(d.atr_14 > 0)
    slope = fit.slope / d.close.loc[valid]
    log = fit.scale.eq("log")
    slope.loc[log] = np.expm1(fit.slope[log])
    out["channel_slope_pct"] = 100 * slope
    for level in ("P", "R1", "R2", "R3"):
        price = d["pp_m_" + level].where(~d.pivot_in_forecast_window.fillna(False), d["ppf_m_" + level])
        if level == "R3":
            out["distance_to_R3_pct"] = 100 * (price / d.close - 1)
        else:
            out[f"close_vs_{level}_pct"] = 100 * (d.close / price.where(price > 0) - 1)
    shape = base_shape(frame, base_cfg).iloc[ends].reset_index(drop=True)
    return pd.concat([out, shape], axis=1)


def stock_job(job, *, directory, study, tuned, base_cfg):
    isin, rows = job
    end = rows.date.max()
    bars = load_bars(isin, end).set_index("date")
    levels = [prefix + level for prefix in ("pp_m_", "ppf_m_") for level in ("P", "R1", "R2", "R3")]
    inputs = [("core/day", [*CORE, *channel.RIDERS, "ema_100", "sma_200", "atr_14"]),
              ("volume/day", VOL), ("pivots", [*PIVOTS, "pivot_in_forecast_window", *levels])]
    for folder, cols in inputs:
        part = read(FEAT / folder / f"{isin}.parquet", ["date", *cols], end)
        bars = bars.join(part.set_index("date"), validate="one_to_one")
    result = stock_factors(bars.reset_index(), rows, study, tuned, base_cfg)
    result.to_parquet(directory / f"{isin}.parquet", index=False)


def stock_step(rows, workers, directory):
    jobs = list(rows.groupby("isin", sort=False))
    fn = partial(stock_job, directory=directory, study=study_settings(),
                 tuned=channel.settings(section="channel_tuned"), base_cfg=volume.load_settings())
    run_jobs(fn, jobs, workers)


def return_inputs(bars):
    """Unranked close-to-close returns for every traded stock, before selecting the liquidity universe members."""
    close = bars.close.where(~bars.bad_price & bars.close.gt(0))
    values = pd.DataFrame({"date": bars.date, "isin": bars["isin"]})
    for months, n in ((1, 21), (3, 63)):
        values[f"return_{months}m"] = close / close.shift(n) - 1
    return values.loc[bars.volume.gt(0) & close.notna()]


def return_ranks(frame):
    """the RS rating 1..99 percentile convention, with equal returns receiving the highest tied rank."""
    out = frame[KEY].copy()
    for n in (1, 3):
        grouped = frame.groupby("date")[f"return_{n}m"]
        rank, count = grouped.rank(method="max"), grouped.transform("count")
        score = (100 * (rank - 1) // (count - 1).where(count > 1)).clip(1, 99)
        out[f"rs_rank_{n}m"] = score.mask(count.eq(1) & rank.notna(), 99)
    return out


def breadth(membership, observations, sectors, threshold):
    """Denominator is all the liquidity universe members of each group. An entirely unobserved group yields null."""
    members = membership.loc[membership.in_universe, KEY].merge(
        observations, on=KEY, how="left", validate="one_to_one")
    members["industry"] = members["isin"].map(sectors)
    above = members.close.gt(members.ema_50).where(members.close.notna() & members.ema_50.notna())
    high_rs = members.rs_rating.gt(threshold).where(members.rs_rating.notna())
    out = members[KEY].copy()
    for col, values, groups in [
        ("breadth_above_ema50_pct", above, ["date"]),
        ("breadth_rs_high_pct", members.rs_new_high, ["date"]),
        ("sector_rs_above_80_pct", high_rs, ["date", "industry"]),
    ]:
        observed = values.astype(float).groupby([members[g] for g in groups], observed=True)
        out[col] = 100 * observed.transform("sum", min_count=1) / observed.transform("size")
    return out


def index_factors(rows, sectors, indices):
    """Direct the index momentum sector and size readings. An index with insufficient history yields null."""
    out = rows[KEY].copy()
    out["industry"] = rows["isin"].map(sectors.industry)
    usable = indices.loc[indices.ema_50.notna()].set_index(["index", "date"])
    for group, names in [("sector", rows["isin"].map(sectors.sector_index)),
                         ("size", rows.size_group.map(SIZE_INDEX))]:
        idx = pd.MultiIndex.from_arrays([names, rows.date])
        for col in ("in_momentum", "above_50ema"):
            out[f"{group}_{col}"] = usable[col].reindex(idx).array
    return out


def market_step(rows, directory):
    """Stage small per-year inputs so ranking all traded equities has bounded peak memory."""
    sectors = pd.read_csv(FEAT / "sectors.csv").set_index("isin", verify_integrity=True)
    members = read(DATA / "universe.parquet", [*KEY, "in_universe"], filters=[("in_universe", "==", True)])
    member_ids = set(members["isin"])
    study = study_settings()
    indices = read(FEAT / "index_momentum.parquet", ["date", "index", "ema_50", "in_momentum", "above_50ema"])
    paths = sorted(channel.ADJUSTED.glob("*.parquet"))
    start = rows.date.min()
    for batch, offset in enumerate(range(0, len(paths), 128)):
        files = paths[offset:offset + 128]
        returns, prices = [], []
        for path in files:
            cols = [*KEY, "close", "volume", "bad_price"]
            bars = read(path, cols).sort_values("date", ignore_index=True)
            if bars.empty or bars.date.iloc[-1] < start:
                continue
            r = return_inputs(bars)
            returns.append(r.loc[r.date >= start])
            if path.stem in member_ids:
                core = read(channel.CORE / path.name, ["date", "ema_50"])
                good = bars.loc[bars.date.ge(start) & ~bars.bad_price, [*KEY, "close"]]
                prices.append(good.merge(core, on="date", how="left", validate="one_to_one"))
        for name, parts in (("rank", returns), ("price", prices)):
            if parts:
                block = pd.concat(parts, ignore_index=True)
                for year, g in block.groupby(block.date.dt.year):
                    g.to_parquet(directory / f"{name}-{year}-{batch}.parquet", index=False)

    output = []
    for year, sample in rows.groupby(rows.date.dt.year):
        ranks_input, price = (pd.read_parquet(sorted(directory.glob(f"{name}-{year}-*.parquet")))
                              for name in ("rank", "price"))
        ranks = return_ranks(ranks_input)
        rs = read(FEAT / "rs/daily.parquet", [*KEY, *RS, "rs_thin_day"], end=sample.date.max(),
                  filters=[("date", ">=", pd.Timestamp(f"{year}-01-01", tz=ZONE))])
        universe = members.loc[members.date.dt.year == year]
        observed = universe[KEY].merge(price, on=KEY, how="left", validate="one_to_one").merge(
            rs[[*KEY, "rs_rating", "rs_new_high"]], on=KEY, how="left", validate="one_to_one")
        market = breadth(universe, observed, sectors.industry, study["breadth"]["sector_rs_threshold"])
        part = index_factors(sample, sectors, indices)
        for tab in (rs, ranks, market):
            part = part.merge(tab, on=KEY, how="left", validate="one_to_one")
        thin = set(rs.loc[rs.rs_thin_day, "date"])
        part.loc[part.date.isin(thin), ["rs_rank_1m", "rs_rank_3m"]] = np.nan
        output.append(part.drop(columns="rs_thin_day"))
    return pd.concat(output, ignore_index=True)


# Shared by the published dictionary and the schema check. Each entry describes a signal-close column.
def dictionary(study):
    desc = {}

    def group(source, fields):
        for name, definition in fields.items():
            desc[name] = (definition, source)

    group("the candidate build", {"isin": "Stock identity, paired with date as the unique row key.",
                  "date": "Signal session at the close, Asia/Kolkata.",
                  "size_group": "the size groups large, mid or small group effective on the signal date.",
                  "rider_name": "Fastest respected the channel fit average, including the weaker EMA100 rider."})
    band = 100 * study["candidates"]["support_band"]
    group("the candidate build", {f"near_{s}": f"Close from 0% through {band:g}% above {s}, inclusive." for s in SUPPORTS})
    group("the core indicators", {
        "ma_stack_separate": "Strictly descending EMA10, EMA14, EMA21, WMA50, EMA50, EMA100, EMA200.",
        "bars_since_wma_ema_cross": "Stock bars since the last WMA50/EMA50 cross in either direction.",
        "distance_52w_high": "Percent below the highest close in the trailing 52 calendar weeks.",
        "extension_atr": "(Close − SMA50) / Wilder ATR14.",
        "atr_pct": "100 × Wilder ATR14 / close.",
        "avg_traded_value": "Mean native close × volume over 30 valid daily bars, in rupees.",
        "wma50_above_ema50": "WMA50 strictly greater than EMA50.",
        "close_vs_ema50_pct": "100 × (close / EMA50 − 1).",
        "stage_2": "the study rules broad Stage 2 gate, including the 20-bar SMA200 rise and proximity to the 52-week high.",
    })
    group("the volume features", {
        "up_down_volume_ratio": "Total up-close volume / total down-close volume in 50 bars.",
        "pp_signal": "Up-close day with volume above the highest down-day volume of the previous 10 bars.",
        "relative_volume": "Volume / its 20-bar arithmetic mean, including the current bar.",
        "dry_up_red_day": "Down-close day with relative volume ≤ 0.5.",
        "dry_up_in_base": "At least one dry red day from the volume features base start through today.",
        "strong_red_day": "Down-close day with relative volume ≥ 2.",
        "strong_red_in_base": "At least one the volume features strong red day in the current the volume features base.",
        "strong_red_last_20": "At least one the volume features strong red day in the last 20 bars.",
        "strong_red_last_40": "At least one the volume features strong red day in the last 40 bars.",
        "volume_high_year": "Volume strictly above all of the preceding 251 bars.",
        "volume_high_ever": "Volume strictly above all preceding observed bars.",
        "shakeout_day": "Low below WMA50 and close above WMA50.",
        "fake_breakout_day": "the volume features up-close return above 1.5 × ATR14 / close with RVOL ≤ 1.5.",
    })
    group("the volume features RVOL + the core indicators ATR14", {
        "strong_red_atr": "Close below previous close by strictly more than today's ATR14, with RVOL ≥ 2."})
    group("the channel fit + the candidate build", {
        "channel_valid": "the channel tuning-tuned the channel fit selected a valid rising channel.",
        "channel_scale": "Selected log or linear fit.",
        "channel_position": "(Close − lower line) / (upper line − lower line) at the signal close.",
        "channel_slope_pct": "One fitted bar of rise in percent. Linear uses slope / close, log uses exp(slope) − 1.",
        "channel_travel": "Fitted slope × bars since start / width, in the selected scale.",
        "channel_width_atr": "(Upper line − lower line) in rupees / ATR14 in rupees.",
        "rider_touches": "Confirmed swing lows in the rider's configured touch band since its window/reset.",
        "nearest_support": "Highest positive the candidate build support at or below close. Ties follow the candidate build support order.",
        "support_distance_pct": "100 × (close / nearest eligible support − 1).",
        "support_distance_atr": "(Close − nearest eligible support) / ATR14.",
    })
    group("the pivot levels monthly pivots", {
        "pivot_expansion": "R5 rises and S5 falls versus the preceding pivot month.",
        "pivot_contraction": "R5 falls and S5 rises versus the preceding pivot month.",
        "pivot_mixed": "Comparable R5/S5 levels satisfy neither strict regime.",
        "entry_pivot_contraction_streak": "Number of consecutive contraction months ending in the entry pivot month.",
        **{f"close_vs_{p}_pct": f"100 × (close / entry-month {p} − 1)." for p in ("P", "R1", "R2")},
        "distance_to_R3_pct": "Signed upside to the entry-month R3, 100 × (R3 / close − 1).",
    })
    group("the volume features base_start + the adjusted prices closes", {
        "base_length": "Bars from the volume features swing top through the signal bar, inclusive.",
        "base_depth_pct": "100 × (1 − lowest base close / swing-top high).",
        "base_tightness_pct": "Base closing range, 100 × (highest base close / lowest base close − 1).",
    })
    group("the RS rating daily RS", {
        "rs_rating": "Exact cross-sectional MAPRS rating (1–99), with the RS rating thin-date masking.",
        "rs_new_high": "Split-consistent RS line equals or exceeds its trailing 40-bar high.",
        "rs_new_high_before_price": "RS line at a 40-bar high while the split-consistent close is below its own high.",
    })
    group("the adjusted prices closes + the RS rating rank convention", {
        f"rs_rank_{m}m": f"Same-day percentile rating (1–99) of {n}-stock-bar adjusted return across traded equities."
        for m, n in [(1, 21), (3, 63)]})
    group("the sector map labels", {"industry": "Stock's ChartsMaze sector label from the sector map."})
    group("the sector map/the size groups index mapping + the index momentum", {
        f"{g}_{col}": f"Mapped {g} index {meaning}." for g in ("sector", "size")
        for col, meaning in [("in_momentum", "has EMA21 > WMA50 > EMA50"),
                             ("above_50ema", "closes above EMA50")]})
    group("the liquidity universe membership + the adjusted prices/the core indicators/the RS rating/the sector map", {
        "breadth_above_ema50_pct": "Percent of that day's the liquidity universe members observed closing above their EMA50.",
        "breadth_rs_high_pct": "Percent of that day's the liquidity universe members with a the RS rating RS-line new high.",
        "sector_rs_above_80_pct": "Percent of the liquidity universe members in the candidate's the sector map with exact RS rating > 80.",
    })
    group("the pattern detectors.detect", {
        "atr_pct_50": "Trailing 50-bar average of 100 × ATR14 / close (at least 20 observed values).",
        "efficiency_60": "Absolute 60-bar net price change divided by the sum of absolute daily changes.",
        "flag_event": "Recent volatility-qualified onset of a pattern detectors flag.",
        "resistance_event": "Recent volatility-qualified appearance or level change of horizontal resistance.",
        "falling_resistance_event": "Recent volatility-qualified establishment of a falling resistance line.",
        "base_active": "Recent active the pattern detectors base, including the signal day.",
        "base_breakout": "Recent close above the preceding active base's swing top.",
        "flag_active": "Recent active the pattern detectors pole and consolidating flag.",
        "double_bottom_active": "Recent confirmed double-bottom breakout above its middle peak.",
        "inverse_hs_active": "Recent confirmed inverse-head-and-shoulders neckline breakout.",
        "resistance_active": "Recent intact horizontal resistance near the 52-week high.",
        "falling_resistance_active": "Recent intact descending line through confirmed swing highs.",
        "base_uptrend": "At the latest active base, close > EMA50 > SMA200 and EMA21 > EMA50.",
        "base_strong_red": "Count of refined strong red days from the latest active base's start.",
        "base_strong_red_prev": "Count of refined strong red days in the base preceding its latest breakout.",
        "base_breakout_rvol": "RVOL on the latest base breakout day.",
        "base_breakout_rvol_ok": "Latest base breakout RVOL meets the configured minimum.",
        "pole_flag_ratio": "Pole height divided by fitted flag-channel width.",
        "pole_bars": "Bars from pole low to pole top.",
        "pole_gain": "Pole high / pole low − 1, as a fraction.",
        "flag_retrace": "Retracement from pole top to the lowest flag close / pole height.",
        "flag_double_bottom": "Two similar confirmed swing lows in the lower third of the flag.",
        "db_bars": "Bars between the two double-bottom troughs.",
        "db_uptrend": "Close above SMA200 at the first bottom.",
        "db_near_top": "Middle peak within 15% of the trailing 252-bar high.",
        "db_weekly": "Bottoms ≥ 15 bars apart and shortest leg ≥ 2 × sqrt(5) daily ATRs.",
        "db_heavy_red": "Red volume above the available preceding green-day volumes (up to three), per the pattern detectors.",
        "db_min_leg_atr": "Shortest of the first decline, middle upswing and second decline, in second-bottom ATRs.",
        "db_tilt_atr": "Signed change from the first wick low to the second, in second-bottom ATRs.",
        "db_align_atr": "Absolute difference between the bottom-line and top-line slopes times the trough spacing, in second-bottom ATRs. The tops are the preceding high and the middle peak.",
        "db_peak_vs_close": "Middle peak / breakout close.",
        "ihs_span": "Bars from left shoulder to right shoulder.",
        "ihs_head_depth": "Fractional head depth below the lower of the two shoulders.",
        "ihs_neck_vs_close": "Projected neckline / breakout close.",
        "ihs_grade": "the pattern detectors grade of the latest neckline breakout (3 clear, 2 okay, 1 loose, 0 unavailable).",
        "ihs_min_leg_atr": "Smallest inverse-head-and-shoulders leg in right-shoulder ATRs.",
        "ihs_weekly": "Shoulders ≥ 15 bars apart and smallest leg ≥ 2 × sqrt(5) daily ATRs.",
        "res_touches": "Confirmed swing highs in the horizontal resistance cluster.",
        "res_level_vs_close": "Horizontal resistance / close on latest active day.",
        "dres_touches": "Confirmed swing highs touching the falling line.",
        "dres_line_vs_close": "Projected falling resistance / close on latest active day.",
        "dres_slope_pct": "100 × falling-line rupee slope per bar / close on latest active day.",
    })
    heavy = study["factors"]["heavy_red_rvol"]
    lag = study["factors"]["fake_breakout_sessions"]
    group("the pattern detectors geometry + the factor table RVOL", {
        "flag_heavy_red": f"Down-close day with RVOL ≥ {heavy:g} anywhere after the pole top inside the latest flag.",
        "fake_breakout_red_recent": "A qualifying post-breakout red day has closed within the recent-pattern window.",
        "fake_breakout_red": f"Signal close is down on RVOL ≥ {heavy:g}, 1–{lag} market sessions after a breakout.",
    })
    return desc


def join_exact(left, right):
    """Reject duplicate, missing or surplus stock-days before publishing or refreshing any columns."""
    keys = pd.MultiIndex.from_frame(left[KEY])
    incoming = pd.MultiIndex.from_frame(right[KEY])
    if not keys.is_unique or not incoming.is_unique or len(keys) != len(incoming):
        raise ValueError("Factor table key counts or uniqueness disagree with the candidate build")
    pos = incoming.get_indexer(keys)
    if (pos < 0).any() or keys.to_frame(index=False).isna().any().any():
        raise ValueError("Factor table key set disagrees with the candidate build")
    overlap = (set(left) & set(right)) - set(KEY)
    if overlap:
        raise ValueError(f"Duplicate factor columns: {sorted(overlap)}")
    return pd.concat([left.reset_index(drop=True), right.drop(columns=KEY).iloc[pos].reset_index(drop=True)], axis=1)


def read_parts(directory):
    return pd.concat((pd.read_parquet(p) for p in sorted(directory.glob("*.parquet"))), ignore_index=True)


def publish(rows, pattern, output=OUTPUT, report=REPORT):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq

    study = study_settings()
    desc = dictionary(study)
    table = join_exact(rows, pattern)
    if set(desc) != set(table):
        raise ValueError(f"Dictionary differs from output: {set(desc).symmetric_difference(table)}")
    if len(table) == 0 or table.date.max().date() > ML_STUDY_CUTOFF:
        raise ValueError("Expected nonempty study-only factors")
    for name in table.select_dtypes("number"):
        if np.isinf(table[name].to_numpy(float, na_value=np.nan)).any():
            raise ValueError(f"Infinite factor {name}")
    arrow = pa.Table.from_pandas(table, preserve_index=False)
    meta = dict(arrow.schema.metadata or {})
    meta[b"pattern_columns"] = json.dumps(list(pattern.drop(columns=KEY))).encode()
    arrow = arrow.replace_schema_metadata(meta)
    config = study["factors"]
    lines = [
        "# the factor table signal-close factor dictionary", "",
        f"{len(table):,} unique the candidate build stock-days across {table['isin'].nunique():,} ISINs, "
        f"{table.date.min().date()} through {table.date.max().date()}. The {len(desc) - len(KEY)} factors "
        f"use daily data through the ML study cutoff of {ML_STUDY_CUTOFF}.", "",
        "All percentages use percentage points. RVOL, ATR multiples and columns described as fractions are ratios. "
        "Entry-month pivots use the pivot levels developing forecast in its published forecast window and confirmed levels otherwise.",
        "",
        "Each recent-pattern flag covers the signal session and the preceding "
        f"{config['pattern_lookback_sessions']} the candidate build market sessions. Strengths describe the latest qualifying stock bar. "
        "An absent pattern has a false flag and empty strengths. A missing bar still consumes a market session. "
        f"Active observations and events require the pattern detectors {100 * study['patterns']['min_atr_pct']:g}% "
        "average ATR gate on their observation date. Both resistance fits use the adjusted open and close. "
        "For the fake-breakout factor, breakouts include the pattern detectors base, double-bottom and inverse-H&S events, "
        "a close above the prior active flag's pole top, or above prior horizontal or projected falling resistance. "
        "The red day is dated when it closes. Volume factors are empty during exchange-switch warm-up.", "",
        "Short-horizon ranks use traded stocks with valid adjusted close endpoints. the RS rating thin-market dates have empty "
        "ranks. Breadth denominators include every liquidity universe member on the date, including members with unavailable readings. "
        "A wholly unobserved market or sector has an empty percentage. Sector breadth uses the sector map industry label "
        "even when that sector has no mapped index. the sector map supplies a single retrospective sector mapping. Historical "
        "reclassifications and missing coverage limit sector comparisons.", "",
        "Run `.venv/bin/python -m src.models.factors --patterns-only` after a pattern detectors review to replace "
        "the pattern columns and refresh these rates. The complete build uses the same command without the flag.", "",
        "| Name | Definition | Source | Missing rows | Missing rate |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    missing = table.isna().sum()
    for name, (definition, source) in desc.items():
        lines.append(f"| `{name}` | {definition} | {source} | {missing[name]:,} | "
                     f"{100 * missing[name] / len(table):.4f}% |")
    with atomic_output(report) as md, atomic_output(output) as parquet:
        md.write_text("\n".join(lines) + "\n")
        pq.write_table(arrow, parquet, compression="zstd")
    print(f"Wrote {len(table):,} rows and {len(desc) - len(KEY)} factors", flush=True)


def previous_factors(output, keys):
    import json
    import pyarrow.parquet as pq

    schema = pq.read_schema(output)
    old_patterns = json.loads(schema.metadata[b"pattern_columns"])
    columns = [name for name in schema.names if name not in old_patterns]
    base = read(output, columns)
    join_exact(keys, base[KEY])
    return base


def build(workers=6, patterns_only=False):
    rows = read(CANDIDATES, KEY if patterns_only else SIGNAL_INPUTS)
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        root = Path(tmp)
        if patterns_only:
            base = previous_factors(OUTPUT, rows[KEY])
        else:
            stock = root / "stock"
            stock.mkdir()
            stock_step(rows, workers, stock)
            market = root / "market"
            market.mkdir()
            base = join_exact(rows[KEY], read_parts(stock))
            base = join_exact(base, market_step(rows[[*KEY, "size_group"]], market))
        pattern = root / "pattern"
        pattern.mkdir()
        pattern_step(rows[KEY], workers, pattern)
        publish(base, read_parts(pattern), OUTPUT, REPORT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--patterns-only", action="store_true")
    args = parser.parse_args()
    build(args.workers, args.patterns_only)
