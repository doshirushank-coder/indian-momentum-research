"""The setup screener screener and grading (docs/strategy_rules_v1.md, base case).

    python -m src.strategies.momentum_setup

Daily, at the close of day t (orders fill at the next open in the exit simulator), using data up to t only:

Universe (§1): in the liquidity universe; not in a 2% / 5% price band (the liquidity universe bands: official from 2019-12-30, inferred
before); 30-day average traded value (native) >= the ₹4 crore equivalent scaled with the market (₹4 cr x the liquidity universe
entry cut-off that day / the liquidity universe cut-off on the reference date); close > 50 EMA; RS rating > 75; within 25% of the
52-week high (highest close); market filter (§1.7): the stock's sector index, else its size index (the index momentum), above its
50 EMA and 21 EMA > 50 WMA > 50 EMA ("strong sector", design decision 4).

Required setup (§3): EMA10 > EMA14 > EMA21 > WMA50 > EMA50 > EMA100 > EMA200; no WMA50/EMA50 cross in the last
`no_cross_bars` bars; no pivot expansion (the pivot levels `pivot_expansion`, forecast-aware in the last 7 trading days); near a
support (§5: within 3% above the lower channel line, the rider average or pivot P; with no channel, the 50 EMA /
50 WMA too); reward/risk >= 2 with target R3, or R2 when R3 is more than 25% above (answers 4 and 6).

Entry plan: buy-at average = the rider, else the nearest of 21 EMA / 50 WMA / 50 EMA / 100 EMA below the close;
initial stop = close below the next average below it, used when within 6%, else the 6% hard stop (the exit simulator applies it).

Grade (answer 8): weak if mid-channel (position > `mid_channel`), a 100 EMA rider, a strong red candle in the last
20 bars, or mixed volume with no spike (up/down volume < `mixed_volume_ratio` and no year-high volume in 60 bars);
strong otherwise. Ranking: strong before weak, then RS (highest first). Group = sector label (the sector map), else the
market-filter index; the exit simulator caps holdings at 4 per group.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RESEARCH_CUTOFF
from src.features.index_momentum import attach
from src.universe.liquidity import load_config as universe_config

ROOT = Path(__file__).resolve().parents[2]
FEAT = ROOT / "data/processed/features"
OUTPUT = ROOT / "data/processed/strategy/candidates.parquet"
SETTINGS = dict(liquidity_inr=4e7, rs_min=75, max_from_high=0.25, no_cross_bars=40, near_support=0.03,
                min_reward_risk=2.0, r3_too_far=0.25, hard_stop=0.08, mid_channel=0.25, mixed_volume_ratio=1.2,
                spike_window=60, stop_mode="wide", atr_stop=1.5)   # base = variant A since 2026-11-28
# Variant A: stop_mode="wide", hard_stop=0.08 — stop = the further of 1.5 x ATR(14) below the close
# and a close below the next average (21 EMA -> 50 WMA, 50 WMA -> 50 EMA, 50 EMA -> 50 EMA), capped by the 8% hard stop.
WIDE_NEXT = {"ema_21": "wma_50", "wma_50": "ema_50", "ema_50": "ema_50", "ema_100": "ema_100"}
ORDER = ["ema_21", "wma_50", "ema_50", "ema_100"]
STACK = ["ema_10", "ema_14", "ema_21", "wma_50", "ema_50", "ema_100", "ema_200"]
LEVELS = ["P", "R1", "R2", "R3", "R4", "R5"]


def market_scale(universe: pd.DataFrame, entry_pct: float, reference) -> pd.Series:
    """the liquidity universe rupee entry cut-off per day divided by its value on the reference date."""
    ranked = universe.dropna(subset=["percentile"])
    cut = ranked[ranked.percentile >= entry_pct - 1e-12].groupby("date").liquidity_inr.min()
    ref = cut[cut.index <= pd.Timestamp(reference, tz="Asia/Kolkata")].iloc[-1]
    return cut / ref


def plan(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Setup checks, entry plan and grade for rows that passed the universe filters (vectorised)."""
    out = df.copy()
    window = out.pivot_in_forecast_window.astype("boolean").fillna(False).to_numpy()
    for level in LEVELS:
        out[level] = np.where(window, out[f"ppf_m_{level}"], out[f"pp_m_{level}"])
    stack = np.ones(len(out), bool)
    for a, b in zip(STACK, STACK[1:]):
        stack &= (out[a] > out[b]).to_numpy()
    no_cross = out.bars_since_wma_ema_cross.isna() | (out.bars_since_wma_ema_cross >= cfg["no_cross_bars"])
    close = out.close
    # Supports and nearness.
    supports = [out.channel_lower.where(out.channel_valid.astype("boolean").fillna(False)), out.P]
    rider_level = pd.Series(np.nan, index=out.index)
    for name in [*ORDER]:
        rider_level = rider_level.mask(out.rider == name, out[name])
    supports.append(rider_level)
    no_channel = ~out.channel_valid.astype("boolean").fillna(False)
    supports += [out.ema_50.where(no_channel), out.wma_50.where(no_channel)]
    near = pd.Series(False, index=out.index)
    for s in supports:
        gap = (close - s) / s
        near |= (gap >= 0) & (gap <= cfg["near_support"])
    # Buy-at average and initial stop.
    nearest = pd.Series(None, index=out.index, dtype=object)
    for name in ORDER:                                # nearest of the averages below the close (fastest first)
        nearest = nearest.where(nearest.notna(), pd.Series(np.where(out[name] <= close, name, None), index=out.index))
    buy_at = out.rider.where(out.rider.isin(ORDER)).fillna(nearest)
    nxt = {a: b for a, b in zip(ORDER, ORDER[1:])} if cfg.get("stop_mode", "base") == "base" else WIDE_NEXT
    out["initial_ma"] = buy_at.map(nxt)
    level = pd.Series(np.nan, index=out.index)
    for name in ORDER:
        level = level.mask(out.initial_ma == name, out[name])
    hard = close * (1 - cfg["hard_stop"])
    out["stop_fixed"] = np.nan
    if cfg.get("stop_mode", "base") == "wide":
        atr_level = close - cfg["atr_stop"] * out.atr_14
        atr_further = atr_level < level.fillna(np.inf)
        out["stop_fixed"] = atr_level.where(atr_further)              # ATR stop (fixed level, close basis)
        out["initial_ma"] = out.initial_ma.where(~atr_further)        # else the average (follows each close)
        level = level.where(~atr_further, atr_level)
    out["stop_level"] = level.where(level >= hard, hard)
    far = out.R3 > close * (1 + cfg["r3_too_far"])
    out["target"] = np.where(far, out.R2, out.R3)
    out["reward_risk"] = (out.target - close) / (close - out.stop_level)
    expansion = out.pivot_expansion.astype("boolean").fillna(False)
    levels_ok = np.isfinite(out[LEVELS].to_numpy(dtype=float)).all(axis=1) & (np.diff(out[LEVELS].to_numpy(dtype=float), axis=1) > 0).all(axis=1)
    out["setup_ok"] = (stack & no_cross.to_numpy() & ~expansion.to_numpy() & near.to_numpy()
                       & (out.reward_risk >= cfg["min_reward_risk"]).to_numpy() & levels_ok & (out.P > 0).to_numpy())
    # Grade.
    mid = out.channel_valid.astype("boolean").fillna(False) & (out.channel_position > cfg["mid_channel"])
    mixed = (out.up_down_volume_ratio < cfg["mixed_volume_ratio"]) & ~out.spike_recent
    out["weak"] = (mid | (out.rider == "ema_100") | out.strong_red_last_20.astype("boolean").fillna(False) | mixed).astype(bool)
    return out


def build(cfg: dict = SETTINGS, output: Path = OUTPUT) -> pd.DataFrame:
    ucfg = universe_config()
    universe = pd.read_parquet(ROOT / "data/processed/universe.parquet",
                               columns=["date", "isin", "liquidity_inr", "percentile", "band", "in_universe"])
    scale = market_scale(universe, ucfg.entry_percentile, ucfg.reference_date)
    base = universe[universe.in_universe & ~universe.band.isin([2.0, 5.0])][["date", "isin"]]
    rs = pd.read_parquet(FEAT / "rs/daily.parquet", columns=["date", "isin", "rs_rating"])
    base = base.merge(rs[rs.rs_rating > cfg["rs_min"]], on=["date", "isin"])
    channel = pd.read_parquet(FEAT / "channel/daily.parquet")
    sectors = pd.read_csv(FEAT / "sectors.csv")
    indices = pd.read_parquet(FEAT / "index_momentum.parquet")
    size = pd.read_parquet(FEAT / "size_groups.parquet")
    frames = []
    for isin, days in base.groupby("isin"):
        core = pd.read_parquet(FEAT / f"core/day/{isin}.parquet")
        adj = pd.read_parquet(ROOT / f"data/processed/adjusted/day/{isin}.parquet", columns=["date", "close", "high", "low"])
        vol = pd.read_parquet(FEAT / f"volume/day/{isin}.parquet",
                              columns=["date", "up_down_volume_ratio", "strong_red_last_20", "volume_high_year"])
        vol["spike_recent"] = vol.volume_high_year.astype("boolean").fillna(False).astype(int).rolling(cfg["spike_window"], min_periods=1).max().astype(bool)
        piv = pd.read_parquet(FEAT / f"pivots/{isin}.parquet")
        df = adj.merge(core.drop(columns=["bad_price", "volume_warmup"], errors="ignore"), on="date")
        df = df.merge(vol, on="date", how="left").merge(piv, on="date", how="left")
        df = df[df.date.isin(set(days.date))]
        df = df[(df.close > df.ema_50) & (df.distance_52w_high <= cfg["max_from_high"])
                & (df.avg_traded_value >= cfg["liquidity_inr"] * df.date.map(scale))]
        if df.empty:
            continue
        frames.append(df.assign(isin=isin))
    cands = pd.concat(frames, ignore_index=True)
    cands = cands.merge(rs, on=["date", "isin"], how="left").merge(channel, on=["date", "isin"], how="left")
    cands = attach(cands, indices, sectors, size)
    cands = cands[cands.market_ok.fillna(False).astype(bool)]
    cands = plan(cands, cfg)
    cands = cands[cands.setup_ok & (cands.date.dt.date <= RESEARCH_CUTOFF)].copy()
    label = cands["isin"].map(sectors.set_index("isin").industry)
    cands["group"] = label.fillna(cands.market_index)
    cands = cands.sort_values(["date", "weak", "rs_rating"], ascending=[True, True, False])
    cands["rank"] = cands.groupby("date").cumcount() + 1
    keep = ["date", "isin", "rank", "weak", "rs_rating", "group", "market_index", "market_source", "initial_ma", "stop_fixed",
            "stop_level", "target", "reward_risk", "channel_scale", "channel_position", "rider", *LEVELS, "close"]
    out = cands[keep].rename(columns={"isin": "instrument"}).reset_index(drop=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output, index=False)
    print(f"{len(out):,} candidate setups on {out.date.nunique():,} days ({out.weak.mean():.0%} weak) -> {output}")
    return out


if __name__ == "__main__":
    build()
