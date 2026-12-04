"""The channel fit fit and rider average, point-in-time.

    python -m src.features.channel

For each candidate stock-day t (the liquidity universe, RS > 75, close > 50 EMA, within 25% of the 52-week high), using
bars up to and including t only:

Channel (docs/methodology.md, on linear and on log prices; the tighter fit, i.e. more widths travelled, wins):
- Starts: pivot lows (low below the `pivot_bars` lows on each side, so confirmed `pivot_bars` bars later) at least
  `min_age` bars before t and within the last `lookback` bars.
- For a start s, the tightest parallel channel over highs (s..t) and lows (s..t-`ignore_last_lows`): width(b) =
  max(high - b x) - min(low - b x) is convex in the slope b and its minimum lies at an edge slope of the upper hull
  of highs or the lower hull of lows, so only those slopes are evaluated. The hulls for every start are built in a
  single backward scan from t.
- The chosen start travels the most widths (slope x length / width). Valid ("straight") if slope > 0, travel >=
  `min_travel` and width <= `max_width_atr` x ATR(14) (log fits: width in rupees at today's lower line).
- Position in channel = (close - lower) / (upper - lower) at t (0 = lower line, 1 = upper line).

Rider (linear.md §3): the fastest of 21 EMA / 50 WMA / 50 EMA with >= `rider_touches` swing lows (low below the
`swing_bars` lows on each side, confirmed) whose low is within -4% / +4.5% of the average, and no close below the
average, in the last `rider_window` bars since the last close below the 50 EMA. If only the 100 EMA qualifies, the
rider is "ema_100" (weak setup).
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/channels.toml"
ADJUSTED = ROOT / "data/processed/adjusted/day"
CORE = ROOT / "data/processed/features/core/day"
OUTPUT = ROOT / "data/processed/features/channel/daily.parquet"
DEFAULTS = dict(lookback=400, min_bars=40, min_age=40, pivot_bars=5, ignore_last_lows=3, min_travel=1.8,
                max_width_atr=9.0, swing_bars=3, rider_touches=3, rider_window=60, touch_below=0.04,
                touch_above=0.045,
                # the channel tuning options (defaults = original the channel fit behaviour):
                min_touches=0,        # valid only with >= this many swing-point touches on the two lines together
                touch_tol=0.10,       # a touch: swing low/high within this fraction of the width from its line
                start_rule="travel",  # "travel": most widths travelled; "touches": most touches, then travel;
                                      # "tightest": narrowest among starts travelling >= min_travel (rising);
                                      # "latest": most recent such start (fallback for both: "travel");
                                      # threshold: start_min_travel (default: min_travel)
                scale_rule="travel",  # "travel": more widths travelled; "log_bias": log unless linear travels more
                log_bias=1.0,         #   than log_bias x log
                break_share=0.0)      # robust lines: up to this share of highs (lows) may break the upper (lower) line
RIDERS = ["ema_21", "wma_50", "ema_50"]


def settings(path: Path = CONFIG, section: str = "channel") -> dict:
    """the channel fit settings; section "channel_tuned" = the channel tuning settings tuned to the reviewed drawings (ML study)."""
    cfg = dict(DEFAULTS)
    if path.exists():
        with open(path, "rb") as handle:
            cfg.update(tomllib.load(handle).get(section, {}))
    return cfg


def pivot_lows(low: np.ndarray, k: int) -> np.ndarray:
    """Boolean: low[j] strictly below the k lows on each side (needs k bars after j)."""
    n = len(low)
    out = np.zeros(n, bool)
    for j in range(k, n - k):
        window = np.concatenate([low[j - k:j], low[j + 1:j + k + 1]])
        out[j] = low[j] < window.min()
    return out


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _hulls_backward(x: np.ndarray, y: np.ndarray, upper: bool, stops: set) -> dict:
    """Scan from the last point backwards; return {i: hull vertex indices of points i..end} for i in stops.
    Reflecting x (x -> -x) turns a right-to-left scan into the usual left-to-right monotone chain."""
    sign = 1.0 if upper else -1.0
    stack: list[int] = []
    out = {}
    for i in range(len(x) - 1, -1, -1):
        p = (-x[i], sign * y[i])
        while len(stack) >= 2:
            o = (-x[stack[-2]], sign * y[stack[-2]]); a = (-x[stack[-1]], sign * y[stack[-1]])
            if _cross(o, a, p) >= 0:
                stack.pop()
            else:
                break
        stack.append(i)
        if i in stops:
            out[i] = list(stack)
    return out


def _tightest(x, hi, lo, up_idx, lo_idx):
    """Slope b and intercepts minimising max(hi - b x) - min(lo - b x) over the hull vertices."""
    ux, uy = x[up_idx], hi[up_idx]; lx, ly = x[lo_idx], lo[lo_idx]
    slopes = []
    for vx, vy in ((ux, uy), (lx, ly)):
        if len(vx) >= 2:
            order = np.argsort(vx)
            slopes.append(np.diff(vy[order]) / np.diff(vx[order]))
    b = np.concatenate(slopes) if slopes else np.array([0.0])
    top = (uy[None, :] - b[:, None] * ux[None, :]).max(axis=1)
    bottom = (ly[None, :] - b[:, None] * lx[None, :]).min(axis=1)
    k = int(np.argmin(top - bottom))
    return float(b[k]), float(bottom[k]), float(top[k])


def _touches(x, hi, lo, slope, bottom, top, s, cut, tol, k=3) -> int:
    """Swing lows (s..cut) near the lower line plus swing highs (s..end) near the upper line, within tol x width."""
    width = top - bottom
    lows = pivot_lows(lo[:cut], k)
    highs = pivot_lows(-hi, k)
    near_low = (lo[:cut] - (bottom + slope * x[:cut])) <= tol * width
    near_high = ((top + slope * x) - hi) <= tol * width
    return int((lows & near_low)[s:].sum() + (highs & near_high)[s:].sum())


def choose_scale(fits: dict, cfg: dict) -> str | None:
    """Pick 'log' or 'linear' among valid fits (the channel fit: more widths travelled; the channel tuning option: bias towards log)."""
    if not fits:
        return None
    if cfg.get("scale_rule", "travel") == "log_bias" and "log" in fits and "linear" in fits:
        return "linear" if fits["linear"]["travel"] > cfg.get("log_bias", 1.0) * fits["log"]["travel"] else "log"
    return max(fits, key=lambda k: fits[k]["travel"])


def fit_channel(high: np.ndarray, low: np.ndarray, close_t: float, atr_t: float, cfg: dict, log: bool) -> dict | None:
    """Best valid channel for the window ending at the last bar, or None. Arrays end at bar t."""
    n = len(high)
    if n < cfg["min_bars"] or not np.isfinite(atr_t):
        return None
    start0 = max(0, n - cfg["lookback"])
    hi, lo = high[start0:], low[start0:]
    if log:
        if (lo <= 0).any():
            return None
        hi, lo = np.log(hi), np.log(lo)
    m = len(hi)
    x = np.arange(m, dtype=float)
    pivots = pivot_lows(lo, cfg["pivot_bars"])              # confirmed: j + pivot_bars <= t
    starts = [j for j in np.flatnonzero(pivots) if j <= m - 1 - cfg["min_age"]]
    cut = m - cfg["ignore_last_lows"]                         # lows of the newest bars can't move the lower band
    if not starts or cut <= 0:
        return None
    ups = _hulls_backward(x, hi, True, set(starts))
    lows = _hulls_backward(x[:cut], lo[:cut], False, set(starts))
    best = None
    enough: list[dict] = []
    by_touches = cfg.get("start_rule", "travel") == "touches"
    need_touches = by_touches or cfg.get("min_touches", 0) > 0
    for s in starts:
        if s not in lows:
            continue
        b, bottom, top = _tightest(x, hi, lo, np.array(ups[s]), np.array(lows[s]))
        width = top - bottom
        if width <= 0:
            continue
        travel = b * (m - 1 - s) / width
        touches = _touches(x, hi, lo, b, bottom, top, s, cut, cfg.get("touch_tol", 0.10)) if need_touches else -1
        key = (touches, travel) if by_touches else (travel,)
        fit = dict(start=s, slope=b, bottom=bottom, top=top, width=width, travel=travel, touches=touches, key=key)
        if best is None or key > best["key"]:
            best = fit
        if b > 0 and travel >= cfg.get("start_min_travel", cfg["min_travel"]):
            enough.append(fit)
    if best is None:
        return None
    rule = cfg.get("start_rule", "travel")
    if enough and rule == "tightest":
        best = min(enough, key=lambda f: (f["width"], -f["start"]))
    elif enough and rule == "latest":
        best = max(enough, key=lambda f: f["start"])
    q = cfg.get("break_share", 0.0)
    if q > 0:                                   # robust refit of the chosen start: slope grid around the hull optimum
        s0 = best["start"]
        xs, hs, ls = x[s0:], hi[s0:], lo[s0:cut] if cut > s0 else lo[s0:s0 + 1]
        xl = x[s0:s0 + len(ls)]
        b0 = best["slope"]
        span = max(abs(b0), 1e-9)
        slopes = b0 + span * np.linspace(-0.5, 0.5, 41)
        # order statistics, so that at most floor(q x n) highs (lows) lie strictly above (below) their line
        rh = np.sort(hs[None, :] - slopes[:, None] * xs[None, :], axis=1)
        rl = np.sort(ls[None, :] - slopes[:, None] * xl[None, :], axis=1)
        tops = rh[:, rh.shape[1] - 1 - int(np.floor(q * rh.shape[1]))]
        bottoms = rl[:, int(np.floor(q * rl.shape[1]))]
        k = int(np.argmin(tops - bottoms))
        width = float(tops[k] - bottoms[k])
        if width > 0:
            best = dict(best, slope=float(slopes[k]), bottom=float(bottoms[k]), top=float(tops[k]), width=width,
                        travel=float(slopes[k]) * (m - 1 - s0) / width)
            if need_touches:                    # touches on the refitted lines
                best["touches"] = _touches(x, hi, lo, best["slope"], best["bottom"], best["top"], s0, cut,
                                           cfg.get("touch_tol", 0.10))
    t = m - 1
    lower, upper = best["bottom"] + best["slope"] * t, best["top"] + best["slope"] * t
    if log:
        lower, upper = float(np.exp(lower)), float(np.exp(upper))
    width_rupees = upper - lower
    valid = best["slope"] > 0 and best["travel"] >= cfg["min_travel"] and width_rupees <= cfg["max_width_atr"] * atr_t
    if cfg.get("min_touches", 0) > 0:
        valid = valid and best["touches"] >= cfg["min_touches"]
    position = (close_t - lower) / width_rupees if width_rupees > 0 else np.nan
    return dict(valid=bool(valid), lower=lower, upper=upper, rel_width=width_rupees / close_t, travel=best["travel"],
                start_bars_ago=t - best["start"], position=position, slope=best["slope"], touches=best["touches"])


def rider(low: np.ndarray, close: np.ndarray, averages: dict, ema50: np.ndarray, cfg: dict) -> str | None:
    """Fastest average respected by >= rider_touches confirmed swing lows (window ends at the last bar)."""
    t = len(close) - 1
    below = np.flatnonzero(close[: t + 1] < ema50[: t + 1])
    begin = max(0, t - cfg["rider_window"] + 1, (below[-1] + 1) if len(below) else 0)
    k = cfg["swing_bars"]
    swings = pivot_lows(low[: t + 1], k)
    swings[t - k + 1:] = False
    idx = np.flatnonzero(swings[begin:]) + begin
    for name in [*RIDERS, "ema_100"]:
        avg = averages[name][: t + 1]
        if not np.isfinite(avg[begin:]).all():
            continue
        if (close[begin:] < avg[begin:]).any():
            continue
        dist = (low[idx] - avg[idx]) / avg[idx]
        touches = int(((dist >= -cfg["touch_below"]) & (dist <= cfg["touch_above"])).sum())
        if touches >= cfg["rider_touches"]:
            return name
    return None


def features_for_stock(bars: pd.DataFrame, core: pd.DataFrame, days, cfg: dict) -> pd.DataFrame:
    """Channel and rider for the given days of one stock (bars = the adjusted prices, core = the core indicators)."""
    df = bars.merge(core, on="date", how="left", suffixes=("", "_core")).reset_index(drop=True)
    pos = {d: i for i, d in enumerate(df.date)}
    hi, lo, cl = (df[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    avgs = {c: df[c].to_numpy(dtype=float) for c in [*RIDERS, "ema_100"]}
    rows = []
    for day in days:
        i = pos.get(day)
        if i is None:
            continue
        sl = slice(0, i + 1)
        fits = {}
        for log in (False, True):
            f = fit_channel(hi[sl], lo[sl], cl[i], df.atr_14.iat[i], cfg, log)
            if f is not None and f["valid"]:
                fits["log" if log else "linear"] = f
        # The tighter fit = more widths travelled (slope x length / width): scale-free, same rule as the start.
        scale = choose_scale(fits, cfg)
        f = fits.get(scale, {})
        rows.append(dict(date=day, channel_scale=scale, channel_valid=scale is not None,
                         channel_lower=f.get("lower", np.nan), channel_upper=f.get("upper", np.nan),
                         channel_position=f.get("position", np.nan), channel_travel=f.get("travel", np.nan),
                         channel_rel_width=f.get("rel_width", np.nan), channel_start_bars_ago=f.get("start_bars_ago", np.nan),
                         rider=rider(lo[sl], cl[sl], {k: v[sl] for k, v in avgs.items()}, avgs["ema_50"][sl], cfg)))
    return pd.DataFrame(rows)


def candidate_days() -> pd.DataFrame:
    u = pd.read_parquet(ROOT / "data/processed/universe.parquet", columns=["date", "isin", "in_universe"])
    u = u[u.in_universe]
    rs = pd.read_parquet(ROOT / "data/processed/features/rs/daily.parquet", columns=["date", "isin", "rs_rating"])
    return u.merge(rs, on=["date", "isin"])[lambda d: d.rs_rating > 75][["date", "isin"]]


def _stock_job(args):
    isin, days, cfg = args
    bars = pd.read_parquet(ADJUSTED / f"{isin}.parquet", columns=["date", "high", "low", "close"])
    core = pd.read_parquet(CORE / f"{isin}.parquet", columns=["date", *RIDERS, "ema_100", "atr_14", "distance_52w_high"])
    merged = bars.merge(core, on="date")
    keep = merged[(merged.close > merged.ema_50) & (merged.distance_52w_high >= -0.25)].date
    days = sorted(set(days) & set(keep))
    if not days:
        return None
    return features_for_stock(bars, core.drop(columns="distance_52w_high"), days, cfg).assign(isin=isin)


def build(section: str = "channel", workers: int = 1) -> int:
    """Rebuild the channel features with the settings in `section` of config/channels.toml (base since 2026-11-30:
    "channel_tuned", reviewed configuration #8)."""
    from concurrent.futures import ProcessPoolExecutor
    cfg = settings(section=section)
    cands = candidate_days()
    jobs = [(isin, list(g.date), cfg) for isin, g in cands.groupby("isin") if (ADJUSTED / f"{isin}.parquet").exists()]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            frames = [f for f in pool.map(_stock_job, jobs, chunksize=4) if f is not None]
    else:
        frames = [f for f in map(_stock_job, jobs) if f is not None]
    out = pd.concat(frames, ignore_index=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUTPUT, index=False)
    print(f"{len(out):,} candidate stock-days -> {OUTPUT} (settings [{section}])")
    return len(out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="channel_tuned", help="config/channels.toml section (base: channel_tuned)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    build(a.section, a.workers)
