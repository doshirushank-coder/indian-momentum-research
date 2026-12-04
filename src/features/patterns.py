"""The pattern detectors chart-pattern detectors, point-in-time.

    python -m src.features.patterns --examples PATTERN   # ~20 random detections of one pattern for the reviewed review

Thresholds: `config/ml_study.toml` [patterns]; review notes and derived rules: `the pattern reviews`. Every value on day t uses bars up to and including t only.
Swing points are used only once confirmed (a swing low at j is known from j + k).

Patterns and events (the event day is what a chart for review ends on):
- base: reviewed Linear base (the volume features `base_start`). A base is a *factor*, not a setup (review §2): context columns record
  uptrend (close > EMA50 > SMA200, EMA21 > EMA50), strong red days inside the base (red, volume >= 2x its 20-day
  average, drop > 1 ATR) and the breakout (first close above the base's swing top) with its relative volume.
  Event for review: base breakout.
- flag: near-vertical pole (>= 20% in <= 12 bars, >= 2.5%/bar, efficient path), pole >= 4x the flag's channel width,
  then a consolidation (no new high, not still rising). Pole length and gain are kept as strength features.
- double_bottom: the two lowest, similar troughs, no lower low between them, a clear middle peak, a real decline before;
  the longer pattern wins when several break out the same day; uptrend context recorded. Event: breakout close.
- inverse_hs: inverse head and shoulders (lowest middle trough, similar shoulders); event: close above the neckline.
- resistance: >= 3 swing highs within +-2% (line logic unchanged), counted only at a top (52-week / all-time high).
- falling_resistance: >= 3 lower swing highs on a falling line, not closed above; event: the day it is established.
"""
from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.ta import atr, ema, sma
from src.features.volume import base_start

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/ml_study.toml"
EXAMPLES = ROOT / "results/ml/patterns"
PATTERNS = ["base", "flag", "double_bottom", "inverse_hs", "resistance", "falling_resistance"]


def settings(path: Path = CONFIG) -> dict:
    with open(path, "rb") as handle:
        return tomllib.load(handle)["patterns"]


def swing_points(values: np.ndarray, k: int, low: bool) -> np.ndarray:
    """Boolean: strict swing low (or high) with k bars on each side (needs k bars after it to be known)."""
    v = values if low else -values
    n = len(v)
    out = np.zeros(n, bool)
    if n > 2 * k:
        mid = v[k:n - k]
        ok = np.ones(len(mid), bool)
        for o in range(1, k + 1):
            ok &= (mid < v[k - o:n - k - o]) & (mid < v[k + o:n - k + o])
        out[k:n - k] = ok
    return out


# ------------------------------------------------------------------ base (factor + breakout event)
def base_context(b: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    close, high, low = b.close, b.high, b.low
    e21, e50, s200 = ema(close, 21), ema(close, 50), sma(close, 200)
    a14 = atr(high, low, close, 14)
    out = pd.DataFrame(index=b.index)
    out["base_start"] = base_start(b, cfg["base_lookback"], cfg["base_min_bars"], cfg["base_max_depth"])
    out["in_base"] = out.base_start.notna()
    out["uptrend"] = ((close > e50) & (e50 > s200) & (e21 > e50)).fillna(False)
    if "volume" in b:
        vol = b.volume.astype(float)
        rvol = vol / sma(vol, 20)
        strong_red = (close < close.shift()) & (rvol >= cfg["strong_red_rvol"]) & ((close.shift() - close) > a14)
    else:
        rvol = pd.Series(np.nan, index=b.index)
        strong_red = pd.Series(False, index=b.index)
    out["rvol"] = rvol
    # strong red days from the base's start to today (point-in-time: the base start is known at t)
    pos = np.arange(len(b))
    starts = pd.Series(b.date.searchsorted(out.base_start.fillna(b.date.iloc[0])), index=b.index)
    csum = np.r_[0, strong_red.astype(int).cumsum().to_numpy()]
    out["base_strong_red"] = np.where(out.in_base, csum[pos + 1] - csum[starts.to_numpy()], 0)
    # breakout: first close above the swing top of the base that was in force on the previous day
    top_prev = pd.Series(np.where(out.in_base, high.to_numpy()[starts.to_numpy()], np.nan), index=b.index).shift()
    out["base_top"] = top_prev
    out["base_breakout"] = (close > top_prev).fillna(False) & out.in_base.shift(fill_value=False)
    out["base_breakout_rvol_ok"] = out.base_breakout & (rvol >= cfg["breakout_min_rvol"]).fillna(False)
    out["base_strong_red_prev"] = out.base_strong_red.shift(fill_value=0)
    return out


# ------------------------------------------------------------------ flag & pole
def _flag_width(high, low, close, j, t):
    """Width of the flag's parallel channel: slope from the flag's closes, width = max(high - line) - min(low - line)."""
    x = np.arange(j + 1, t + 1, dtype=float)
    if len(x) < 2:
        return np.nan, 0.0
    b = np.polyfit(x, close[j + 1:t + 1], 1)[0]
    width = (high[j + 1:t + 1] - b * x).max() - (low[j + 1:t + 1] - b * x).min()
    return width, b


def _flag_double_bottom(low, j, t, cfg) -> bool:
    """Review §7: a double bottom inside the flag, at its lower end (two confirmed swing lows within 3% of each other,
    both in the lowest third of the flag's range). Factor only (an entry signal to test)."""
    seg = low[j + 1:t + 1]
    if len(seg) < 7:
        return False
    k = 2
    sw = np.flatnonzero(swing_points(seg, k, low=True))
    sw = sw[sw + k <= len(seg) - 1]
    lo, hi = seg.min(), seg.max()
    zone = lo + (hi - lo) / 3
    sw = sw[seg[sw] <= zone]
    return any(abs(seg[b] / seg[a] - 1) <= 0.03 and b - a >= 3 for ai, a in enumerate(sw) for b in sw[ai + 1:])


def flag_at(high, low, close, t, cfg) -> dict | None:
    """The flag on day t (most recent qualifying pole top first), or None. Uses bars up to t only."""
    for j in range(t - cfg["flag_min_bars"], t - cfg["flag_max_bars"] - 1, -1):
        if j < cfg["pole_max_bars"]:
            break
        top = high[j]
        if high[j + 1:t + 1].max() >= top:
            continue
        w0 = j - cfg["pole_max_bars"]
        i = w0 + int(np.argmin(low[w0:j + 1]))
        bars = j - i
        if bars < cfg["pole_min_bars"]:
            continue
        gain = top / low[i] - 1
        if gain < cfg["pole_min_gain"] or gain / bars < cfg["pole_min_gain_per_bar"]:
            continue
        path = np.abs(np.diff(close[i:j + 1])).sum()
        if path <= 0 or (close[j] - close[i]) / path < cfg["pole_min_efficiency"]:
            continue
        # review §7: the pole must be clean and straight — few red days, no consolidation inside the move
        moves = np.diff(close[i:j + 1])
        if (moves < 0).sum() > cfg.get("pole_max_red_days", 99):
            continue
        run_max = np.maximum.accumulate(close[i:j + 1])
        if ((run_max - close[i:j + 1]) / run_max).max() > cfg.get("pole_max_pullback", 1.0):
            continue
        on_closes = cfg.get("flag_on_closes", False)              # review §7: tightness of the consolidation, not wicks
        flag_low = (close if on_closes else low)[j + 1:t + 1].min()
        retrace = (top - flag_low) / (top - low[i])
        if retrace > cfg["flag_max_retrace"]:
            continue
        width, slope = _flag_width(close if on_closes else high, close if on_closes else low, close, j, t)
        # a flag needs a measurable width (>= 0.1% of the pole top): closes frozen at one price are not a
        # consolidation and would give an infinite pole/flag ratio (the multivariate study found 1.7e15 on INE170V01027, 2021-01-20)
        if not np.isfinite(width) or width < 1e-3 * top or (top - low[i]) / width < cfg["pole_flag_ratio"]:
            continue
        if slope / close[j] > cfg["flag_max_slope"]:                 # still rising: momentum, not a consolidation
            continue
        return dict(i=i, j=j, gain=gain, bars=bars, ratio=(top - low[i]) / width, retrace=retrace,
                    double_bottom=_flag_double_bottom(low, j, t, cfg))
    return None


def flags(high, low, close, cfg) -> dict:
    n = len(close)
    out = dict(flag=np.zeros(n, bool), flag_pole_low_idx=np.full(n, -1), flag_top_idx=np.full(n, -1),
               pole_gain=np.full(n, np.nan), pole_bars=np.full(n, -1), pole_flag_ratio=np.full(n, np.nan),
               flag_retrace=np.full(n, np.nan), flag_double_bottom=np.zeros(n, bool))
    for t in range(n):
        f = flag_at(high, low, close, t, cfg)
        if f:
            out["flag"][t] = True; out["flag_pole_low_idx"][t] = f["i"]; out["flag_top_idx"][t] = f["j"]
            out["pole_gain"][t] = f["gain"]; out["pole_bars"][t] = f["bars"]
            out["pole_flag_ratio"][t] = f["ratio"]; out["flag_retrace"][t] = f["retrace"]
            out["flag_double_bottom"][t] = f["double_bottom"]
    return out


# ------------------------------------------------------------------ double bottom
def double_bottoms(high, low, close, atr_pct, sma200, cfg, ts=None, volume=None) -> dict:
    n = len(close)
    k = cfg["db_pivot_bars"]
    sw = np.flatnonzero(swing_points(low, k, low=True))
    out = dict(db_breakout=np.zeros(n, bool), db_low1_idx=np.full(n, -1), db_low2_idx=np.full(n, -1),
               db_peak=np.full(n, np.nan), db_uptrend=np.zeros(n, bool), db_bars=np.full(n, -1),
               db_near_top=np.zeros(n, bool), db_weekly=np.zeros(n, bool), db_heavy_red=np.zeros(n, bool),
               db_min_leg_atr=np.full(n, np.nan), db_tilt_atr=np.full(n, np.nan), db_align_atr=np.full(n, np.nan))
    tol = cfg.get("db_tolerance")
    for t in (range(1, n) if ts is None else ts):
        known = sw[(sw + k <= t) & (sw >= t - cfg["db_max_wait"] - cfg["db_max_gap"])]
        best = None
        for j2 in known[::-1]:
            if t - j2 > cfg["db_max_wait"]:
                break
            l2 = low[j2]
            if low[j2 + 1:t + 1].min(initial=np.inf) < l2:
                continue                                              # second bottom undercut since
            for j1 in known[known < j2]:
                gap = j2 - j1
                if gap < cfg["db_min_gap"] or gap > cfg["db_max_gap"]:
                    continue
                l1 = low[j1]
                if tol is not None and abs(l2 / l1 - 1) > tol:          # optional (review §13: no similarity rule)
                    continue
                floor = min(l1, l2)
                if low[j1 + 1:j2].min(initial=np.inf) < floor:          # a lower low between: not a double bottom
                    continue
                before = low[max(0, j1 - gap // 2):j1]
                if len(before) and before.min() < l1:                  # first bottom must be the low of its side
                    continue
                jp = j1 + int(np.argmax(high[j1:j2 + 1]))
                peak = high[jp]
                if low[jp:j2].min(initial=np.inf) < l2:                  # second bottom = the low after the middle peak
                    continue
                need = max(cfg["db_min_rise"], cfg["db_min_rise_atr"] * atr_pct[j2]) if np.isfinite(atr_pct[j2]) else cfg["db_min_rise"]
                if peak / max(l1, l2) - 1 < need:
                    continue
                w0 = max(0, j1 - max(gap, 20))
                jt = w0 + int(np.argmax(high[w0:j1 + 1]))
                prior = high[jt]
                if 1 - l1 / prior < cfg["db_prior_decline"]:                 # decline from the prior high (the pattern detectors check)
                    continue
                if t - jt < cfg.get("db_min_span_sessions", 0):           # review §14: formed over >= 2 weeks (whole W)
                    continue
                # review §8: a clear W — every leg >= k x ATR, and a sharp middle peak (inverted V/U, not a long flat base)
                atr_price = atr_pct[j2] * close[j2] if np.isfinite(atr_pct[j2]) else np.nan
                legs = min(prior - l1, peak - l1, peak - l2)
                if np.isfinite(atr_price) and legs < cfg.get("db_leg_atr", 0) * atr_price:
                    continue
                # review §13: a clear W, possibly tilted — the bottoms' line and the tops' line (high before bottom 1 ->
                # middle peak) should roughly line up: their drift over the pattern differs by <= db_align_atr x ATR
                slope_b = (l2 - l1) / gap
                slope_t = (peak - prior) / (jp - jt) if jp != jt else 0.0
                align = abs(slope_b - slope_t) * gap / atr_price if np.isfinite(atr_price) and atr_price > 0 else np.nan
                if cfg.get("db_align_atr") is not None and np.isfinite(align) and align > cfg["db_align_atr"]:
                    continue
                near_peak = high[j1:j2 + 1] >= peak - 0.25 * (peak - floor)
                if near_peak.mean() > cfg.get("db_peak_max_flat_share", 1.0):
                    continue
                if not (close[t] > peak and close[t - 1] <= peak and close[j2 + 1:t].max(initial=-np.inf) <= peak):
                    continue
                if best is None or gap > best[1] - best[0]:              # overlapping: keep the longer one
                    best = (j1, j2, peak, legs / atr_price if np.isfinite(atr_price) and atr_price > 0 else np.nan,
                            (l2 - l1) / atr_price if np.isfinite(atr_price) and atr_price > 0 else np.nan, align)
        if best:
            j1, j2, peak, leg_atr, tilt, align = best
            out["db_tilt_atr"][t] = tilt; out["db_align_atr"][t] = align
            out["db_breakout"][t] = True; out["db_low1_idx"][t] = j1; out["db_low2_idx"][t] = j2
            out["db_peak"][t] = peak; out["db_bars"][t] = j2 - j1; out["db_min_leg_atr"][t] = leg_atr
            out["db_uptrend"][t] = bool(np.isfinite(sma200[j1]) and close[j1] > sma200[j1])
            # factors (review §8): near a top (peak within 15% of the 52-week high); visible on the weekly chart
            # (bottoms >= 3 weeks apart and every leg >= 2 x the weekly ATR, approximated as ATR x sqrt(5));
            # heavy red day (volume above each of the preceding 3 green days) from the first bottom to the breakout
            out["db_near_top"][t] = bool(peak >= 0.85 * high[max(0, t - 251):t + 1].max())
            out["db_weekly"][t] = bool(j2 - j1 >= 15 and np.isfinite(leg_atr) and leg_atr >= 2 * np.sqrt(5))
            if volume is not None:
                for x in range(j1 + 1, t + 1):
                    if close[x] < close[x - 1]:
                        greens = [y for y in range(x - 1, max(j1 - 20, 0), -1) if close[y] > close[y - 1]][:3]
                        if greens and volume[x] > max(volume[g] for g in greens):
                            out["db_heavy_red"][t] = True
                            break
    return out


# ------------------------------------------------------------------ inverse head and shoulders
def inverse_hs(high, low, close, cfg, atr_pct=None, ts=None) -> dict:
    """Inverse head and shoulders (review §9): left shoulder, lower head, similar right shoulder, each lowest point
    of its side; every leg (decline into the left shoulder, the four swings between troughs and peaks) >= k x ATR;
    neckline through the two peaks, its span at most `ihs_max_neck_span` bars; event = first close above the neckline.
    Clarity grade from the smallest leg in ATRs (>= 3 clear, >= 2 okay, else loose); weekly = visible on the weekly
    chart (span >= 15 bars and smallest leg >= 2 x weekly ATR ~ ATR x sqrt(5))."""
    n = len(close)
    k = cfg["ihs_pivot_bars"]
    sw = np.flatnonzero(swing_points(low, k, low=True))
    out = dict(ihs_breakout=np.zeros(n, bool), ihs_ls_idx=np.full(n, -1), ihs_head_idx=np.full(n, -1),
               ihs_rs_idx=np.full(n, -1), ihs_neck_t=np.full(n, np.nan), ihs_p1_idx=np.full(n, -1),
               ihs_p2_idx=np.full(n, -1), ihs_min_leg_atr=np.full(n, np.nan), ihs_grade=np.zeros(n, int),
               ihs_weekly=np.zeros(n, bool))
    if atr_pct is None:
        atr_pct = np.full(n, np.nan)
    seg = cfg["ihs_min_segment"]
    leg_k = cfg.get("ihs_leg_atr", 0.0)
    for t in (range(1, n) if ts is None else ts):
        known = sw[(sw + k <= t) & (sw >= t - cfg["ihs_max_wait"] - cfg["ihs_max_span"])]
        found = None
        for c in known[::-1]:
            if t - c > cfg["ihs_max_wait"] or found:
                break
            rs = low[c]
            if low[c + 1:t + 1].min(initial=np.inf) < rs:
                continue
            for b_ in known[known < c - seg + 1][::-1]:
                head = low[b_]
                if head > rs * (1 - cfg["ihs_head_depth"]) or low[b_ + 1:c].min(initial=np.inf) < head:
                    continue
                for a in known[known < b_ - seg + 1][::-1]:
                    ls = low[a]
                    if c - a > cfg["ihs_max_span"] or head > ls * (1 - cfg["ihs_head_depth"]):
                        continue
                    if abs(rs / ls - 1) > cfg["ihs_shoulder_tol"] or low[a + 1:b_].min(initial=np.inf) < head:
                        continue
                    p1 = a + int(np.argmax(high[a:b_ + 1])); p2 = b_ + int(np.argmax(high[b_:c + 1]))
                    # shoulders = the lowest point of their side (review §9: wrong shoulders were picked): the left
                    # one between the prior high and the first neckline peak, the right one after the second peak
                    w0 = max(0, a - (c - a))
                    pa = w0 + int(np.argmax(high[w0:a + 1]))
                    if low[pa:p1 + 1].min() < ls or low[p2:c + 1].min() < rs:
                        continue
                    if p2 - p1 > cfg.get("ihs_max_neck_span", 10 ** 6):
                        continue
                    atr_price = atr_pct[c] * close[c] if np.isfinite(atr_pct[c]) else np.nan
                    prior = high[max(0, a - (c - a)):a + 1].max()
                    legs = min(prior - ls, high[p1] - ls, high[p1] - head, high[p2] - head, high[p2] - rs)
                    if np.isfinite(atr_price) and legs < leg_k * atr_price:
                        continue
                    slope = (high[p2] - high[p1]) / (p2 - p1) if p2 != p1 else 0.0
                    neck = lambda x: high[p1] + slope * (x - p1)                     # noqa: E731
                    if close[t] > neck(t) and close[t - 1] <= neck(t - 1) and \
                            all(close[x] <= neck(x) for x in range(c + 1, t)):
                        lat = legs / atr_price if np.isfinite(atr_price) and atr_price > 0 else np.nan
                        found = (a, b_, c, neck(t), p1, p2, lat)
                        break
                if found:
                    break
        if found:
            a, b_, c, nt, p1, p2, lat = found
            out["ihs_breakout"][t] = True
            (out["ihs_ls_idx"][t], out["ihs_head_idx"][t], out["ihs_rs_idx"][t], out["ihs_neck_t"][t],
             out["ihs_p1_idx"][t], out["ihs_p2_idx"][t], out["ihs_min_leg_atr"][t]) = a, b_, c, nt, p1, p2, lat
            out["ihs_grade"][t] = 3 if lat >= 3 else 2 if lat >= 2 else 1 if np.isfinite(lat) else 0
            out["ihs_weekly"][t] = bool(c - a >= 15 and np.isfinite(lat) and lat >= 2 * np.sqrt(5))
    return out


# ------------------------------------------------------------------ resistance (horizontal, at a top) and falling
def resistance(high, low, close, cfg, open_=None) -> dict:
    """Horizontal resistance (reviews §5, §10). Bodies, not wicks: body top = max(open, close). Zone = >= `res_min_touches`
    confirmed swing highs of the body top within +-tol, spanning >= `res_min_span` bars, the first touch at most
    `res_lookback` bars back; level = the highest body top in the zone; the line runs from the first touch until a close
    above the level breaks it; counted only at a top (level within `res_top_tolerance` of the 52-week high body top)."""
    n = len(close)
    k = cfg["res_pivot_bars"]
    body = np.maximum(open_, close) if open_ is not None else close.copy()
    sw = np.flatnonzero(swing_points(body, k, low=False))
    out = dict(res_level=np.full(n, np.nan), res_touches=np.zeros(n, int), res_first_idx=np.full(n, -1))
    tol = cfg["res_tolerance"]
    for t in range(n):
        known = sw[(sw + k <= t) & (sw >= t - cfg["res_lookback"])]
        if len(known) < cfg["res_min_touches"]:
            continue
        vals = body[known]
        mask = np.abs(vals[None, :] / vals[:, None] - 1) <= tol
        counts = mask.sum(axis=1)
        year_top = body[max(0, t - cfg["res_top_window"] + 1):t + 1].max()
        best = None
        for r in np.flatnonzero(counts >= cfg["res_min_touches"]):
            zone = known[mask[r]]
            if zone.max() - zone.min() < cfg["res_min_span"]:
                continue
            level = body[zone].max()
            if level < (1 - cfg["res_top_tolerance"]) * year_top:
                continue
            # broken = a close above the level by more than the zone tolerance (bodies cluster inside the zone)
            if close[zone.min():t + 1].max() > level * (1 + cfg.get("res_break_tolerance", 0.0)):
                continue
            if best is None or level > best[0] or (level == best[0] and zone.min() < best[2]):
                best = (level, len(zone), zone.min())
        if best:
            out["res_level"][t], out["res_touches"][t], out["res_first_idx"][t] = best
    return out


def _dres_top(b: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Series the falling line is fitted to: highs (wicks, default) or body tops (max(open, close)) if dres_use_bodies."""
    if cfg.get("dres_use_bodies", False) and "open" in b:
        return np.maximum(b.open.to_numpy(dtype=float), b.close.to_numpy(dtype=float))
    return b.high.to_numpy(dtype=float)


def falling_resistance(high, low, close, cfg) -> dict:
    n = len(close)
    k = cfg["dres_pivot_bars"]
    sw = np.flatnonzero(swing_points(high, k, low=False))
    out = dict(dres_line_t=np.full(n, np.nan), dres_touches=np.zeros(n, int), dres_first_idx=np.full(n, -1),
               dres_slope=np.full(n, np.nan))
    tol = cfg["dres_tolerance"]
    # Evaluate each candidate line once over its lifetime. A swing only affects
    # the answer from its confirmation day, even when scoring a whole series.
    span = np.zeros(n, int)
    for ai, a in enumerate(sw):
        stop = min(n, a + cfg["dres_lookback"] + 1)
        known = sw[ai:sw.searchsorted(stop - k)]
        if len(known) < cfg["dres_min_touches"]:
            continue
        for b in known[1:]:
            if high[b] >= high[a]:
                continue
            slope = (high[b] - high[a]) / (b - a)
            at_highs = high[a] + slope * (known - a)
            with np.errstate(divide="ignore", invalid="ignore"):
                touches = known[np.abs(high[known] / at_highs - 1) <= tol]
            if len(touches) < cfg["dres_min_touches"]:
                continue
            xs = np.arange(a, stop)
            line = high[a] + slope * (xs - a)
            broken = np.flatnonzero(close[a:stop] > line * (1 + 1e-9))
            above = known[high[known] > at_highs * (1 + tol)]
            end = min(stop, a + broken[0] if len(broken) else stop,
                      above[0] + k if len(above) else stop)
            first = max(b + k, touches[cfg["dres_min_touches"] - 1] + k)
            days = np.arange(first, end)
            if not len(days):
                continue
            counts = touches.searchsorted(days - k, side="right")
            widths = touches[counts - 1] - a
            old = out["dres_touches"][days]
            win = (widths >= cfg["dres_min_span"]) & ((counts > old) | ((counts == old) & (widths > span[days])))
            # review §11: near-flat lines are not resistance — the line must have fallen >= dres_min_fall since its start
            win &= (1 - line[days - a] / high[a]) >= cfg.get("dres_min_fall", 0.0)   # fall from the first touch (the pattern detectors check)
            t = days[win]
            out["dres_line_t"][t] = line[t - a]
            out["dres_touches"][t] = counts[win]
            out["dres_first_idx"][t] = a
            out["dres_slope"][t] = slope
            span[t] = widths[win]
    return out


# ------------------------------------------------------------------ all patterns
def _volatility_gate(out: pd.DataFrame, b: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Review §10: avoid stocks that barely move — every pattern event needs the 50-day average ATR% >= `min_atr_pct`.
    Also stores `efficiency_60` = |net 60-bar move| / sum of absolute daily moves (low = choppy, e.g. CRSL 2014)."""
    atr50 = (atr(b.high, b.low, b.close, 14) / b.close).rolling(50, min_periods=20).mean()
    out["atr_pct_50"] = atr50.to_numpy()
    moves = b.close.diff().abs().rolling(60).sum()
    out["efficiency_60"] = ((b.close - b.close.shift(60)).abs() / moves).to_numpy()
    ok = (atr50 >= cfg.get("min_atr_pct", 0.0)).to_numpy()
    for col in [c for c in out.columns if c.endswith("_event")]:
        out[col] = out[col].to_numpy() & ok
    return out


def detect(bars: pd.DataFrame, cfg: dict | None = None, only: str | None = None) -> pd.DataFrame:
    """All patterns (or `only` one, for speed) for one stock's daily bars (date, high, low, close[, volume])."""
    cfg = cfg or settings()
    if only is not None:
        return _detect_one(bars, cfg, only)
    b = bars.reset_index(drop=True)
    high, low, close = (b[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    ctx = base_context(b, cfg)
    atr_pct = (atr(b.high, b.low, b.close, 14) / b.close).to_numpy()
    s200 = sma(b.close, 200).to_numpy()
    out = pd.concat([pd.DataFrame({"date": b.date}), ctx], axis=1)
    vol = b.volume.to_numpy(dtype=float) if "volume" in b else None
    for part in (flags(high, low, close, cfg), double_bottoms(high, low, close, atr_pct, s200, cfg, volume=vol),
                 inverse_hs(high, low, close, cfg, atr_pct), resistance(high, low, close, cfg, b.open.to_numpy(dtype=float) if "open" in b else None),
                 falling_resistance(_dres_top(b, cfg), low, close, cfg)):
        for name, values in part.items():
            out[name] = values
    out["base_event"] = out.base_breakout
    out["flag_event"] = out.flag & ~out.flag.shift(fill_value=False)
    out["double_bottom_event"] = out.db_breakout
    out["inverse_hs_event"] = out.ihs_breakout
    lvl = out.res_level
    out["resistance_event"] = lvl.notna() & (lvl.shift().isna() | ((lvl / lvl.shift() - 1).abs() > cfg["res_tolerance"]))
    first = out.dres_first_idx
    out["falling_resistance_event"] = (first >= 0) & ((first.shift(fill_value=-1) != first) |
                                                      (out.dres_touches.shift(fill_value=0) < cfg["dres_min_touches"]))
    return _volatility_gate(out, b, cfg)


def _detect_one(bars, cfg, pattern):
    b = bars.reset_index(drop=True)
    high, low, close = (b[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    out = pd.concat([pd.DataFrame({"date": b.date}), base_context(b, cfg)], axis=1)
    if pattern == "flag":
        part = flags(high, low, close, cfg)
    elif pattern == "double_bottom":
        part = double_bottoms(high, low, close, (atr(b.high, b.low, b.close, 14) / b.close).to_numpy(),
                              sma(b.close, 200).to_numpy(), cfg,
                              volume=b.volume.to_numpy(dtype=float) if "volume" in b else None)
    elif pattern == "inverse_hs":
        part = inverse_hs(high, low, close, cfg, (atr(b.high, b.low, b.close, 14) / b.close).to_numpy())
    elif pattern == "resistance":
        part = resistance(high, low, close, cfg, b.open.to_numpy(dtype=float) if "open" in b else None)
    elif pattern == "falling_resistance":
        part = falling_resistance(_dres_top(b, cfg), low, close, cfg)
    else:
        part = {}
    for name, values in part.items():
        out[name] = values
    if pattern == "base":
        out["base_event"] = out.base_breakout
    elif pattern == "flag":
        out["flag_event"] = out.flag & ~out.flag.shift(fill_value=False)
    elif pattern == "double_bottom":
        out["double_bottom_event"] = out.db_breakout
    elif pattern == "inverse_hs":
        out["inverse_hs_event"] = out.ihs_breakout
    elif pattern == "resistance":
        lvl = out.res_level
        out["resistance_event"] = lvl.notna() & (lvl.shift().isna() | ((lvl / lvl.shift() - 1).abs() > cfg["res_tolerance"]))
    elif pattern == "falling_resistance":
        first = out.dres_first_idx
        out["falling_resistance_event"] = (first >= 0) & ((first.shift(fill_value=-1) != first) |
                                                          (out.dres_touches.shift(fill_value=0) < cfg["dres_min_touches"]))
    return _volatility_gate(out, b, cfg)


# ------------------------------------------------------------------ review charts
def _plot(bars, det, t, pattern, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = det.iloc[t]
    span = 140
    if pattern == "double_bottom" and r.db_bars > 0:
        span = max(140, int(r.db_bars) + 80)
    elif pattern == "inverse_hs" and r.ihs_ls_idx >= 0:
        span = max(140, t - int(r.ihs_ls_idx) + 40)
    elif pattern == "falling_resistance" and r.dres_first_idx >= 0:
        span = max(140, t - int(r.dres_first_idx) + 30)
    sl = slice(max(0, t - span), t + 1)
    x = np.arange(len(bars))[sl]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.vlines(x, bars.low.to_numpy()[sl], bars.high.to_numpy()[sl], color="0.55", lw=0.8)
    ax.plot(x, bars.close.to_numpy()[sl], color="0.15", lw=0.9)
    c = bars.close
    for series, colour, name in ((ema(c, 21), "tab:orange", "EMA21"), (ema(c, 50), "tab:blue", "EMA50"),
                                 (sma(c, 200), "tab:gray", "SMA200")):
        ax.plot(x, series.to_numpy()[sl], color=colour, lw=0.8, alpha=0.7, label=name)
    if pattern == "base":
        s = int(np.flatnonzero(bars.date.to_numpy() == det.base_start.iat[t - 1])[0]) if pd.notna(det.base_start.iat[t - 1]) else t
        ax.axhline(r.base_top, color="tab:green", lw=1, label="base top"); ax.axvline(s, color="tab:green", ls=":")
    elif pattern == "flag":
        i, j = int(r.flag_pole_low_idx), int(r.flag_top_idx)
        ax.plot([i, j], [bars.low.iat[i], bars.high.iat[j]], color="tab:blue", lw=2, label=f"pole {int(r.pole_bars)} bars")
        ax.axvspan(j, t, color="tab:orange", alpha=0.12, label=f"flag (pole/flag {r.pole_flag_ratio:.1f}x)")
    elif pattern == "double_bottom":
        j1, j2 = int(r.db_low1_idx), int(r.db_low2_idx)
        ax.scatter([j1, j2], [bars.low.iat[j1], bars.low.iat[j2]], color="tab:red", zorder=3, label="bottoms")
        ax.axhline(r.db_peak, color="tab:purple", ls="--", lw=1, label="middle peak")
    elif pattern == "inverse_hs":
        pts = [int(r.ihs_ls_idx), int(r.ihs_head_idx), int(r.ihs_rs_idx)]
        ax.scatter(pts, bars.low.to_numpy()[pts], color="tab:red", zorder=3, label="shoulders / head")
        p1 = int(r.ihs_p1_idx)
        ax.plot([p1, t], [bars.high.iat[p1], r.ihs_neck_t], color="tab:purple", ls="--", lw=1.2, label="neckline")
    elif pattern == "resistance":
        ax.axhline(r.res_level, color="tab:red", lw=1.2, label=f"resistance ({int(r.res_touches)} touches)")
        ax.axvline(int(r.res_first_idx), color="tab:red", ls=":", lw=0.8)
    elif pattern == "falling_resistance":
        a = int(r.dres_first_idx)
        ax.plot([a, t], [bars.high.iat[a], r.dres_line_t], color="tab:red", lw=1.2,
                label=f"falling resistance ({int(r.dres_touches)} touches)")
    ax.axvline(t, color="k", lw=0.8, ls="--")
    ticks = np.linspace(x[0], x[-1], 7).astype(int)
    ax.set_xticks(ticks, [pd.Timestamp(bars.date.iat[i]).strftime("%Y-%m-%d") for i in ticks], rotation=30, fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def load(isin: str, cutoff=None) -> pd.DataFrame:
    a = pd.read_parquet(ROOT / f"data/processed/adjusted/day/{isin}.parquet", columns=["date", "open", "high", "low", "close", "volume"])
    if cutoff is not None:
        a = a[a.date.dt.date <= cutoff]
    return a.dropna(subset=["high", "low", "close"]).reset_index(drop=True)


def examples(pattern: str, n: int = 20, n_stocks: int = 300, seed: int = 301, out_dir: Path = EXAMPLES) -> pd.DataFrame:
    """Random detections of one pattern on the liquidity universe-universe days, 2012 -> ML study cutoff, one per stock; charts end on
    the detection day. Stocks without an NSE/BSE symbol are skipped."""
    from src.config import ML_STUDY_CUTOFF
    rng = np.random.default_rng(seed)
    u = pd.read_parquet(ROOT / "data/processed/universe.parquet", columns=["date", "isin", "in_universe"])
    u = u[u.in_universe & (u.date.dt.date <= ML_STUDY_CUTOFF)]
    m = pd.read_parquet(ROOT / "data/processed/securities.parquet").set_index("isin")
    named = [i for i in sorted(u["isin"].unique()) if (m.nse_symbol.get(i) or m.bse_symbol.get(i))]
    isins = rng.choice(named, size=min(n_stocks, len(named)), replace=False)
    cfg = settings()
    events, cache = [], {}
    days_by = u.groupby("isin").date.apply(set)
    for isin in isins:
        a = load(isin, ML_STUDY_CUTOFF)
        if len(a) < 250:
            continue
        det = detect(a, cfg, only=pattern)
        ok = det.date.isin(days_by[isin]).to_numpy()
        cache[isin] = (a, det)
        events += [(isin, int(t)) for t in np.flatnonzero(det[f"{pattern}_event"].to_numpy() & ok)]
    ev = pd.DataFrame(events, columns=["isin", "t"]).sample(frac=1, random_state=seed).drop_duplicates("isin").head(n)
    target = out_dir / pattern
    for r in ev.itertuples():
        a, det = cache[r.isin]
        sym = m.nse_symbol.get(r.isin) or m.bse_symbol.get(r.isin)
        day = pd.Timestamp(a.date.iat[r.t]).date()
        _plot(a, det, r.t, pattern, f"{pattern}: {sym} detected {day} — chart ends on the detection day", target / f"{sym}_{day}.png")
    return pd.DataFrame({"pattern": [pattern], "detections": [len(events)], "stocks": [len({e[0] for e in events})],
                         "charts": [len(ev)]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--examples", choices=PATTERNS)
    p.add_argument("--out", default=str(EXAMPLES))
    a = p.parse_args()
    if a.examples:
        print(examples(a.examples, out_dir=Path(a.out)).to_string(index=False))
