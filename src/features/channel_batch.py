"""Point-in-time NumPy batch evaluation of the channel fit travel-ranked channel.

Each column of the hull scan is an independent window ending on a requested bar.
Indices are stored as ages (0 = signal bar), including in the linked hulls.
"""
from __future__ import annotations

import numpy as np

from src.features import channel


def _hull_links(values, ages, upper):
    """Next vertex toward the right, from each possible left endpoint (the channel fit backward scan)."""
    length, count = values.shape
    links = np.full((length, count), -1, dtype=np.int16)
    columns = np.arange(count)
    for age in range(ages + 1, length):
        middle = np.full(count, age - 1, dtype=np.int16)
        active = columns
        while len(active):
            mid = middle[active]
            right = links[mid, active]
            y_right = values[right, active]
            cross = ((mid - right) * (values[age, active] - y_right)
                     - (values[mid, active] - y_right) * (age - right))
            pop = (right >= 0) & ((cross >= 0) if upper else (cross <= 0))
            active = active[pop]
            middle[active] = right[pop]
        links[age] = middle
    return links


def _vertices(links, starts, cols):
    """Ragged hulls padded with their rightmost vertex."""
    vertices = [starts]
    while True:
        nxt = links[vertices[-1], cols]
        if (nxt < 0).all():
            break
        vertices.append(np.where(nxt >= 0, nxt, vertices[-1]))
    # Ascending x, exactly the edge order used for slope ties by _tightest.
    return np.stack(vertices, axis=1)


def _best_starts(hi, lo, starts, cols, last_x, ignore):
    upper = _hull_links(hi, 0, True)
    lower = _hull_links(lo, ignore, False)
    travel = np.full(len(cols), -np.inf)
    slope = np.zeros(len(cols))
    bottom = np.zeros(len(cols))
    top = np.zeros(len(cols))
    for offset in range(0, len(cols), 1024):
        batch = slice(offset, offset + 1024)
        c, s = cols[batch], starts[batch]
        edges = []
        hulls = []
        for values, links in ((hi, upper), (lo, lower)):
            v = _vertices(links, s, c)
            x = (last_x[c, None] - v).astype(float)
            y = values[v, c[:, None]]
            dx = np.diff(x, axis=1)
            edges.append(np.divide(np.diff(y, axis=1), dx, out=np.full(dx.shape, np.nan), where=dx != 0))
            hulls.append((x, y))
        slopes = np.concatenate(edges, axis=1)
        ux, uy = hulls[0]
        lx, ly = hulls[1]
        tops = (uy[:, None, :] - slopes[:, :, None] * ux[:, None, :]).max(axis=2)
        bottoms = (ly[:, None, :] - slopes[:, :, None] * lx[:, None, :]).min(axis=2)
        widths = tops - bottoms
        k = np.argmin(np.where(np.isfinite(widths), widths, np.inf), axis=1)
        pick = (np.arange(len(k)), k)
        slope[batch], bottom[batch], top[batch] = slopes[pick], bottoms[pick], tops[pick]
        travel[batch] = np.divide(slopes[pick] * s, widths[pick], out=np.full(len(s), -np.inf),
                                  where=widths[pick] > 0)
    # Pairs are in descending age order within each day. the channel fit keeps the oldest tied start.
    best = np.full(hi.shape[1], -np.inf)
    np.maximum.at(best, cols, travel)
    win = np.flatnonzero((travel == best[cols]) & np.isfinite(travel))
    win = win[np.r_[True, np.diff(cols[win]) != 0]] if len(win) else win
    return cols[win], starts[win], slope[win], bottom[win], top[win]


def _scale(high, low, ends, atr, cfg, log):
    length = min(cfg["lookback"], ends.max() + 1)
    ages = np.arange(length)
    indices = np.maximum(ends[None, :] - ages[:, None], 0)
    hi, lo = high[indices], low[indices]
    allowed = (ends + 1 >= cfg["min_bars"]) & np.isfinite(atr)
    if log:
        allowed &= (lo > 0).all(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            hi, lo = np.log(hi), np.log(lo)
    k = cfg["pivot_bars"]
    pivots = np.zeros_like(lo, dtype=bool)
    if length > 2 * k:
        mid = lo[k:length-k]
        strict = np.ones_like(mid, dtype=bool)
        for offset in range(1, k+1):
            strict &= (mid < lo[k-offset:length-k-offset]) & (mid < lo[k+offset:length-k+offset])
        pivots[k:length-k] = strict
    last_x = np.minimum(ends, length - 1)
    ignore = cfg["ignore_last_lows"]
    eligible = (pivots & allowed & (ages[:, None] >= max(cfg["min_age"], ignore))
                & (ages[:, None] + k <= last_x))
    cols, reversed_age = np.nonzero(eligible[::-1].T)
    result = {key: np.full(len(ends), np.nan) for key in ("lower", "upper", "travel", "slope")}
    if not len(cols):
        return result
    cols, starts, slopes, bottoms, tops = _best_starts(
        hi, lo, length - 1 - reversed_age, cols, last_x, ignore)
    q = cfg["break_share"]
    if q:
        # Group equal spans so each partition sees precisely its own observed bars.
        grid = np.linspace(-0.5, 0.5, 41)
        for age in np.unique(starts):
            group = np.flatnonzero(starts == age)
            for batch in np.array_split(group, (len(group) + 31) // 32):
                c = cols[batch]
                xs = (last_x[c, None] - ages[age::-1]).astype(float)
                bs = slopes[batch, None] + np.maximum(abs(slopes[batch, None]), 1e-9) * grid
                def intercept(values, drop, rank):
                    price = values[age:drop-1:-1, c].T if drop else values[age::-1, c].T
                    residuals = price[:, None, :] - bs[:, :, None] * xs[:, None, :price.shape[1]]
                    residuals.partition(rank, axis=2)
                    return residuals[:, :, rank]
                top = intercept(hi, 0, age - int(q * (age + 1)))
                bottom = intercept(lo, ignore, int(q * (age + 1 - ignore)))
                width = top - bottom
                pick = (np.arange(len(c)), width.argmin(axis=1))
                positive = width[pick] > 0
                idx = batch[positive]
                slopes[idx], bottoms[idx], tops[idx] = (arr[pick][positive] for arr in (bs, bottom, top))
    width = tops - bottoms
    travel = slopes * starts / width
    lower, upper = bottoms + slopes * last_x[cols], tops + slopes * last_x[cols]
    if log:
        lower, upper = np.exp(lower), np.exp(upper)
    valid = (slopes > 0) & (travel >= cfg["min_travel"]) & (upper - lower <= cfg["max_width_atr"] * atr[cols])
    for key, values in zip(result, (lower, upper, travel, slopes), strict=True):
        result[key][cols[valid]] = values[valid]
    return result


def channel_fits(high, low, close, atr, ends, cfg):
    """Selected the channel fit geometry at each endpoint, in native fit units (bounds in rupees)."""
    result = {key: np.full(len(ends), np.nan) for key in ("lower", "upper", "travel", "slope")}
    result["scale"] = np.full(len(ends), None, dtype=object)
    if cfg["start_rule"] != "travel" or cfg["min_touches"] or cfg["min_age"] <= cfg["ignore_last_lows"]:
        for i, t in enumerate(ends):
            fits = {}
            for name in ("linear", "log"):
                fit = channel.fit_channel(high[:t+1], low[:t+1], close[t], atr[t], cfg, name == "log")
                if fit and fit["valid"]:
                    fits[name] = fit
            name = channel.choose_scale(fits, cfg)
            if name:
                for key in result:
                    result[key][i] = name if key == "scale" else fits[name][key]
        return result
    for start in range(0, len(ends), 512):
        batch = slice(start, start + 512)
        days = ends[batch]
        linear = _scale(high, low, days, atr[days], cfg, False)
        log = _scale(high, low, days, atr[days], cfg, True)
        lt, gt = linear["travel"], log["travel"]
        prefer_log = lt <= cfg["log_bias"] * gt if cfg["scale_rule"] == "log_bias" else lt < gt
        use_log = np.isfinite(gt) & (~np.isfinite(lt) | prefer_log)
        result["scale"][batch] = np.where(use_log, "log", np.where(np.isfinite(lt), "linear", None))
        for key in linear:
            result[key][batch] = np.where(use_log, log[key], linear[key])
    return result


def lower_lines(high, low, close, atr, ends, cfg):
    """Valid lower line selected by the channel fit at each requested endpoint, in price units."""
    return channel_fits(high, low, close, atr, ends, cfg)["lower"]
