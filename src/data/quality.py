"""Daily the data cleaning on one stitched ISIN. See quality_build for the offline build."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import RESEARCH_CUTOFF, research_only
from src.data.quality_levels import level_candidate, level_decision
from src.data.stitch import OHLC, TZ, prices_asof

FLAGS = ["zero_ohlc", "partly_zero_ohlc", "bad_price", "zero_volume", "stale_price",
         "adjusted_close_below_one", "pre_listing_sme", "pre_listing_error", "extreme_jump",
         "reverting_candle", "corporate_action_jump", "excluded_return", "break_end"]


@dataclass
class QualityResult:
    daily: pd.DataFrame
    removed: pd.DataFrame
    events: list[dict]
    actions: list[dict]
    levels: list[dict]


def _ratio(values):
    values = values.where(values.gt(0))
    return values.div(values.shift())


def _outside(factor, multiple):
    return factor.gt(multiple) | factor.lt(1 / multiple)


def _bad_price(bars):
    return (~np.isfinite(bars[OHLC]).all(axis=1) | bars[OHLC].le(0).any(axis=1)
            | bars.high.lt(bars[["open", "close", "low"]].max(axis=1))
            | bars.low.gt(bars[["open", "close"]].min(axis=1)))


def _action_dates(bars, actions):
    """Use ex-dates between consecutive observed prices, including a suspended period."""
    grouped = {}
    if actions is None:
        return grouped
    dates = pd.DatetimeIndex(bars.date)
    for action in actions.itertuples(index=False):
        i = dates.searchsorted(action.date)
        if 0 < i < len(bars):
            # NSE occasionally retains an old ISIN. Require the security or the
            # dated symbol and same issuer, never a symbol match alone.
            ids = {bars["isin"].iat[i], bars.identity_isin.iat[i], bars.identity_isin.iat[i-1]}
            same_symbol = action.symbol in (bars.symbol.iat[i], bars.symbol.iat[i-1])
            if action.isin in ids or (same_symbol and action.isin[:7] == bars["isin"].iat[i][:7]):
                grouped.setdefault(i, []).append(action)
    return grouped


def _history_factors(factors, boundary):
    groups = boundary.cumsum()
    following = pd.Series(factors).groupby(groups).shift(-1, fill_value=1)
    return following[::-1].groupby(groups).cumprod()


def clean_daily(frame, cfg, *, listing=None, main_listing=True, actions=None,
                level_references=None, asof=RESEARCH_CUTOFF):
    """Clean only the supplied prefix. Rebuild at the decision date for historical signals.

    Dropping a reverting quote needs its following session. Split adjustments are
    retrospective in the published file. the exchange stitching prices_asof should be applied first
    for point-in-time work on a calibrated cross-exchange history. Pass dated
    level references or a loader taking the retained bars. Missing evidence
    leaves a screened level break excluded.
    """
    bars = research_only(frame, cutoff=min(pd.Timestamp(asof).date(), RESEARCH_CUTOFF))
    bars = bars.sort_values("date").reset_index(drop=True).copy()
    if bars.empty or bars.date.duplicated().any():
        raise ValueError("Expected a nonempty daily series with unique dates")
    # A reversion alone could be a real trade. Require independent evidence
    # (zero volume or an impossible candle), same feed, and close neighbours.
    ratio = _ratio(bars.close)
    near = bars.date.diff().dt.days.le(cfg["max_neighbor_days"])
    same = bars.source.eq(bars.source.shift()) & bars.price_basis.eq(bars.price_basis.shift())
    surround = bars.close.shift(-1).div(bars.close.shift()).sub(1).abs()
    reverting = (_outside(ratio, 1 + cfg["extreme_return"]) &
                 _outside(ratio.shift(-1), 1 + cfg["extreme_return"]) &
                 surround.le(cfg["reversion_tolerance"]) & near & near.shift(-1, fill_value=False)
                 & same & same.shift(-1, fill_value=False)
                 & bars.close.shift().ge(1) & bars.close.shift(-1).ge(1))
    drop = reverting & (bars.volume.eq(0) | _bad_price(bars))
    # Two alternating suspect quotes cannot independently corroborate each other.
    drop &= ~(drop.shift(fill_value=False) | drop.shift(-1, fill_value=False))
    removed = bars.loc[drop, ["isin", "symbol", "exchange", "source", "date", *OHLC, "volume"]].copy()
    removed["confirmed_date"] = bars.date.shift(-1)[drop]
    removed["reason"] = np.where(removed.volume.eq(0), "zero-volume spike and reversion",
                                 "invalid OHLC and reversion")
    bars["reverting_candle"] = reverting
    bars = bars.loc[~drop].reset_index(drop=True)
    bars["bad_price"] = _bad_price(bars)
    zero = bars[OHLC].eq(0).sum(axis=1)
    bars["zero_ohlc"] = zero.eq(4)
    bars["partly_zero_ohlc"] = zero.between(1, 3)
    bars["zero_volume"] = bars.volume.eq(0)
    bars["adjusted_close_below_one"] = bars.price_basis.ne("unadjusted") & bars.close.lt(1)
    early = (bars.exchange.eq("NSE") & bars.date.lt(pd.Timestamp(listing, tz=TZ))
             if pd.notna(listing) else pd.Series(False, index=bars.index))
    bars["pre_listing_sme"] = early & main_listing & bars.is_sme.fillna(False)
    bars["pre_listing_error"] = early & ~bars.pre_listing_sme
    days = bars.date.diff().dt.days
    bars["break_end"] = days.gt(cfg["break_days"])
    bars["break_start"] = bars.break_end.shift(-1, fill_value=False)
    bars["break_length_days"] = days.where(bars.break_end).astype("Int32")
    ratio = _ratio(bars.close)
    vol_ratio = _ratio(bars.volume)
    large = _outside(ratio, cfg["restructure_multiple"])
    same_basis = bars.price_basis.eq(bars.price_basis.shift())
    calendar = _action_dates(bars, actions)
    level = level_candidate(bars)
    events, checks, levels = [], [], []
    factors = np.ones(len(bars))
    bars["corporate_action_jump"] = False
    bars["excluded_return"] = False
    for i in sorted(set(np.flatnonzero(large)) | set(calendar) | ({level} if level is not None else set())):
        p, v = ratio.iat[i], vol_ratio.iat[i]
        row = dict(isin=bars["isin"].iat[i], symbol=bars.symbol.iat[i], date=bars.date.iat[i],
                   previous_date=bars.date.iat[i-1], price_factor=p, volume_factor=v)
        matches = calendar.get(i, [])
        subjects = " | ".join(a.subject for a in matches)
        known = (np.prod([a.factor for a in matches]) if matches and
                 all(pd.notna(a.factor) for a in matches) else np.nan)
        agrees = (pd.notna(known) and known > 0 and
                  np.isclose(p, known, rtol=cfg["terms_price_tolerance"] + 1e-12, atol=0))
        flagged = bool(matches and np.isfinite(p) and
                       (abs(p - 1) > cfg["action_return_threshold"] or
                        (agrees and abs(p - known) < abs(p - 1) and abs(known - 1) > 0.01)))
        bars.loc[i, "corporate_action_jump"] = flagged
        for a in matches:
            checks.append(dict(**row, ex_date=a.date, subject=a.subject, url=a.url,
                               terms_factor=a.factor, flagged=flagged))
        if not (large.iat[i] or flagged or i == level):
            continue
        opposite = bool(np.isfinite(v) and (p-1)*(v-1) < 0)
        similar = opposite and 1/cfg["volume_factor_tolerance"] <= p*v <= cfg["volume_factor_tolerance"]
        if i == level and not matches:
            refs = level_references(bars) if callable(level_references) else level_references
            decision = level_decision(bars, i, refs, cfg)
            levels.append(dict(**row, **decision))
            action, reason, applied = decision["action"], decision["reason"], decision["applied_factor"]
        else:
            action, applied = "exclude_return", 1.
            if not agrees:
                reason = "missing or mismatched documented terms"
            elif bars.exchange.iat[i-1] != bars.exchange.iat[i] or not same_basis.iat[i]:
                reason = "exchange or price basis changed"
            elif bars.bad_price.iloc[i-1:i+1].any():
                reason = "invalid OHLC endpoint"
            else:
                action, reason, applied = "rescale", "matched documented terms", known
                factors[i] = known
            if i == level:
                # A dated corporate action gets one decision and one adjustment.
                levels.append(dict(**row, action=action, reason=reason, applied_factor=applied,
                                   volume_multiplier=1/applied))
        bars.loc[i, "excluded_return"] = action == "exclude_return"
        if large.iat[i] or flagged:
            events.append(dict(**row, opposite_volume=opposite, similar_factor=similar, action=action,
                               applied_factor=applied, subject=subjects, reason=reason,
                               ex_dates=" | ".join(str(a.date.date()) for a in matches),
                               terms_factor=known, large_move=large.iat[i],
                               source_url=" | ".join(a.url for a in matches)))
    # Share actions change units. A vendor price correction stops at the edge
    # of its own feed and changes volume only if the archive confirms that step.
    boundary = ~same_basis | bars.exchange.ne(bars.exchange.shift()) | bars.excluded_return
    share_factor = _history_factors(factors, boundary)
    bars["history_price_factor"] = share_factor
    bars["volume"] = bars.volume.div(share_factor)
    if levels and not calendar.get(level) and levels[0]["action"] == "rescale":
        event = levels[0]
        source_boundary = boundary | bars.source.ne(bars.source.shift())
        groups = source_boundary.cumsum()
        earlier = (bars.index < level) & groups.eq(groups.iat[level])
        bars.loc[earlier, "history_price_factor"] *= event["applied_factor"]
        bars.loc[earlier, "volume"] *= event["volume_multiplier"]
        factors[level] = event["applied_factor"]
    bars[OHLC] = bars[OHLC].mul(bars.history_price_factor, axis=0)
    bars["adjusted_close_below_one"] |= bars.history_price_factor.ne(1) & bars.close.lt(1)
    # Compare the two observations on the basis at this event. A later
    # rescaling confined to one feed cannot create a historical jump here.
    ratio = ratio / factors
    bars["extreme_jump"] = ratio.sub(1).abs().gt(cfg["extreme_return"])
    invalid_return = bars.bad_price | bars.bad_price.shift(fill_value=False) | bars.excluded_return
    bars["observed_return"] = ratio.sub(1).mask(invalid_return)
    bars["clean_return"] = bars.observed_return.mask(bars.price_link_unverified)
    changed = bars.close.ne(bars.close.shift()) | bars.break_end
    run = bars.groupby(changed.cumsum(), sort=False).cumcount() + 1
    bars["stale_price"] = run.ge(cfg["stale_sessions"])
    return QualityResult(bars, removed, events, checks, levels)


def clean_asof(stitched, asof, cfg, **kwargs):
    """Point-in-time the exchange stitching and the data cleaning price view at a decision close."""
    return clean_daily(prices_asof(stitched, asof), cfg, asof=asof, **kwargs).daily


def weekly_bars(daily, asof=RESEARCH_CUTOFF):
    """Completed Saturday–Friday buckets. Preserve the last observed session as date."""
    bars = research_only(daily, cutoff=min(pd.Timestamp(asof).date(), RESEARCH_CUTOFF))
    friday = bars.date + pd.to_timedelta((4 - bars.date.dt.day_of_week) % 7, unit="D")
    grouped = bars.groupby(friday.rename("week_ending"), sort=True)
    weekly = grouped.agg(date=("date", "last"), isin=("isin", "last"), open=("open", "first"),
                         high=("high", "max"), low=("low", "min"), close=("close", "last"),
                         volume=("volume", "sum"), sessions=("date", "size"),
                         bad_price=("bad_price", "any"), excluded_return=("excluded_return", "any"),
                         price_link_unverified=("price_link_unverified", "any"),
                         volume_warmup=("volume_warmup", "any")).reset_index()
    return weekly.loc[weekly.week_ending.dt.date <= min(pd.Timestamp(asof).date(), RESEARCH_CUTOFF)]


def trading_eligibility(dates, instruments, breaks):
    """Convert the data cleaning break ledger to the backtest engine open-time mask on a full session panel.

    Both endpoints are actual observed prices. On a daily panel the engine can
    sell at the first open after each gap, even when membership stays true.
    """
    dates = pd.DatetimeIndex(dates)
    sessions = dates.tz_localize(TZ) if dates.tz is None else dates.tz_convert(TZ)
    if not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Expected unique, increasing market sessions")
    mask = pd.DataFrame(True, index=dates, columns=instruments)
    for row in breaks.itertuples(index=False):
        if row.isin not in mask.columns:
            continue
        ends = pd.DatetimeIndex(pd.to_datetime([row.break_start, row.break_end]))
        ends = ends.tz_localize(TZ) if ends.tz is None else ends.tz_convert(TZ)
        if ends[0] >= ends[1]:
            raise ValueError("Break endpoints must be increasing")
        inside = (sessions > ends[0]) & (sessions < ends[1])
        if not inside.any() and len(sessions) and sessions[0] <= ends[0] < ends[1] <= sessions[-1]:
            raise ValueError("Use the full session calendar, including bars inside the trading break")
        mask.loc[inside, row.isin] = False
    return mask
