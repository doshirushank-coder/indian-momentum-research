"""The liquidity universe: synthetic panels for the "Done when" checks (a)-(g), bands and the band filter."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.universe.liquidity import (UniverseConfig, band_excluded, calibrate, infer_band, liquidity,
                                    membership, percentile_rank, universe)

DATES = pd.bdate_range("2020-01-01", periods=40, tz="Asia/Kolkata")
CFG = UniverseConfig(entry_inr=300, exit_inr=200, floor_inr=50, window_sessions=5, min_history_rows=5,
                     active_sessions=3, include_sme=False, unknown_segment_is_sme=False,
                     band_lookback_sessions=10, band_min_hits=2)


def panels(tv: dict, *, sme=None, migration=None, returns=None, prev_close=None, ttt=None):
    traded = pd.DataFrame(tv, index=DATES, dtype=float)
    has = traded.notna()
    blank = pd.DataFrame(np.nan, index=DATES, columns=traded.columns)
    return dict(traded_value=traded, has_row=has,
                is_sme=sme if sme is not None else pd.DataFrame(False, index=DATES, columns=traded.columns),
                migration=migration if migration is not None else pd.Series(dtype="datetime64[ns, Asia/Kolkata]"),
                returns=returns if returns is not None else blank,
                prev_close=prev_close if prev_close is not None else pd.DataFrame(100.0, index=DATES, columns=traded.columns),
                trade_to_trade=ttt if ttt is not None else pd.DataFrame(False, index=DATES, columns=traded.columns))


def base():
    # Five stocks with constant traded value; percentiles 0, .2, .4, .6, .8 by liquidity.
    return {"A": [100.0] * 40, "B": [150.0] * 40, "C": [250.0] * 40, "D": [300.0] * 40, "E": [500.0] * 40}


def run(p, cfg=CFG, ref=None):
    return universe(p, cfg, calibrate_on=ref if ref is not None else DATES[-1])


def test_a_future_data_cannot_change_past_membership():
    p = base()
    member, *_ , cfg = run(panels(p))
    changed = {k: list(v) for k, v in p.items()}
    for k in changed:                      # rewrite everything from day 20 on
        changed[k][20:] = [1.0] * 20
    member2, *_ = universe(panels(changed), cfg)   # same calibrated cut-offs
    pd.testing.assert_frame_equal(member.iloc[:21], member2.iloc[:21])   # day 20 uses data up to day 19


def test_b_hysteresis_entry_and_exit():
    cfg = replace(CFG, entry_percentile=0.8, exit_percentile=0.4)
    idx = DATES[:6]
    # C enters at 0.9, then stays while between exit and entry; B sits between them but never entered.
    pct = pd.DataFrame({"C": [0.9, 0.6, 0.5, 0.45, 0.3, 0.6], "B": [0.6, 0.6, 0.6, 0.6, 0.6, 0.85]}, index=idx)
    liq = pd.DataFrame(1_000.0, index=idx, columns=pct.columns)
    member = membership(pct, liq, pd.DataFrame(True, index=idx, columns=pct.columns), cfg)
    assert member["C"].tolist() == [True, True, True, True, False, False]   # leaves below exit; needs entry again
    assert member["B"].tolist() == [False] * 5 + [True]


def test_c_rupee_floor_always_applies():
    member, *_ , cfg = run(panels(base()))
    assert member["E"].iloc[-1]
    high_floor = replace(cfg, floor_inr=600, exit_inr=600, entry_inr=600)
    member2, *_ = universe(panels(base()), high_floor)
    assert not member2.any().any()


def test_d_reference_cutoffs_reproduce_rupee_levels_within_one_rank():
    p = base()
    member, liq, pct, pop, band, cfg = run(panels(p))
    ref = DATES[-1]
    row = liq.loc[ref].where(pop.loc[ref]).dropna()
    entered = pct.loc[ref] >= cfg.entry_percentile - 1e-12
    # Every stock with liquidity >= ₹300 clears the entry percentile; the next one below does not.
    assert entered[row[row >= 300].index].all() and not entered[row[row < 300].index].any()
    assert calibrate(liq, pop, ref, cfg) == (cfg.entry_percentile, cfg.exit_percentile)
    assert cfg.reference_date == ref.date()


def test_e_delisted_stock_stays_in_ranking_until_it_stops_trading():
    p = base()
    p["E"] = [500.0] * 25 + [None] * 15     # stops trading after day 24
    member, liq, pct, pop, band, cfg = run(panels(p), ref=DATES[10])
    assert pop["E"].iloc[25] and pop["E"].iloc[27]      # still ranked within `active_sessions`
    assert not pop["E"].iloc[28] and not member["E"].iloc[28]


def test_f_sme_out_by_default_and_enters_on_migration_date_with_sme_history():
    p = base()
    sme = pd.DataFrame(False, index=DATES, columns=list(p))
    sme.loc[DATES[:20], "E"] = True                     # SME until day 19, main board from day 20
    migration = pd.Series({"E": DATES[20]})
    member, liq, pct, pop, band, cfg = run(panels(p, sme=sme, migration=migration), ref=DATES[-1])
    assert not member["E"].iloc[:20].any()
    assert member["E"].iloc[20]                          # SME-period volume counts: eligible on day 20
    with_sme = replace(cfg, include_sme=True)
    member2, *_ = universe(panels(p, sme=sme, migration=migration), with_sme)
    assert member2["E"].iloc[10]


def test_g_window_continuous_across_bse_to_nse_switch():
    # One ISIN, BSE rows then NSE rows (the exchange stitching): the panel is continuous, so a stock whose BSE
    # history qualifies is in the universe on its first NSE day (day 20) without any warm-up.
    p = base()
    p["E"] = [500.0] * 40                               # days 0-19 BSE, 20+ NSE: same ISIN column
    member, *_ = run(panels(p))
    assert member["E"].iloc[20] and member["E"].iloc[19]


def test_band_inference_uses_past_data_only_and_trade_to_trade_series():
    returns = pd.DataFrame(0.0, index=DATES, columns=["X", "Y", "Z"])
    returns.loc[DATES[[3, 6]], "X"] = [0.02, -0.02]      # two closes at exactly ±2%, nothing larger
    returns.loc[DATES[[3, 6]], "Y"] = [0.05, 0.05]
    returns.loc[DATES[8], "Y"] = 0.08                     # a bigger move: not a 5% band
    ttt = pd.DataFrame(False, index=DATES, columns=returns.columns)
    ttt.loc[DATES[10]:, "Z"] = True
    band = infer_band(returns, pd.DataFrame(100.0, index=DATES, columns=returns.columns), ttt, CFG)
    assert np.isnan(band["X"].iloc[6]) and band["X"].iloc[7] == 2      # known only after day 6's close
    assert np.isnan(band["Y"].iloc[9])
    assert np.isnan(band["Z"].iloc[10]) and band["Z"].iloc[11] == 5


def test_band_filter_blocks_membership_but_keeps_ranking_population():
    p = base()
    returns = pd.DataFrame(0.0, index=DATES, columns=list(p))
    returns.loc[DATES[[3, 6]], "E"] = [0.02, 0.02]
    pan = panels(p, returns=returns)
    off, liq, pct, pop, band, cfg = run(pan)
    on, liq2, pct2, pop2, band2, _ = universe(pan, replace(cfg, exclude_bands=(2,)))
    assert off["E"].iloc[8] and not on["E"].iloc[8]
    pd.testing.assert_frame_equal(pct, pct2)               # cut-offs unchanged by the filter
    assert band_excluded(band, replace(cfg, exclude_bands=(2,)))["E"].iloc[8]


def test_zero_volume_candles_are_not_trading_days():
    p = base()
    traded = pd.DataFrame(p, index=DATES, dtype=float)
    pan = panels(p)
    pan["traded"] = traded.gt(0)           # build: a candle with volume 0 is not a trade
    pan["traded"].loc[DATES[25]:, "E"] = False    # E keeps quoting with zero volume from day 25
    member, liq, pct, pop, band, cfg = run(pan, ref=DATES[10])
    assert pop["E"].iloc[27] and not pop["E"].iloc[28]    # inactive after `active_sessions` without trades


def test_band_larger_move_uses_each_days_own_tolerance():
    returns = pd.DataFrame(0.0, index=DATES, columns=["X"])
    prev = pd.DataFrame(100.0, index=DATES, columns=["X"])
    returns.loc[DATES[[3, 6]], "X"] = [0.02, 0.02]
    returns.loc[DATES[5], "X"] = 0.0215; prev.loc[DATES[5], "X"] = 2.0   # 2.15% at ₹2: within one tick of 2%
    prev.loc[DATES[7]:, "X"] = 10_000.0                                   # later days have a tiny tolerance
    band = infer_band(returns, prev, pd.DataFrame(False, index=DATES, columns=["X"]), CFG)
    assert band["X"].iloc[8] == 2


def test_official_band_overrides_inference_only_where_listed():
    p = base()
    returns = pd.DataFrame(0.0, index=DATES, columns=list(p))
    returns.loc[DATES[[3, 6]], "E"] = [0.02, 0.02]                    # inferred 2% band for E from day 7
    official = pd.DataFrame(np.nan, index=DATES, columns=list(p))
    official.loc[DATES[8], "E"] = 20.0                                # the official file says 20% on day 8
    official.loc[DATES[8], "D"] = 5.0
    member, liq, pct, pop, band, cfg = universe(panels(p, returns=returns), CFG, calibrate_on=DATES[-1],
                                                official_band=official)
    assert band["E"].iloc[7] == 2 and band["E"].iloc[8] == 20 and band["E"].iloc[9] == 2
    assert band["D"].iloc[8] == 5 and np.isnan(band["D"].iloc[9])
    on, *_ = universe(panels(p, returns=returns), replace(cfg, exclude_bands=(2,)), official_band=official)
    assert on["E"].iloc[8] and not on["E"].iloc[9]                     # 20% official: not excluded that day
