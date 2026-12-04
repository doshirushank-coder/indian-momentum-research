import numpy as np
import pandas as pd
import pytest

from src.strategies.momentum_setup import SETTINGS as _DEFAULT, plan

SETTINGS = {**_DEFAULT, "stop_mode": "base", "hard_stop": 0.06}   # original 6% rules in these tests


def row(**over):
    base = dict(close=100.0, ema_10=99.0, ema_14=98.5, ema_21=98.0, wma_50=95.0, ema_50=93.0, ema_100=88.0, ema_200=80.0,
                bars_since_wma_ema_cross=np.nan, pivot_in_forecast_window=False, pivot_expansion=False,
                channel_valid=True, channel_lower=98.5, channel_position=0.1, rider="ema_21",
                up_down_volume_ratio=1.6, spike_recent=False, strong_red_last_20=False, atr_14=2.0)
    for name, v in zip(["P", "R1", "R2", "R3", "R4", "R5"], [97, 105, 110, 120, 130, 140]):
        base[f"pp_m_{name}"] = v; base[f"ppf_m_{name}"] = v + 1
    base.update(over)
    return pd.DataFrame([base])


def test_a_clean_setup_passes_with_the_rider_plan():
    out = plan(row(), SETTINGS).iloc[0]
    assert out.setup_ok and not out.weak
    assert out.initial_ma == "wma_50" and out.stop_level == 95.0         # buy at the 21 EMA, stop below the 50 WMA
    assert out.target == 120 and out.reward_risk == pytest.approx(20 / 5)


def test_each_required_condition_blocks_the_setup():
    assert not plan(row(ema_14=99.5), SETTINGS).iloc[0].setup_ok            # MA stack broken
    assert not plan(row(bars_since_wma_ema_cross=10), SETTINGS).iloc[0].setup_ok
    assert not plan(row(pivot_expansion=True), SETTINGS).iloc[0].setup_ok
    assert not plan(row(channel_lower=90.0, rider=None, pp_m_P=80.0), SETTINGS).iloc[0].setup_ok   # not near support
    far = row(pp_m_R2=103.0, pp_m_R3=150.0, pp_m_R4=160.0, pp_m_R5=170.0)  # R3 > 25% away -> R2 target, RR < 2
    assert not plan(far, SETTINGS).iloc[0].setup_ok and plan(far, SETTINGS).iloc[0].target == 103.0


def test_stop_falls_back_to_the_6pct_hard_stop_and_forecast_pivots_in_the_window():
    out = plan(row(wma_50=90.0, ema_50=89.0, ema_100=85.0, ema_200=80.0), SETTINGS).iloc[0]
    assert out.stop_level == pytest.approx(94.0)                              # 50 WMA more than 6% below
    fc = plan(row(pivot_in_forecast_window=True), SETTINGS).iloc[0]
    assert fc.P == 98 and fc.R3 == 121                                        # forecast levels near month end


def test_weak_grades():
    assert plan(row(channel_position=0.5), SETTINGS).iloc[0].weak              # mid-channel
    assert plan(row(rider="ema_100"), SETTINGS).iloc[0].weak
    assert plan(row(strong_red_last_20=True), SETTINGS).iloc[0].weak
    assert plan(row(up_down_volume_ratio=1.0), SETTINGS).iloc[0].weak         # mixed volume, no spike
    assert not plan(row(up_down_volume_ratio=1.0, spike_recent=True), SETTINGS).iloc[0].weak


def test_variant_a_wide_stop_takes_the_further_of_atr_and_the_next_average():
    wide = {**SETTINGS, "stop_mode": "wide", "hard_stop": 0.08}
    a = plan(row(atr_14=2.0), wide).iloc[0]                 # 1.5 ATR = 97 vs 50 WMA 95: the 50 WMA is further
    assert a.initial_ma == "wma_50" and pd.isna(a.stop_fixed) and a.stop_level == 95.0
    b = plan(row(atr_14=4.0), wide).iloc[0]                 # 1.5 ATR = 94 < 95: the ATR stop is further
    assert pd.isna(b.initial_ma) and b.stop_fixed == pytest.approx(94.0) and b.stop_level == pytest.approx(94.0)
    c = plan(row(atr_14=8.0), wide).iloc[0]                 # 1.5 ATR = 88: beyond the 8% cap -> 92
    assert c.stop_level == pytest.approx(92.0)
    d = plan(row(rider="ema_50", channel_lower=93.5, pp_m_P=93.5), wide).iloc[0]    # 50 EMA entry -> stop 50 EMA
    assert d.initial_ma == "ema_50"
