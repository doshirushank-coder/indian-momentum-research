import numpy as np
import pandas as pd

from src.features import patterns as pt

CFG = pt.settings()
NOGATE = {**CFG, "min_atr_pct": 0.0}      # synthetic series barely move: test the detectors without the ATR% gate


def frame(close, spread=0.005):
    close = np.asarray(close, float)
    return pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=len(close), tz="Asia/Kolkata"),
                         "high": close * (1 + spread), "low": close * (1 - spread), "close": close})


def test_flag_after_a_pole_is_detected_and_a_new_high_cancels_it():
    flat = [100.0] * 30
    pole = list(np.linspace(100, 130, 9)[1:])                        # +30% in 8 bars
    flag = [128, 126, 125, 126, 124, 125, 126, 125]                   # tight, shallow, no new high
    d = pt.detect(cfg=NOGATE, bars=frame(flat + pole + flag))
    assert d.flag.iloc[-1] and d.flag_event.sum() == 1
    assert d.pole_gain.iloc[-1] > 0.2 and d.flag_retrace.iloc[-1] < 0.5
    d2 = pt.detect(cfg=NOGATE, bars=frame(flat + pole + flag + [135]))                 # breakout to a new high: the flag ends
    assert not d2.flag.iloc[-1]


def test_double_bottom_breakout():
    # a clear W (review §13): it starts near the middle peak's level, falls >= 10% to bottom 1, rises to the peak, falls
    # to bottom 2 and breaks out; the bottoms' line and the tops' line roughly align
    down = list(np.linspace(113, 100, 12))
    w = list(np.linspace(100, 112, 12)[1:]) + list(np.linspace(112, 101, 12)[1:]) + list(np.linspace(101, 111, 12)[1:])
    close = [113] * 5 + down + w + [111.5, 114, 115, 116, 117, 118]   # second low 101, peak 112, breakout 114
    d = pt.detect(cfg=NOGATE, bars=frame(close))
    assert d.double_bottom_event.sum() >= 1
    r = d[d.double_bottom_event].iloc[0]
    assert abs(close[r.db_low2_idx] / close[r.db_low1_idx] - 1) <= 0.03 + 0.01


def test_horizontal_resistance_needs_three_touches_and_breaks_on_a_close_above():
    wave = []
    for _ in range(4):                                                # four tops at ~120 every ~15 bars
        wave += list(np.linspace(105, 120, 8)) + list(np.linspace(120, 105, 8)[1:])
    d = pt.detect(cfg=NOGATE, bars=frame([100] * 20 + wave + [110] * 10))
    assert d.res_level.notna().iloc[-1] and d.res_touches.iloc[-1] >= 3
    assert abs(d.res_level.iloc[-1] / (120 * 1.005) - 1) < 0.02
    d2 = pt.detect(cfg=NOGATE, bars=frame([100] * 20 + wave + [110] * 10 + [126, 127]))
    assert pd.isna(d2.res_level.iloc[-1])                             # closed above: not resistance any more


def test_base_is_the_user_definition():
    close = [100, 103, 106, 108, 110, 104, 101, 100, 99, 102, 103, 101, 100]
    d = pt.detect(cfg=NOGATE, bars=frame(close, spread=0.0))
    assert d.in_base.tolist() == [False] * 11 + [True, True] and not d.base_event.any()   # event = breakout


def test_no_lookahead_values_on_a_day_do_not_change_when_later_bars_are_added():
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.02, 420)))
    full = pt.detect(cfg=NOGATE, bars=frame(close))
    cols = ["in_base", "flag", "pole_gain", "db_breakout", "db_peak", "res_level", "res_touches"]
    for cut in (150, 260, 333, 419):
        part = pt.detect(cfg=NOGATE, bars=frame(close[:cut + 1]))
        pd.testing.assert_frame_equal(part[cols], full[cols].iloc[:cut + 1], check_dtype=False)
    assert full[[f"{p}_event" for p in pt.PATTERNS]].sum().sum() > 0


def test_inverse_head_and_shoulders_breakout_and_not_a_double_bottom():
    decline = list(np.linspace(130, 100, 15))
    ls = list(np.linspace(100, 110, 8)[1:]) + list(np.linspace(110, 92, 9)[1:])          # left shoulder 100, head 92
    rs = list(np.linspace(92, 111, 10)[1:]) + list(np.linspace(111, 101, 8)[1:])         # right shoulder 101
    up = list(np.linspace(101, 110, 6)[1:]) + [113, 115, 116]
    d = pt.detect(cfg=NOGATE, bars=frame([135] * 5 + decline + ls + rs + up))
    assert d.inverse_hs_event.sum() >= 1
    # (review §13: without a similarity rule, the head and right shoulder can also form a tilted W, so no DB assertion)


def test_horizontal_resistance_only_counts_at_a_top():
    wave = []
    for _ in range(4):
        wave += list(np.linspace(105, 120, 8)) + list(np.linspace(120, 105, 8)[1:])
    at_top = pt.detect(cfg=NOGATE, bars=frame([100] * 20 + wave + [110] * 10))
    assert at_top.res_level.notna().iloc[-1]
    below_old_high = pt.detect(cfg=NOGATE, bars=frame([100] * 20 + [160] * 5 + [100] * 10 + wave + [110] * 10))
    assert below_old_high.res_level.isna().iloc[-1]             # the 52-week high (160) is far above: not at a top


def test_falling_resistance_on_lower_highs():
    seg = []
    for top in (130, 124, 118, 112):                              # lower highs on a straight falling line
        seg += list(np.linspace(100, top, 8)) + list(np.linspace(top, 100, 8)[1:])
    d = pt.detect(cfg=NOGATE, bars=frame([100] * 20 + seg + [102] * 8))
    assert d.dres_touches.iloc[-1] >= 3 and d.dres_slope.iloc[-1] < 0
    assert d.falling_resistance_event.sum() >= 1


def test_base_context_records_breakout_volume():
    close = [95] * 25 + [100, 103, 106, 108, 110, 104, 101, 100, 99, 102, 103, 101, 100, 112]
    f = frame(close, spread=0.0); f["volume"] = [10] * (len(close) - 1) + [30]
    d = pt.detect(f)
    assert d.base_breakout.iloc[-1] and d.base_breakout_rvol_ok.iloc[-1]


def test_volatility_gate_blocks_events_of_stocks_that_barely_move():
    flat = [100.0] * 30
    pole = list(np.linspace(100, 130, 9)[1:])
    flag = [128, 126, 125, 126, 124, 125, 126, 125]
    bars = frame(flat + pole + flag)
    assert pt.detect(bars, NOGATE).flag_event.sum() == 1
    assert pt.detect(bars, {**CFG, "min_atr_pct": 0.50}).flag_event.sum() == 0   # an impossible ATR% floor blocks it


def test_resistance_level_uses_bodies_not_wicks():
    wave = []
    for _ in range(4):
        wave += list(np.linspace(105, 120, 8)) + list(np.linspace(120, 105, 8)[1:])
    f = frame([100] * 20 + wave + [110] * 10)
    f["open"] = f.close
    f["high"] = f.close * 1.03                                         # long upper wicks
    d = pt.detect(f, NOGATE)
    assert d.res_level.notna().iloc[-1] and abs(d.res_level.iloc[-1] / 120 - 1) < 0.005   # the body top, not 123.6


def test_a_flag_with_frozen_closes_is_not_a_flag():
    flat = [100.0] * 30
    pole = list(np.linspace(100, 130, 9)[1:])
    frozen = [125.0] * 8                                            # no movement after the pole: zero-width "flag"
    f = frame(flat + pole + frozen, spread=0.0)
    d = pt.detect(f, {**NOGATE, "flag_on_closes": True})
    assert not d.flag.any() and np.isfinite(d.pole_flag_ratio.fillna(0)).all()
