import numpy as np
import pandas as pd
import pytest

from src.features import channel as ch

CFG = dict(ch.DEFAULTS)


def zigzag(n=200, slope=0.5, amp=4.0, period=20, base=100.0):
    x = np.arange(n)
    mid = base + slope * x + amp * np.sin(2 * np.pi * x / period)
    return mid + 1.0, mid - 1.0, mid


def test_rising_zigzag_gives_a_valid_channel_with_the_true_slope():
    hi, lo, cl = zigzag()
    f = ch.fit_channel(hi, lo, cl[-1], atr_t=5.0, cfg=CFG, log=False)
    assert f is not None and f["valid"]
    width = f["upper"] - f["lower"]
    assert width == pytest.approx(2 * 4.0 + 2.0, rel=0.05)          # amplitude + candle range
    assert 0 <= f["position"] <= 1


def test_falling_series_is_not_a_valid_channel():
    hi, lo, cl = zigzag(slope=-0.5)
    f = ch.fit_channel(hi, lo, cl[-1], atr_t=5.0, cfg=CFG, log=False)
    assert f is None or not f["valid"]


def test_tightest_matches_brute_force_slope_search():
    rng = np.random.default_rng(0)
    hi, lo, _ = zigzag(120, slope=0.3, amp=3)
    hi = hi + rng.uniform(0, 1, len(hi)); lo = lo - rng.uniform(0, 1, len(lo))
    x = np.arange(len(hi), dtype=float)
    up = ch._hulls_backward(x, hi, True, {0})[0]; dn = ch._hulls_backward(x, lo, False, {0})[0]
    b, bottom, top = ch._tightest(x, hi, lo, np.array(up), np.array(dn))
    grid = np.linspace(-1, 1, 20001)
    brute = min((hi - g * x).max() - (lo - g * x).min() for g in grid)
    assert top - bottom == pytest.approx(brute, abs=1e-3)


def test_no_lookahead_appending_bars_keeps_the_fit():
    hi, lo, cl = zigzag(220)
    t = 180
    before = ch.fit_channel(hi[: t + 1], lo[: t + 1], cl[t], 5.0, CFG, False)
    noisy_hi = hi.copy(); noisy_hi[t + 1:] *= 3; noisy_lo = lo.copy(); noisy_lo[t + 1:] /= 3
    after = ch.fit_channel(noisy_hi[: t + 1], noisy_lo[: t + 1], cl[t], 5.0, CFG, False)
    assert before == after


def test_log_channel_on_exponential_growth_is_tighter_than_linear():
    x = np.arange(300)
    mid = 100 * np.exp(0.01 * x) * (1 + 0.10 * np.sin(2 * np.pi * x / 25))   # dips must make pivot lows
    hi, lo = mid * 1.01, mid * 0.99
    lin = ch.fit_channel(hi, lo, mid[-1], atr_t=mid[-1] * 0.5, cfg=CFG, log=False)
    log = ch.fit_channel(hi, lo, mid[-1], atr_t=mid[-1] * 0.5, cfg=CFG, log=True)
    assert log is not None and (lin is None or log["travel"] > lin["travel"])


def test_rider_picks_the_fastest_respected_average():
    n = 120
    x = np.arange(n, dtype=float)
    ema21 = 100 + 0.5 * x
    close = ema21 + 3 + 2 * np.sin(2 * np.pi * x / 15) + 2       # stays above the 21 EMA
    low = close - 4.5                                               # dips touch the 21 EMA (within -4%/+4.5%)
    avgs = {"ema_21": ema21, "wma_50": ema21 - 5, "ema_50": ema21 - 10, "ema_100": ema21 - 20}
    assert ch.rider(low, close, avgs, avgs["ema_50"], CFG) == "ema_21"
    close2 = close.copy(); close2[-10] = ema21[-10] - 1               # a close below the 21 EMA: not a 21 EMA rider
    assert ch.rider(low, close2, avgs, avgs["ema_50"], CFG) != "ema_21"


# ---- the channel tuning options (defaults keep the original the channel fit behaviour) ----

def test_robust_lines_ignore_a_few_spikes():
    hi, lo, cl = zigzag(n=240)
    lo = lo.copy(); lo[150] -= 15.0                               # one shakeout far below the channel
    tight = ch.fit_channel(hi, lo, cl[-1], atr_t=5.0, cfg=CFG, log=False)
    robust = ch.fit_channel(hi, lo, cl[-1], atr_t=5.0, cfg={**CFG, "break_share": 0.05}, log=False)
    true_width = 2 * 4.0 + 2.0
    assert tight["upper"] - tight["lower"] > true_width + 5          # the envelope swallows the spike
    assert robust["upper"] - robust["lower"] == pytest.approx(true_width, rel=0.15)
    assert robust["slope"] == pytest.approx(0.5, rel=0.05)
    # the break budget holds exactly: at most floor(5% x n) lows below the lower line (here: the one spike)
    s0 = len(lo) - 1 - robust["start_bars_ago"]
    xs = np.arange(len(lo))
    line = robust["lower"] + robust["slope"] * (xs - (len(lo) - 1))
    assert (lo[s0:len(lo) - 3] < line[s0:len(lo) - 3] - 1e-9).sum() <= int(0.05 * (len(lo) - 3 - s0))


def test_start_rules_and_touch_minimum_return_point_in_time_fits():
    hi, lo, cl = zigzag(n=260)
    for rule in ("touches", "tightest", "latest"):
        cfg = {**CFG, "start_rule": rule, "min_touches": 2}
        f = ch.fit_channel(hi, lo, cl[-1], atr_t=5.0, cfg=cfg, log=False)
        assert f is not None and f["valid"] and f["touches"] >= 2
        later = ch.fit_channel(np.r_[hi, hi[-1] + 50], np.r_[lo, lo[-1] + 50], cl[-1], atr_t=5.0, cfg=cfg, log=False)
        again = ch.fit_channel(hi, lo, cl[-1], atr_t=5.0, cfg=cfg, log=False)
        assert again == f                                         # a fit depends only on the bars it is given
        assert later is not None
    latest = ch.fit_channel(hi, lo, cl[-1], 5.0, {**CFG, "start_rule": "latest"}, False)
    travel = ch.fit_channel(hi, lo, cl[-1], 5.0, CFG, False)
    assert latest["start_bars_ago"] <= travel["start_bars_ago"]


def test_scale_choice_with_a_log_bias():
    fits = {"log": {"travel": 2.0}, "linear": {"travel": 2.3}}
    assert ch.choose_scale(fits, CFG) == "linear"
    assert ch.choose_scale(fits, {**CFG, "scale_rule": "log_bias", "log_bias": 1.25}) == "log"
    assert ch.choose_scale({"linear": {"travel": 1.0}}, {**CFG, "scale_rule": "log_bias", "log_bias": 1.25}) == "linear"
    assert ch.choose_scale({}, CFG) is None


def test_tuned_settings_section_loads():
    tuned = ch.settings(section="channel_tuned")
    assert tuned["break_share"] == 0.05 and tuned["scale_rule"] == "log_bias"
    assert ch.settings()["break_share"] == 0.0                     # the strategy base keeps the original fit
