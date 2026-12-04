"""Hand-built daily paths. Decisions are dated at the close, executions at the open or standing level."""
from dataclasses import replace

import pandas as pd
import pytest

from src.backtest.simulator import PIVOTS, Settings, simulate
from src.config import RESEARCH_CUTOFF


ENTRY = 100 * 1.0005  # the backtest engine default five basis points of buy slippage
HARD = ENTRY * .94


def candles(prices, instrument="A"):
    frame = pd.DataFrame(prices, columns=["open", "high", "low", "close"], dtype=float)
    frame["date"] = pd.bdate_range("2020-01-02", periods=len(frame))
    frame["instrument"] = instrument
    for col in ("ema_21", "ema_50", "wma_50", "ema_100", "ema_200"):
        frame[col] = 90.
    frame["atr_14"] = 2.
    frame["fake_breakout"] = False
    return frame


FLAT = (100, 101, 99, 100)
LEVELS = (90, 100, 110, 120, 130, 140)


def candidate(bars, row=0, *, levels=LEVELS, rank=1, ma=None):
    signal = bars.iloc[row]
    return dict(date=signal.date, instrument=signal.instrument, rank=rank, initial_ma=ma,
                **dict(zip(PIVOTS, levels, strict=True)))


def run(bars, *signals, cash=10_100, **variants):
    # These hand-built cases use the original 6% hard stop unless a test sets another value.
    settings = replace(Settings.load(), **{"hard_stop_pct": 0.06, **variants})
    return simulate(bars, pd.DataFrame(signals), initial_cash=cash, settings=settings)


def executions(result):
    return list(zip(result.fills.reason, result.fills.open, result.fills.shares))


@pytest.mark.parametrize("open_,low,ref", [(99, 93, HARD), (90, 86, 90), (HARD, HARD, HARD)])
def test_hard_stop_touch_gap_and_fill_ledger(open_, low, ref):
    b = candles([FLAT, FLAT, (open_, open_+1, low, open_)])
    r = run(b, candidate(b))
    assert executions(r) == [("entry", 100, 10), ("hard_stop", ref, -10)]
    buy = 10 * ENTRY
    sale = 10 * ref * .9995
    fee = .001 + 1.18 * (.0000307 + .000001 + 1e-9)
    cash = 10_100 - buy*(1 + fee + .00015) + sale*(1 - fee) - 15.34
    assert r.fills.stt.tolist() == pytest.approx([buy*.001, sale*.001])
    assert list(r.fills.date.dt.date) == list(b.date.dt.date.iloc[1:])
    assert r.bars.equity.tolist() == pytest.approx([10_100, 10_100-buy*(1+fee+.00015)+1000, cash])
    assert r.trades.net_pnl.iloc[0] == pytest.approx(cash-10_100)
    assert r.by_year.loc[2020, "number_of_trades"] == 1


def test_signal_close_and_initial_stop_follows_selected_average_at_close():
    b = candles([(110, 115, 108, 112), (100, 102, 96, 98), (99, 102, 96, 98), (96, 97, 95, 96)])
    b["wma_50"] = [97, 98, 99, 101]
    r = run(b, candidate(b, ma="wma_50"))
    # Entry-day wick below the average and close exactly on it both survive.
    assert executions(r) == [("entry", 100, 10), ("initial_wma_50", 96, -10)]
    assert r.positions.A.tolist() == [0, 10, 10, 0]


@pytest.mark.parametrize("initial", [93, 101])
def test_initial_average_outside_risk_or_above_fill_uses_hard_stop(initial):
    b = candles([FLAT, FLAT, FLAT, (99, 100, 93, 95)])
    b["wma_50"] = [initial, 105, 105, 105]
    assert executions(run(b, candidate(b, ma="wma_50"))) == [
        ("entry", 100, 10), ("hard_stop", HARD, -10)]


@pytest.mark.parametrize("mode,peak,exit_", [
    ("5pct", 105, False), ("5pct", 105.06, True),
    ("6pct", 106, False), ("6pct", 106.06, True),
    ("4atr", 108, False), ("4atr", 108.06, True)])
def test_trail_triggers_on_close_against_actual_entry_and_signal_atr(mode, peak, exit_):
    b = candles([FLAT, (100, 115, 99, peak), (105, 106, 102, 103), FLAT])
    b["ema_21"] = [104, 104, 104, 104]
    b.loc[1:, "atr_14"] = .01
    levels = (80, 90, 110, 122, 130, 140)
    r = run(b, candidate(b, levels=levels), trail_start=mode)
    assert r.fills.reason.tolist() == (["entry", "trail_ema_21"] if exit_ else ["entry"])
    if exit_:
        assert r.fills.open.iloc[-1] == 100


@pytest.mark.parametrize("level,upper", [(101, 111), (111, 121), (121, 131), (131, 141), (141, 151)])
def test_each_pivot_halfway_close_latches_and_strict_breach_exits(level, upper):
    levels = (101, 111, 121, 131, 141, 151)
    halfway = (level+upper)/2
    b = candles([FLAT, (100, halfway+1, 99, halfway), (level, level+1, level-1, level),
                 (level, level, level-1, level-.5), (level-2, level, level-3, level-1)])
    # R3 far, trail-only at R2. Keep 4 ATR out of reach to isolate the ladder.
    b["atr_14"] = 50.
    r = run(b, candidate(b, levels=levels), r2_action="trail_only")
    assert executions(r) == [("entry", 100, 10), ("pivot_ladder", level-2, -10)]
    assert r.positions.A.tolist() == [0, 10, 10, 10, 0]


def test_intraday_high_over_halfway_does_not_advance_ladder():
    b = candles([FLAT, (100, 118, 99, 109), (109, 110, 103, 104), FLAT])
    r = run(b, candidate(b, levels=(95, 105, 115, 125, 135, 145)))
    assert r.fills.reason.tolist() == ["entry"]


@pytest.mark.parametrize("touch,ref", [((112, 120, 111, 119), 120), ((124, 125, 122, 123), 124)])
@pytest.mark.parametrize("prior_low,reason", [(111, "previous_low"), (109, "pivot_ladder")])
def test_r3_touch_or_gap_half_then_highest_closing_stop(touch, ref, prior_low, reason):
    b = candles([FLAT, FLAT, touch, (119, 124, prior_low, touch[2]), (116, 117, 107, 108),
                 (105, 109, 104, 105)])
    # First close exactly on yesterday's low survives. The next close of 108
    # breaches both yesterday's low and the latched R2 of 110.
    r = run(b, candidate(b))
    assert executions(r) == [("entry", 100, 10), ("R3", ref, -5), (reason, 105, -5)]


def test_previous_low_requires_both_target_and_four_atr_and_does_not_ratchet():
    b = candles([FLAT, FLAT, (118, 120, 116, 119), (116, 117, 112, 114),
                 (115, 126, 113, 125), (117, 120, 110, 115), (114, 116, 110, 112),
                 (112, 114, 109, 109.5), FLAT])
    b["atr_14"] = 6.
    # Ladder would otherwise dominate; a wide interval above R3 puts its midpoint beyond 125.
    levels = (80, 90, 100, 120, 150, 180)
    r = run(b, candidate(b, levels=levels))
    assert executions(r) == [("entry", 100, 10), ("R3", 120, -5), ("previous_low", 100, -5)]


def test_runner_switches_from_ema_to_previous_low_and_keeps_the_50_ema():
    b = candles([FLAT, FLAT, (112, 120, 110, 119), (118, 119, 115, 117),
                 (115, 117, 110, 114), FLAT])
    b["ema_21"] = [98, 98, 115, 118, 117, 100]
    b.loc[4, "ema_50"] = 116
    # After R3 and four ATR the close of 117 survives the 21 EMA of 118.
    # The following close breaches both the prior low (115) and the 50 EMA (116).
    r = run(b, candidate(b, ma="ema_21"))
    assert executions(r) == [("entry", 100, 10), ("R3", 120, -5), ("ema_50", 100, -5)]
    assert r.positions.A.tolist() == [0, 10, 5, 5, 5, 0]


@pytest.mark.parametrize("mode,threshold", [
    ("5pct", ENTRY * 1.05), ("6pct", ENTRY * 1.06), ("4atr", ENTRY + 8)])
def test_close_exactly_at_trail_threshold_activates_it(mode, threshold):
    b = candles([FLAT, (100, 109, 99, threshold), (103, 106, 101, 102), FLAT])
    b["ema_21"] = 103.
    assert executions(run(b, candidate(b), trail_start=mode)) == [
        ("entry", 100, 10), ("trail_ema_21", 100, -10)]


@pytest.mark.parametrize("distance,action,reason,count", [
    (.20, "book_half", "R2", 5), (.25, "book_half", "R3", 5),
    (.30, "book_half", "R3", 5), (.20, "trail_only", "previous_low", 10)])
def test_r3_distance_variants_r2_booking_or_trailing(distance, action, reason, count):
    levels = (80, 90, 110, ENTRY*1.25, 150, 170)
    b = candles([FLAT, FLAT, (106, 111, 105, 110), (115, 126, 113, 120),
                 (115, 118, 110, 112), (108, 110, 107, 109)])
    r = run(b, candidate(b, levels=levels), r3_too_far_pct=distance, r2_action=action)
    assert r.fills.reason.iloc[1] == reason and r.fills.shares.iloc[1] == -count
    if reason == "R2":
        assert r.fills.open.iloc[1] == 110
    if reason == "R3":
        assert r.fills.open.iloc[1] == levels[3]
    if action == "trail_only":
        assert r.fills.open.iloc[1] == 108


@pytest.mark.parametrize("levels,expected", [
    ((78, 91, 103, 128, 153, 178), [("trail_ema_21", 100, -10)]),
    ((97, 99, 100, 103, 106, 109), [("R3", 103, -5)]),
])
def test_early_target_starts_ema_at_substitute_r2(levels, expected):
    b = candles([FLAT, FLAT, (101, 103, 100, 101), FLAT])
    b["ema_21"] = 102.
    # Neither the 6% threshold nor four ATR has been met by any close.
    r = run(b, candidate(b, levels=levels), trail_start="6pct", r2_action="trail_only")
    assert executions(r) == [("entry", 100, 10), *expected]


@pytest.mark.parametrize("low,breach", [(102, 101), (99, 100)])
def test_fake_books_once_at_the_close_and_rest_uses_higher_of_entry_and_day_low(low, breach):
    b = candles([FLAT, FLAT, (104, 106, low, 105), (106, 108, 99, 105),
                 (103, 104, 98, breach), (97, 99, 96, 98)])
    b.loc[[2, 3], "fake_breakout"] = True
    r = run(b, candidate(b))
    assert executions(r) == [("entry", 100, 10), ("fake_breakout", 105, -5), ("fake_floor", 97, -5)]
    later = run(b, candidate(b), fake_breakout_fill="next_open")        # the variant books at the next open
    assert executions(later) == [("entry", 100, 10), ("fake_breakout", 106, -5), ("fake_floor", 97, -5)]


def test_highest_close_stop_wins_and_full_exit_supersedes_fake_booking():
    b = candles([FLAT, FLAT, (106, 109, 104, 108), (105, 106, 99, 101), FLAT])
    b["ema_21"] = [90, 90, 103, 103, 103]
    b["ema_50"] = [90, 90, 99, 104, 104]
    b.loc[3, "fake_breakout"] = True
    r = run(b, candidate(b))
    assert executions(r) == [("entry", 100, 10), ("ema_50", 100, -10)]


def test_fake_and_target_share_one_half_and_an_odd_runner_stays_long():
    b = candles([FLAT, FLAT, (105, 108, 103, 106), (125, 126, 124, 125), (125, 126, 124, 125)])
    b.loc[[2, 3], "fake_breakout"] = True
    r = run(b, candidate(b), cash=9_100)
    assert executions(r) == [("entry", 100, 9), ("fake_breakout", 106, -4)]      # booked at day 2's close
    assert r.positions.A.iloc[-1] == 5


def test_fake_signal_after_target_sets_runner_floor_without_another_sale():
    b = candles([FLAT, FLAT, (116, 120, 115, 119), (123, 127, 122, 125),
                 (124, 126, 116, 119), (118, 119, 116, 117)])
    b.loc[3, "fake_breakout"] = True
    b = b.rename(columns={"fake_breakout": "fake_breakout_day"})
    # Keep four ATR out of reach, so the fake floor (122) wins over R3 (120).
    b["atr_14"] = 10.
    sig = {**candidate(b), "atr_14": 1, "universe": False, "low": 200}
    assert executions(run(b, sig)) == [
        ("entry", 100, 10), ("R3", 120, -5), ("fake_floor", 118, -5)]


def test_both_intraday_levels_hit_adverse_first_even_on_entry_session():
    b = candles([FLAT, (100, 130, 92, 124)])
    assert executions(run(b, candidate(b))) == [("entry", 100, 10), ("hard_stop", HARD, -10)]


def test_observed_target_gap_before_stop_charges_dp_only_once():
    b = candles([FLAT, FLAT, (123, 125, 91, 92)])
    b["exchange"] = ["BSE", "BSE", "NSE"]
    r = run(b, candidate(b))
    assert executions(r) == [("entry", 100, 10), ("R3", 123, -5), ("hard_stop", HARD, -5)]
    assert r.fills.dp.tolist() == pytest.approx([0, 15.34, 0])
    assert r.fills.exchange_fee.iloc[0] == pytest.approx(10*ENTRY*.0000375)
    assert r.fills.exchange_fee.iloc[1] == pytest.approx(5*123*.9995*.0000307)
    assert r.metrics["total_cost"] == pytest.approx(
        -sum(r.fills.shares * r.fills.open) - r.trades.net_pnl.iloc[0])


def test_breaks_carry_marks_ignore_synthetic_candles_and_retain_pending_exits():
    b = candles([FLAT, FLAT, (100, 102, 98, 101), (1, 900, .1, 1), (2, 3, 1, 2), FLAT, FLAT])
    b["trading_eligible"] = [True]*3+[False]+[True]*3
    b["bad_price"] = [False]*4+[True]+[False]*2
    held = run(b, candidate(b))
    assert held.positions.A.tolist() == [0, 10, 10, 10, 10, 10, 10]
    assert held.bars.equity.iloc[2:5].nunique() == 1
    b.loc[2, "ema_50"] = 102
    sold = run(b, candidate(b))
    assert executions(sold) == [("entry", 100, 10), ("ema_50", 100, -10)]
    assert sold.fills.date.iloc[-1].date() == b.date.iloc[5].date()
    assert run(b, candidate(b, 2)).fills.empty


def test_equal_slots_rank_order_cash_idle_and_no_intraday_recycling():
    frames = [candles([FLAT]*4, chr(65+i)) for i in range(12)]
    sig = [candidate(b, rank=12-i) for i, b in enumerate(frames)]
    frames[-1].loc[2, "low"] = 93  # L stops after today's open
    sig.extend([candidate(frames[0], 1), candidate(frames[1], 2)])
    b = pd.concat(frames, ignore_index=True)
    r = run(b, *sig)
    assert r.fills.instrument.iloc[:10].tolist() == list("LKJIHGFEDC")
    assert r.fills.shares.iloc[:10].tolist() == [10]*10
    assert r.positions.iloc[2].sum() == 90
    # At this open NAV is 10,006.80. Ten new shares cost over 1,001
    # including slippage and fees, above the 1,000.68 slot budget.
    assert r.bars.equity.iloc[2] == pytest.approx(10_006.80, abs=.005)
    assert r.positions.B.iloc[3] == 9 and r.positions.A.eq(0).all()
    assert (r.positions >= 0).all().all() and (r.bars.cash >= 0).all()
    flat = run(b)
    assert flat.bars.cash.eq(10_100).all() and flat.bars.equity.eq(10_100).all()
    assert flat.metrics["total_cost"] == 0 and flat.metrics["turnover"] == 0


def test_universe_eligibility_at_signal_and_open_and_pending_exit_on_gap():
    b = candles([FLAT]*5)
    b["universe"] = [False, True, True, False, True]
    r = run(b, *(candidate(b, i) for i in range(4)))
    assert executions(r) == [("entry", 100, 10), ("universe", 100, -10)]
    assert r.positions.A.tolist() == [0, 0, 10, 0, 0]
    b.loc[1, "universe"] = False
    assert run(b, candidate(b, 2)).fills.empty


def test_shared_average_and_atr_fallback_and_future_prefix_invariance():
    # Constant warm-up candles give SMA-seeded EMA50=100 and Wilder ATR=2.
    b = candles([FLAT]*52+[(100, 101, 98, 99), (98, 99, 97, 98)])
    b = b.drop(columns=["ema_21", "ema_50", "wma_50", "ema_100", "ema_200", "atr_14"])
    sig = candidate(b, row=49)
    prefix = run(b.iloc[:52], sig, trail_start="4atr")
    future = run(b, sig, trail_start="4atr")
    assert executions(future) == [("entry", 100, 10), ("ema_50", 98, -10)]
    pd.testing.assert_frame_equal(future.bars.iloc[:52], prefix.bars)
    pd.testing.assert_frame_equal(future.positions.iloc[:52], prefix.positions)
    pd.testing.assert_frame_equal(future.fills.iloc[:1], prefix.fills)


def test_holdout_is_filtered_before_validation_and_execution():
    b = candles([FLAT]*4)
    end = pd.Timestamp(RESEARCH_CUTOFF, tz="Asia/Kolkata") + pd.Timedelta(days=1)
    b["date"] = pd.date_range(end=end, periods=4).tz_convert("UTC")
    b.loc[3, "open"] = -1
    r = run(b, candidate(b, 0), {**candidate(b, 3), "R3": -999})
    assert len(r.bars) == 3 and r.bars.index[-1].date() == RESEARCH_CUTOFF
    assert r.fills.reason.tolist() == ["entry"]


def test_one_share_partial_and_unaffordable_entry():
    b = candles([FLAT, FLAT, (120, 121, 119, 120), (90, 91, 89, 90)])
    assert executions(run(b, candidate(b), cash=1_010)) == [
        ("entry", 100, 1), ("hard_stop", 90, -1)]
    assert run(b, candidate(b), cash=1_000).fills.empty


def test_delivery_fee_cannot_leave_an_unfunded_account():
    b = candles([FLAT, FLAT, (1, 2, 1, 1)])
    with pytest.raises(ValueError, match="Insufficient cash"):
        run(b, candidate(b), cash=101, slots=1)


def test_missing_rank_in_nullable_candidate_table_is_rejected():
    b = candles([FLAT, FLAT])
    signals = pd.DataFrame([candidate(b)])
    signals["rank"] = pd.array([pd.NA], dtype="Int64")
    with pytest.raises(ValueError, match="positive finite candidate ranks"):
        simulate(b, signals, initial_cash=10_100)


def test_sector_cap_skips_a_fifth_stock_and_keeps_its_slot_in_cash():
    names = list("ABCDEF")
    bars = pd.concat([candles([FLAT, FLAT, FLAT], instrument=n) for n in names], ignore_index=True)
    sigs = [{**candidate(bars[bars.instrument == n].reset_index(drop=True)), "rank": i + 1,
             "group": "IT" if n != "F" else "Pharma"} for i, n in enumerate(names)]
    r = run(bars, *sigs, cash=60_600, slots=10, max_per_group=4)
    bought = [f.instrument for f in r.fills.itertuples() if f.reason == "entry"]
    assert bought == ["A", "B", "C", "D", "F"]               # E would be the 5th IT stock


def test_fixed_close_stop_and_an_8pct_hard_stop():
    b = candles([FLAT, FLAT, (99, 100, 95, 96), (96, 97, 95, 96)])
    sig = {**candidate(b), "stop_fixed": 97.0}
    r = run(b, sig, hard_stop_pct=0.08)
    assert executions(r) == [("entry", 100, 10), ("initial_fixed", 96, -10)]   # close 96 < 97 -> sell at next open
    held = candles([FLAT, FLAT, (99, 100, 93, 99), FLAT])                     # low 93 stays above the 8% stop
    assert executions(run(held, candidate(held), hard_stop_pct=0.08)) == [("entry", 100, 10)]
    deep = candles([FLAT, FLAT, (99, 100, 91, 93), FLAT])                     # low 91 breaks it intraday
    assert executions(run(deep, candidate(deep), hard_stop_pct=0.08)) == [
        ("entry", 100, 10), ("hard_stop", pytest.approx(ENTRY * 0.92), -10)]
