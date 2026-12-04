"""The portfolio-rules study event ordering, point-in-time gates and an independent the label grid R comparison."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.backtest import ml_portfolio as m
from src.models.labels import OUTPUT as LABELS


def days(n):
    return pd.bdate_range("2017-01-02", periods=n, tz=m.ZONE)


def plan(isin="A", sector="bank", **changes):
    p = m.Plan(isin, sector, days(1)[0], 0.5, 100., 92., 97., 4., 110.,
               m.DAY_FIELDS.index("wma_50"), True, True, True)
    return replace(p, **changes)


def candles(n):
    bar = dict(open=100., high=102., low=98., close=100., ema_50=95., wma_50=96.,
               buy=m._costs(5).buy["NSE"], sell=m._costs(5).sell["NSE"])
    return np.tile([bar.get(k, 95.) for k in m.DAY_FIELDS], (n, 1))


def advance(book, sessions, bars, signals):
    for i, date in enumerate(sessions):
        book.day(date, i, bars, signals.get(i, []))
    return book.frames()


@pytest.mark.parametrize(("second_open", "hard_low", "ema", "expected", "price"), [
    (90., 89., 95., "stop at open", 90.),
    (115., 99., 95., "next-average close, sold at open", 115.),
    (115., 99., 96., "EMA50 close, sold at open", 115.),  # tie at the breached levels
    (115., 99., 98., "EMA50 close, sold at open", 115.),
])
def test_pending_close_waits_across_missing_bar_and_precedes_gap_target(second_open, hard_low, ema, expected, price):
    ds, a = days(5), candles(5)
    a[1, [m.LO, m.CL, m.EMA]] = [93., 94., ema]
    a[2] = np.nan
    a[3, [m.OP, m.HI, m.LO]] = [second_open, 120., hard_low]
    daily, t = advance(m.Portfolio("none"), ds, {"A": a}, {0: [plan()]})
    assert t[["entry", "exit", "reason"]].iloc[0].tolist() == [ds[1], ds[3], expected]
    assert t.exit_price.iloc[0] == price
    assert daily.equity.iloc[2] == daily.equity.iloc[1]


@pytest.mark.parametrize(("op", "high", "low", "reason", "fill"), [
    (100., 111., 91., "intraday stop touch", 92.),
    (100., 111., 94., "target touch", 110.),
    (90., 101., 89., "stop at open", 90.),
])
def test_entry_session_standing_orders_and_costs(op, high, low, reason, fill):
    a = candles(2)
    a[1, :4] = [op, high, low, op]
    d, t = advance(m.Portfolio("none"), days(2), {"A": a}, {0: [plan()]})
    row = t.iloc[0]
    assert (row.reason, row.exit_price, row.sessions) == (reason, fill, 1)
    assert row.qty == int(1_000_000 // (op * a[1, m.BUY]))
    assert row.sell_credit == pytest.approx(row.qty * fill * a[1, m.SELL] - m._costs(5).dp)
    assert row.r == pytest.approx((row.sell_credit / row.buy_debit - 1) / .04)
    assert d.equity.iloc[-1] == pytest.approx(m.INITIAL_CASH + row.pnl)
    assert d.fully_cash.tolist() == [True, False]


def test_missing_open_and_exhausted_target_do_not_consume_slot():
    bars = {k: candles(3) for k in "ABC"}
    bars["A"][1] = np.nan
    bars["B"][1, m.OP] = 110.
    bars["C"][2, [m.OP, m.HI, m.LO]] = [114., 115., 90.]
    _, trades = advance(m.Portfolio("none", slots=1), days(3), bars, {0: [plan(k) for k in "ABC"]})
    assert trades[["isin", "exit_price", "reason"]].values.tolist() == [["C", 114., "target at open"]]


def test_session_limit_counts_entry_and_market_sessions():
    ds, a = days(61), candles(61)
    a[10:12] = np.nan
    a[-1, m.CL] = 101.
    _, trades = advance(m.Portfolio("none"), ds, {"A": a}, {0: [plan()]})
    assert trades[["exit", "sessions", "exit_price", "reason"]].iloc[0].tolist() == [
        ds[60], 60, 101., "session-limit close"]


def test_position_limits_open_equity_and_intraday_exit_cannot_fund_open():
    ds = days(4)
    bars = {k: candles(4) for k in "ABCDEF"}
    # A exits at the third open. B hits its target later that session.
    bars["A"][2, [m.OP, m.HI]] = [112., 113.]
    bars["B"][2, [m.OP, m.HI]] = [105., 111.]
    book = m.Portfolio("none", slots=3, sector_cap=1)
    signals = {0: [plan("A"), plan("C"), plan("B", "oil")],
               1: [plan("A"), plan("D"), plan("E", "tech"), plan("F", "chem")]}
    daily, trades = advance(book, ds, bars, signals)
    assert daily.positions.tolist() == [0, 2, 2, 2]
    assert [p.plan.isin for p in book.positions] == ["D", "E"]
    assert trades["isin"].tolist() == ["A", "B"]
    open_equity = daily.cash.iloc[1] + (112+105)*trades.qty.iloc[0]
    assert book.positions[0].qty == int((open_equity/3) // (100*bars["D"][2, m.BUY]))
    assert daily.cash.min() >= 0


def test_rules_use_signal_day_and_flag_exception_only_when_needed():
    ds = days(3)
    a = candles(3)
    a[2, m.HI] = 112.
    signal = plan(breadth=False, ad=False, sector_ok=True)
    for rule, expected in [("none", 1), ("breadth", 0), ("ad", 0), ("ad_sector", 1)]:
        _, t = advance(m.Portfolio(rule), ds, {"A": a}, {0: [signal]})
        assert len(t) == expected
        if expected:
            assert not t.ad.iloc[0] and not t.breadth.iloc[0]
            assert t.ad_sector.iloc[0]
            assert bool(t.via_exception.iloc[0]) == (rule == "ad_sector")
    assert plan(ad=True, sector_ok=False).allows("ad_sector")
    assert not plan(ad=False, sector_ok=False).allows("ad_sector")


def test_sector_strict_majority_and_minimum_members():
    counts = np.array([[1, 3, 5], [1, 2, 4], [1, 3, 6], [0, 5, 5], [-1, 5, 5]])
    assert m.sector_pass(counts).tolist() == [True, False, False, False, False]
    votes = m.market_votes(pd.DataFrame({"change": [2., -1., 0., np.nan], "above": [True, False, True, False]}))
    assert votes.sum(axis=0).tolist() == [0., 2., 4.]


def test_signal_tradeability_widening_forecast_and_future_invariance():
    ds = days(7)
    d = pd.DataFrame(candles(7), index=ds, columns=m.DAY_FIELDS)
    d["wma_50"] = 99.  # widen to 97, one signal ATR
    d = d.assign(atr_14=3., atr_pct_50=.0125, pivot_in_forecast_window=False, pp_m_R3=106., ppf_m_R3=107.)
    d.loc[ds[1], "atr_pct_50"] = .01249
    d.loc[ds[2], "atr_14"] = 9.  # exceeds hard-stop risk
    d.loc[ds[3], "pp_m_R3"] = 105.99
    d.loc[ds[4], "pivot_in_forecast_window"] = True
    group = pd.DataFrame({"date": ds, "rider_name": "ema_21", "size_group": "mid"})
    plans = m.signal_plans(group, d, None)
    assert plans.date.tolist() == [ds[i] for i in (0, 4, 5, 6)]
    assert plans.risk.tolist() == [3.]*4
    assert plans.target.tolist() == [106., 107., 106., 106.]
    assert plans.sector.unique().tolist() == ["NIFTY MIDCAP 150"]
    prefix = m.signal_plans(group.iloc[:5], d.iloc[:5], None)
    pd.testing.assert_frame_equal(prefix, plans.loc[plans.date <= ds[4]])


def test_small_real_unconstrained_book_matches_every_t28_r(monkeypatch):
    start, end = m.local_day("2017-01-02"), m.local_day("2017-04-21")
    if not LABELS.exists():
        pytest.skip("the label grid local research artifacts unavailable")
    scores = m.predictions(start, m.local_day("2017-01-06"))
    # Deterministic selection using identifiers only, including repeated signals in held names.
    names = sorted(scores["isin"].unique())[:16]
    scores = scores[scores["isin"].isin(names)]
    sessions = m.calendar(start, end)
    read = m.read_days

    def sample_read(path, columns, start, end, extra=()):
        if path == m.DATA / "universe.parquet":
            extra = [*extra, ("isin", "in", names)]  # market flags do not affect a no-gate book
        return read(path, columns, start, end, extra)

    monkeypatch.setattr(m, "read_days", sample_read)
    bars, plans = m.prepare(sessions, scores, set())
    # Keep the label grid ₹10 lakh per-slot economics, in particular its flat DP debit per sale.
    book = m.Portfolio("none", slots=1000, sector_cap=None, one_per_stock=False, capital=1_000_000_000)
    for i, day in enumerate(sessions):
        book.day(day, i, bars, plans.get(day, ()))
    _, t = book.frames()
    key = ["isin", "date"]
    field = "next_avg__R3__r"
    labels = read(LABELS, ["isin", field], start, scores.date.max(), extra=[("isin", "in", names)])
    expected = scores[key].merge(labels, on=key, validate="1:1")
    check = expected.merge(t.rename(columns={"signal": "date"})[[*key, "r"]], on=key, how="outer",
                           validate="1:1", indicator=True)
    assert len(check) == len(scores) >= 20
    assert check._merge.eq("both").all() and not book.positions
    np.testing.assert_allclose(check.r, check[field], atol=.01, rtol=0)


def test_ranked_plans_use_all_t9_members_each_signal_day(monkeypatch):
    ds = pd.bdate_range("2019-01-02", periods=2, tz=m.ZONE)
    membership = pd.DataFrame([(day, k) for day in ds for k in "ABCDEXYZ"] + [(ds[1], "W")],
                              columns=["date", "isin"])

    def membership_read(path, columns, start, end, extra):
        assert extra == [("in_universe", "==", True)]
        return membership

    monkeypatch.setattr(m, "read_days", membership_read)
    sectors = pd.DataFrame({"isin": list("ABCDEXYZW"), "sector_index": ["bank"]*5 + ["tech"]*4})
    monkeypatch.setattr(m.pd, "read_csv", lambda *args, **kwargs: sectors)

    def stock(isin, sessions, needed, signals):
        d = pd.DataFrame(candles(2), index=sessions, columns=m.DAY_FIELDS)
        # Day one: bank 3:2, market 3:5. Day two: bank 3:2, market 5:4.
        d["change"] = [1 if isin in "ABC" else -1, 1 if isin in "ABCXY" else -1]
        d["above"] = [isin in "ABC", isin in "AB"]
        return d.assign(atr_14=2., atr_pct_50=.02, pivot_in_forecast_window=False, pp_m_R3=115., ppf_m_R3=0.)

    monkeypatch.setattr(m, "get_stock", stock)
    scores = pd.DataFrame([(day, k, 1 if k in "AX" else 2, breadth)
                           for day, breadth in zip(ds, [49.9, 50.]) for k in "XAB"],
                          columns=["date", "isin", "score", "breadth_above_ema50_pct"])
    scores = scores.assign(size_group="large", rider_name="ema_21")
    _, plans = m.prepare(ds, scores, set())
    first, second = (plans[day] for day in ds)
    assert [p.isin for p in first] == ["B", "A", "X"]
    assert [p.allows("ad_sector") for p in first] == [True, True, False]
    assert not any(p.ad or p.breadth for p in first)
    assert all(p.ad and p.breadth and not p.sector_ok for p in second)
    assert list(m.THRESHOLDS.values()) == [30, 30, 50, 60, 60, 60, 60, 60, 60]


def test_cached_rule_resumes_and_counts_once(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "DATA", tmp_path / "data")
    monkeypatch.setattr(m, "RESULTS", tmp_path)
    monkeypatch.setattr(m, "ROOT", tmp_path)
    ds = days(2)
    for key, field in [("PRICE_INDEX", "close"), ("TRI", "tri")]:
        path = tmp_path / f"{key}.parquet"
        dates = ds.insert(0, m.local_day("2016-12-30"))
        pd.DataFrame({"date": dates, field: [99., 100., 101.]}).to_parquet(path)
        monkeypatch.setattr(m, key, path)
    d, t = advance(m.Portfolio("none"), ds, {}, {})
    calls = []
    monkeypatch.setattr(m, "replay", lambda *args: (calls.append(args) or (d, t)))
    args = ["--rule", "none", "--start", "2017-01-02", "--end", "2017-01-03"]
    m.main(args)
    m.main(args)
    assert len(calls) == 1
    assert (tmp_path / "configurations.md").read_text().count("<!-- rules_run:") == 1
    report = (tmp_path / "portfolio_rules.md").read_text()
    assert "0 closed trades" in report and "Missed gains R" in report
    assert not list((tmp_path / "data").rglob("ad_sector"))


def test_position_without_prices_closes_at_last_close_at_session_limit():
    # Prices end after session 20 (delisting); the position must leave at the 60-session limit at its last close,
    # with sell costs, instead of blocking the slot forever.
    ds, a = days(80), candles(80)
    a[20, m.CL] = 99.
    a[21:] = np.nan
    daily, trades = advance(m.Portfolio("none"), ds, {"A": a}, {0: [plan()]})
    row = trades.iloc[0]
    assert (row.exit, row.sessions, row.exit_price, row.reason) == (ds[60], 60, 99., "no price at session limit, last close")
    assert row.sell_credit < row.qty * 99.
    assert daily.positions.iloc[-1] == 0
