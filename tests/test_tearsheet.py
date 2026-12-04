"""Known-answer checks for the frozen-book diagnostics."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.backtest import ml_portfolio as p, tearsheet as t


def test_calendar_compounding_rolling_and_quarters():
    dates = pd.date_range("2000-01-31", periods=37, freq="ME")
    r = pd.Series([.02] + [.01] * 35 + [-.1], index=dates)
    grid, rolling, quarters = t.calendar_stats(r)
    assert grid.loc[2000, "Jan"] == pytest.approx(.02)
    assert grid.loc[2000, "Year"] == pytest.approx(1.02 * 1.01**11 - 1)
    assert pd.isna(grid.loc[2003, "Feb"])
    for n in [12, 36]:
        products = [1.02 * 1.01**(n-1)] + [1.01**n] * (36-n) + [.9 * 1.01**(n-1)]
        assert rolling.loc[n].values == pytest.approx(np.array([min(products), np.median(products), max(products)]) - 1)
    assert quarters.values == pytest.approx([-.1, 1.02 * 1.01**2 - 1])
    daily = pd.Series([110, 99], index=pd.date_range("2020-01-01", periods=2))
    assert t.daily_returns(daily, 100).values == pytest.approx([.1, -.1])
    assert t.compound(t.daily_returns(daily, 100), "ME").iloc[0] == pytest.approx(-.01)
    assert t.annual_growth(pd.Series([100, 110], index=pd.to_datetime(["2020-01-01","2021-01-01"])), 100
                           ) == pytest.approx(1.1**(365.25/366)-1)


def test_drawdowns_ranking_recovery_duration_ulcer():
    dates = pd.date_range("2021-01-01", periods=14)
    equity = pd.Series([100, 90, 100, 80, 100, 70, 100, 60, 100, 50, 100, 40, 100, 30], index=dates)
    dd, ulcer = t.drawdowns(equity, 100)
    assert dd.depth.to_numpy() == pytest.approx([-.7, -.6, -.5, -.4, -.3])
    assert pd.isna(dd.iloc[0].recovery)
    assert list(dd.iloc[1, 1:]) == [dates[i].date() for i in [10, 11, 12]] + [2]
    assert ulcer == pytest.approx(np.sqrt(1.4/14))


def test_tail_losses_and_moments():
    r = pd.Series(np.arange(-50, 51) / 100)
    stats = t.distribution(r)
    assert list(stats.values()) == pytest.approx([0, -1.2, .45, .475, .49, .495])


def test_stationary_bootstrap_matches_explicit_circular_sample():
    r = np.array([-.05, -.01, .03, .12])
    seed = 12
    rng = np.random.default_rng(seed)
    samples = [[] for _ in range(200)]
    while active := [s for s in samples if len(s) < len(r)]:
        lengths = rng.geometric(.5, len(active))
        starts = rng.integers(len(r), size=len(active))
        for sample, length, start in zip(active, lengths, starts):
            count = min(length, len(r) - len(sample))
            sample.extend(r[(start + np.arange(count)) % len(r)])
    def sharpe(x):
        return np.sqrt(252) * np.mean(x) / np.std(x, ddof=1)
    bounds = np.quantile([sharpe(s) for s in samples if np.ptp(s)], [.025, .975])
    assert t.sharpe_interval(r, 200, 2, seed) == pytest.approx([sharpe(r), *bounds])


def test_relative_stats_hac_against_bartlett_sum():
    x = np.tile([-.04, .04, .04, -.04], 4)
    residual = np.tile([-.005, .005, -.005, .005], 4)
    y = .01 + 1.5*x + residual
    # Zero-mean x orthogonal to residual. The intercept's score is residual / n.
    n = len(y)
    meat = residual @ residual + 2 * sum((1 - k/7) * (residual[k:] @ residual[:-k]) for k in range(1, 7))
    stats = t.relative_stats(pd.Series(y), pd.Series(x))
    te = np.std(y-x, ddof=1) * np.sqrt(12)
    assert list(stats.values()) == pytest.approx([
        n, te, .12/te, .5, 1.5, 1-np.var(residual)/np.var(y), .12/1.5, .01, .01*n/np.sqrt(meat)])


def test_trade_stats_groups_mix_and_percentiles():
    trades = pd.DataFrame({"r": [-2., 0., 2.]*40, "buy_debit": 100.,
                           "pnl": [-20., 0., 50.]*40, "size_group": ["small", "small", "mid"]*40,
                           "entry": pd.Timestamp("2021-06-01")})
    trades.r += .25
    stats = t.trade_stats(trades)
    scale = .25 / np.sqrt(320/119)
    kelly = .1 / (40*(.3**2+.1**2+.4**2)/119)
    assert list(stats.values()) == pytest.approx([120, 10, 40, -1.75, -1.75, np.sqrt(120)*scale,
                                                 10*scale, kelly, kelly/2, kelly/.1])
    assert t.entry_mix(trades, "size_group").loc[2021].to_dict() == pytest.approx({"mid": 1/3, "small": 2/3})


def test_excursions_and_adv_exclude_signal_and_open_exit_range():
    days = pd.date_range("2020-01-01", periods=35)
    trade = SimpleNamespace(entry=days[31], exit=days[33], entry_open=100., exit_price=110.,
                            pnl=10., risk_pct=.1, qty=10, signal=days[30], reason="sold at open")
    bars = pd.DataFrame({"low": [95., 90., 50.], "high": [110., 120., 150.]}, index=days[31:34])
    assert list(t.excursions(trade, bars).values()) == pytest.approx([-.1, .2, -1, 2, .5])
    native = pd.DataFrame({"close": 10., "volume": [1000.]*30 + [9999.]*5}, index=days)
    assert t.participation(trade, native) == pytest.approx(.1)
    assert np.isnan(t.participation(trade, native.iloc[1:]))
    part = pd.Series([0., .10, np.nan])
    assert list(t.capacity(part, 1000).values()) == pytest.approx([2, 1, .05, .095, .1, 10/.095, 20/.095, 50/.095])


def test_cost_allocation_to_fill_year():
    dates = pd.to_datetime(["2020-12-31", "2021-01-01"])
    daily = pd.DataFrame({"equity": [10000., 11000.], "gross_traded": [200., 300.]}, index=dates)
    trades = pd.DataFrame({"entry": dates[:1], "exit": dates[1:], "entry_open": 100., "exit_price": 150.,
                           "qty": 2, "entry_tariff": "NSE", "exit_tariff": "BSE"})
    costs, drag = t.annual_costs(trades, daily)
    for year, value, rate, stamp, ipft, dp, slip in [(2020, 200.1, .0000307, .00015, 1e-9, 0, .1),
                                                      (2021, 299.85, .0000375, 0, 0, 15.34, .15)]:
        gst = value * (rate + .000001 + ipft) * .18
        assert costs.loc[year].values == pytest.approx([0, value*.001, value*stamp, value*rate, value*1e-6,
                                                        value*ipft, gst, dp, slip])
        assert drag.loc[year].sum() == pytest.approx(costs.loc[year].sum()/daily.loc[str(year)].equity.mean())
    assert t.turnover(daily).values == pytest.approx([.02, 300/11000])


def test_tax_losses_dividend_timing_and_later_scaling():
    dates = pd.to_datetime(["2019-03-29", "2020-03-31", "2021-03-31", "2021-04-01"])
    equity = pd.Series([90., 120., 150., 165.], index=dates)
    trades = pd.DataFrame({"exit": dates, "pnl": [-15., 35., 30., 15.], "dividends_received": [0.,5.,0.,0.]})
    adjusted, fy = t.after_tax(equity, trades, pd.Series([5.,0.,0.,0.], index=dates))
    retained = (120 - 20*.208) / 120
    next_equity = (150 - 30*.208) * retained
    assert fy["loss carried"].values == pytest.approx([10, 0, 0])
    assert fy["tax INR"].values == pytest.approx([0, 20*.208, 30*.208*retained])
    assert adjusted.values == pytest.approx([90, 120*retained, next_equity, 165*next_equity/150])


@pytest.mark.parametrize("extra", [None, 0., .01])
def test_fill_sensitivity_changes_quantity_and_both_cash_flows(extra):
    book = p.Portfolio("breadth", capital=1000, slots=1, dividends=True,
                       **({} if extra is None else {"extra_slippage": extra}))
    days = pd.date_range("2020-01-01", periods=2)
    plan = p.Plan("A", "S", days[0], 1, 10, 8, 11, 2, 12, -1, True, False, False)
    book.queue = [plan]
    bars = np.full((2, p.DIVIDEND_YIELD+1), np.nan)
    bars[:, [p.OP, p.HI, p.LO, p.CL]] = [[10, 11, 9, 10], [13, 13, 13, 13]]
    bars[:, [p.BUY, p.SELL]] = [1., 1.]
    bars[1, p.DIVIDEND_YIELD] = .02
    for i, day in enumerate(days):
        book.day(day, i, {"A": bars}, [])
    trade = book.trades[0]
    extra = extra or 0.
    qty = 99 if extra else 100
    assert trade["qty"] == qty
    assert trade["buy_debit"] == pytest.approx(qty*10*(1+extra))
    assert trade["sell_credit"] == pytest.approx(qty*13*(1-extra) - book.dp)
    assert trade["dividends_received"] == pytest.approx(qty*.2)


def test_report_known_path_and_trade_panels(tmp_path, monkeypatch):
    dates = pd.date_range("2020-01-01", periods=3)
    daily = pd.DataFrame({"equity": [110, 104.5, 106.59], "gross_traded": 100.,
                          "dividends_received": 0.}, index=dates)
    daily.to_parquet(tmp_path / "daily.parquet")
    trades = pd.DataFrame({"entry": dates[:2], "exit": dates[1:], "r": [-2., 2.], "sessions": [1, 3],
                           "pnl": [-10., 10.], "dividends_received": 0., "buy_debit": 100.,
                           "entry_open": 10., "exit_price": [9., 11.], "qty": 10,
                           "entry_tariff": "NSE", "exit_tariff": "NSE", "size_group": "mid",
                           "sector": "Auto", "reason": "limit", "MAE": 0., "MFE": .1,
                           "MAE R": 0., "MFE R": 1., "winner giveback": [np.nan, 0.],
                           "participation": .005})
    trades.to_parquet(tmp_path / "trades.parquet")
    monkeypatch.setattr(t, "enrich", lambda frame, *_: frame)
    monkeypatch.setattr(t, "benchmark_returns", lambda name, index: pd.Series(.001, index=index))
    report = t.section(tmp_path, 100., "test", tmp_path)
    assert "| Omega daily | 2.4 |" in report
    assert "| worst day 2020-01-02 | -0.05 |" in report
    assert "| trade win rate | 0.5 |" in report
    assert "| daily Vol annualised | " + f"{np.std([.1, -.05, .02], ddof=1)*np.sqrt(252):,.6g} |" in report
    assert "| Sortino annual | " + f"{(.07/3)*np.sqrt(252*3)/.05:,.6g} |" in report
    for level in t.QUANTILES:
        assert f"| {level:g} | {-2+4*level:g} | {1+2*level:g} |" in report
    for key in ["Auto", "limit", "mid"]:
        assert f"| {key} | 2 | 0 | 0 | 0 |" in report
    counts = report.split("### Holding sessions")[1].split("###")[0]
    assert "| 1 | 1 |" in counts and "| 3 | 1 |" in counts


def test_psr_dsr_daily_finite_sample_formulas():
    # Daily SR = 1/2, corrected skew = 2, Pearson kurtosis = 7, SE = sqrt(1/8).
    # Two trials give quantiles 0 and 0.900452597; their sample SR variance is .02.
    result = t.sharpe_probabilities([0., 0., 0., .04], [.1, .3])
    assert result["daily SR"] == pytest.approx(.5)
    assert result["trial SR variance (daily)"] == pytest.approx(.02)
    assert result["daily SR hurdle"] == pytest.approx(.0735045057)
    assert result["PSR vs zero"] == pytest.approx(.9213503965)
    assert result["DSR"] == pytest.approx(.8861512829)
    one = t.sharpe_probabilities([0., 0., 0., .04], [.3])
    assert one["DSR"] == one["PSR vs zero"]


def test_cscv_complementary_halves_and_ties():
    # Four block means: 1, 3, -2, -5. For A vs -A the sign picks the winner.
    # Only {1,-2} vs {3,-5} agrees in both halves (two of six splits).
    a = np.repeat([1., 3., -2., -5.], 2) + np.tile([-.25, .25], 4)
    assert t.cscv(np.column_stack([a, -a]), blocks=4) == pytest.approx(
        {"splits": 6, "blocks": 4, "PBO": 4/6})
    # Duplicate paths always share the middle rank; the CSCV boundary is inclusive.
    assert t.cscv(np.column_stack([a, a]), blocks=4)["PBO"] == 1.


def test_calibration_equal_frequency_and_boundary_ties():
    held = pd.DataFrame({"p": np.arange(20) / 20, "hit": [0, 0, 1, 1, 0, 1, 0, 1, 0, 1] * 2})
    result = t.calibration_deciles(held.sample(frac=1, random_state=50))
    assert result.rows.tolist() == [2] * 10
    assert result.mean_p.tolist() == pytest.approx(np.arange(10) / 10 + .025)
    assert result.hit_rate.tolist() == [0., 1., .5, .5, .5] * 2
    held.loc[:3, "p"] = 0.
    tied = t.calibration_deciles(held)
    assert tied.rows.iloc[:2].tolist() == [0, 4]
    assert tied.hit_rate.iloc[1] == .5


def test_iima_four_factor_hac_against_known_coefficients_and_bartlett_sum():
    n = 32
    i = np.arange(n)
    signs = np.column_stack([1 - 2 * ((i >> bit) % 2) for bit in range(4)])
    factors = pd.DataFrame(.02 * signs, columns=t.IIMA_FACTORS)
    factors["RF"] = .003 + .001 * signs[:, 0]
    x = np.column_stack([np.ones(n), factors[t.IIMA_FACTORS]])
    beta = np.array([.005, 1.2, -.3, .6, .2])
    residual = .004 * (1 - 2 * (i // 16))
    portfolio = factors.RF + x @ beta + residual
    coefs, months, r2 = t.factor_regression(portfolio, factors)
    # Orthogonal factor columns make X'X diagonal. Build the six-lag covariance
    # independently by weighting every pair of residuals with its Bartlett weight.
    distance = abs(i[:, None] - i[None, :])
    kernel = np.maximum(0, 1 - distance / 7) * np.outer(residual, residual)
    se = np.sqrt(np.diag(x.T @ kernel @ x)) / np.sum(x*x, axis=0)
    assert months == n
    assert coefs.coefficient.tolist() == pytest.approx(beta)
    assert coefs["NW t"].tolist() == pytest.approx(beta / se)
    assert r2 == pytest.approx(1 - residual.var() / (portfolio - factors.RF).var(ddof=0))


def test_decay_ranks_within_each_retrain_and_open_r_excludes_exit():
    held = pd.DataFrame({"fold": [2017]*5 + [2018]*5, "date": pd.to_datetime(
        ["2017-01-02"]*5 + ["2018-01-03"]*5), "hit": [0, 0, 1, 1, 1]*2,
        "score": [0, 1, 2, 3, 4, 14, 13, 12, 11, 10], "p": [.1, .2, .3, .4, .5]*2,
        "r": [-1, -1, 1, 1, 3, -1, -1, 2, 3, 4]})
    assert t.monthly_decay(held).loc[0].tolist() == pytest.approx([2, 10, .5, 1., 1.])
    days = pd.date_range("2017-01-02", periods=5)
    trades = pd.DataFrame({"entry": [days[0], days[3]], "exit": [days[4], days[3]],
                           "entry_open": [100., 110.], "risk_pct": [.1, .2]})
    marks = t.open_r_observations(trades, pd.Series([105., 95., 110., 250.], index=days[[0, 2, 3, 4]]), days)
    assert marks.index.tolist() == [1, 3, 4]
    assert marks.tolist() == pytest.approx([.5, -.5, 1.])
