import numpy as np
import pandas as pd
import pytest

from src.backtest import monte_carlo as mc


def test_streak_zero_breaks_and_trailing_losses_count():
    paths = np.array([[-1, -1, 0, -1], [1, -1, -1, -1], [0, 1, 0, 1]])
    np.testing.assert_array_equal(mc.losing_streak(paths), [2, 3, 0])


def test_underwater_to_recovery_and_unrecovered_end():
    dates = pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-08", "2020-01-21"])
    frame = mc.measures(np.array([[10, 9, 10, 11], [10, 11, 8, 9], [10, 10, 10, 10]]), dates)
    np.testing.assert_array_equal(frame.underwater_days, [7, 18, 0])
    np.testing.assert_allclose(frame.max_drawdown, [-.1, 8 / 11 - 1, 0])


def test_draws_and_identity_equity():
    returns = np.array([0.30, -0.20, -0.20, 0.1])
    rng = np.random.default_rng(49)
    shuffled = mc.draw_trades(returns, 20, "reshuffle", rng)
    np.testing.assert_array_equal(np.sort(shuffled), np.tile(np.sort(returns), (20, 1)))
    sampled = mc.draw_trades(returns, 20, "resample", rng)
    assert np.isin(sampled, returns).all()
    assert np.any(np.sort(sampled) != np.sort(returns))
    expected = [1_030_000, 1_009_400, 989_212, 999_104.12]
    np.testing.assert_allclose(mc.sequential_equity(returns[None, :])[0], expected)
    dates = pd.to_datetime(["2018-03-01", "2020-05-01"])
    exits = pd.to_datetime(["2018-03-02"] * 2 + ["2020-04-01"] * 2)
    row = mc.trade_measures(returns[None, :], dates, exits).iloc[0]
    assert row.growth == pytest.approx(expected[-1] / mc.CAPITAL)
    assert row.max_drawdown == pytest.approx(.98 ** 2 - 1)
    assert row.year_2019 == 0


def test_calendar_lookback_uses_asof_including_duplicate_exits():
    dates = pd.to_datetime(["2019-01-01", "2019-01-02", "2019-01-02", "2020-01-03"])
    row = mc.measures(np.array([[10, 12, 15, 9]]), dates).iloc[0]
    assert row.worst_12m == pytest.approx(-.4)
    assert row.year_2019 == pytest.approx(.5)


def test_month_bootstrap_preserves_order_and_month_boundaries():
    dates = pd.to_datetime(["2020-01-29", "2020-01-30", "2020-01-31", "2020-02-03"])
    blocks = mc.month_blocks(dates, mc.CAPITAL * np.cumprod([1.1, .9, 1.2, .7]))
    selections = np.array([[1, 0], [0, 0]])
    equity, calendar, observed = mc.block_paths(blocks, selections, "2021-01")
    for path, choices in enumerate(selections):
        for month, choice in enumerate(choices, 1):
            factors = equity[path, 1:] / equity[path, :-1]
            mask = (calendar[1:].month == month) & observed[path, 1:]
            np.testing.assert_allclose(factors[mask], blocks[choice][1])
    assert calendar[-1] == pd.Timestamp("2021-02-28")


def test_percentiles_and_event_probabilities():
    frame = pd.DataFrame({"growth": [1, 5, 6, 7], "max_drawdown": [-.2, -.25, -.3, -.4],
                          "year_2020": [-.1, .2, .1, .2], "year_2021": [-.2, -.1, .2, .2]})
    np.testing.assert_allclose(mc.distribution(frame.growth, 5), [1.6, 4, 5.5, 6.25, 6.85, .375])
    assert list(mc.probabilities(frame).values()) == [.75, .5, .25, .5, .25, .25]


def test_synthetic_cli_outputs(tmp_path, monkeypatch):
    dates = pd.bdate_range("2017-01-02", "2025-11-21")
    returns = np.array([.1, -.1, .02])
    monkeypatch.setattr(mc, "load_history", lambda: (
        dates, np.linspace(mc.CAPITAL, 2 * mc.CAPITAL, len(dates)), dates[[8, 55, -1]], returns))
    monkeypatch.setattr(mc, "OUTPUT", tmp_path)
    monkeypatch.setattr(mc, "REPORT", tmp_path / "report.md")
    mc.run(4)
    mc.report()
    for method in mc.METHODS:
        frame = pd.read_parquet(tmp_path / f"{method}.parquet")
        assert len(frame) == 4
        assert frame.losing_streak.isna().all() == (method == "monthly_block")
    assert "Model minus actual" in mc.REPORT.read_text()
