import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.backtest import ml_portfolio as portfolio
from src.backtest import ml_portfolio_variants as variants
from src.backtest import ml_variant_inputs as inputs
from src.backtest import ml_variant_model as folds
from src.models import candidates, dropone, labels


def candidate_example():
    dates = pd.bdate_range("2016-01-01", periods=320, tz=labels.ZONE)
    bars = pd.DataFrame(dict(date=dates, open=100., high=101., low=99., close=100., bad_price=False,
                             atr_14=2., sma_200=np.linspace(70, 80, len(dates)), distance_52w_high=.02,
                             pivot_in_forecast_window=False, pp_m_P=60., ppf_m_P=60.))
    for name in candidates.AVERAGES:
        bars[name] = 82.
    bars["ema_21"] = 99.
    signal = [270, 275, 280, 285]
    bars.loc[signal[1::2], "ema_50"] = 60.  # Fail only stage 2.
    bars.loc[signal[2:], "ema_21"] = 70.   # No nearby support.
    args = (bars, dates[signal], dates, candidates.study_settings(),
            candidates.channel.settings(section="channel_tuned"), "TEST")
    return args, dates[signal]


def test_candidate_gates_are_independent_and_leave_real_support_flags():
    args, dates = candidate_example()
    frozen = candidates.stock_candidates(*args)
    pd.testing.assert_frame_equal(inputs.stock_candidates(*args), frozen, check_exact=True)
    stage_off = inputs.stock_candidates(*args, stage_two=False)
    band_off = inputs.stock_candidates(*args, support_band=False)
    assert list(frozen.date) == [dates[0]]
    assert list(stage_off.date) == list(dates[:2])
    assert list(band_off.date) == [dates[0], dates[2]]
    for expanded in (stage_off, band_off):
        pd.testing.assert_frame_equal(expanded.loc[expanded.date == dates[0]].reset_index(drop=True),
                                      frozen.reset_index(drop=True), check_exact=True)
    assert not band_off.loc[band_off.date == dates[2], inputs.factor_mod.NEAR].any(axis=None)
    pd.testing.assert_frame_equal(candidates.stock_candidates(*args), frozen, check_exact=True)


def label_example(atr=3., average=86., target=135.):
    dates = pd.bdate_range("2017-01-02", periods=65, tz=labels.ZONE)
    bars = pd.DataFrame(dict(date=dates, open=100., high=101., low=99., close=100., exchange="NSE",
                             series="EQ", bad_price=False, atr_14=atr, atr_pct_50=.03,
                             pivot_in_forecast_window=False))
    for name in labels.ORDER:
        bars[name] = average
    for name in ("R1", "R2", "R3"):
        bars["pp_m_" + name] = bars["ppf_m_" + name] = target
    rows = pd.DataFrame(dict(isin=["TEST"], date=dates[:1], close=[100.], entry_date=dates[1:2],
                             entry_open=[100.], rider_name=["ema_21"], size_group=["large"]))
    return rows, bars, dates


def test_label_switches_match_plans_and_keep_one_atr_and_next_open():
    rows, bars, dates = label_example()
    cfg = candidates.study_settings()
    args = (rows, bars, dates, cfg)
    frozen = labels.stock_labels(*args).to_pandas()
    default = inputs.stock_labels(*args).to_pandas()
    pd.testing.assert_frame_equal(frozen, default, check_exact=True)
    def result(variant, frame=bars):
        rules = variants.fixed_rules(variant)
        label = inputs.stock_labels(rows, frame, dates, cfg, rules).to_pandas().iloc[0]
        plan = portfolio.signal_plans(rows, frame.set_index("date"), "sector", rules)
        return label, plan
    capped, normal = result("e")
    uncapped, wider = result("c")
    assert normal.risk.item() == pytest.approx(8)
    assert wider.risk.item() == pytest.approx(14)
    assert capped[inputs.RISK] == pytest.approx(.08)
    assert uncapped[inputs.RISK] == pytest.approx(.14)
    assert normal.target.item() == wider.target.item()
    assert wider.hard.item() == 0
    bars.loc[1, "low"] = 90.
    assert result("e")[0]["next_avg__R3__exit_reason"] == labels.STOP_TOUCH
    assert result("c")[0]["next_avg__R3__exit_reason"] == labels.LIMIT
    tight = bars.assign(wma_50=99., ema_50=99., ema_100=99., ema_21=99.)
    assert result("c", tight)[1].risk.item() == pytest.approx(3)
    bars["pp_m_R3"] = 110.
    assert result("e")[1].empty and pd.isna(result("e")[0]["next_avg__R3__r"])
    low_rr, admitted = result("d")
    assert admitted.risk.item() == pytest.approx(8)
    assert pd.notna(low_rr["next_avg__R3__r"])
    assert result("d", bars.assign(atr_14=10.))[1].empty
    assert result("d", bars.assign(atr_pct_50=.01))[1].empty
    rows["entry_open"] = 110.
    bars.loc[1, "open"] = 110.
    assert pd.isna(result("d")[0]["next_avg__R3__r"])


def run_position(rules=None, average=90., target=130., low=94.):
    kwargs = {} if rules is None else {"rules": rules}
    book = portfolio.Portfolio("breadth", **kwargs)
    dates = pd.bdate_range("2017-01-02", periods=4, tz=labels.ZONE)
    plan = portfolio.Plan("TEST", "sector", dates[0], 1., 100., 92., 97., 8., target,
                          portfolio.DAY_FIELDS.index("ema_21"), True, False, False)
    frame = pd.DataFrame(dict(open=[100., 100., 96., 96.], high=102., low=low, close=95., ema_21=average,
                              ema_50=98., wma_50=90., ema_100=80., buy=1., sell=1.))
    bars = {"TEST": frame[portfolio.DAY_FIELDS].to_numpy()}
    for i, date in enumerate(dates):
        book.day(date, i, bars, [plan] if i == 0 else [])
    return book.frames()


def test_ema_off_preserves_other_exits_and_default_replay():
    frozen_daily, frozen_trades = run_position()
    daily, trades = run_position(portfolio.FixedRules())
    pd.testing.assert_frame_equal(daily, frozen_daily, check_exact=True)
    pd.testing.assert_frame_equal(trades, frozen_trades, check_exact=True)
    assert list(trades.reason) == ["EMA50 close, sold at open"]
    off = variants.fixed_rules("e")
    assert run_position(off)[1].empty
    assert run_position(off, average=99.)[1].reason.item() == "next-average close, sold at open"
    assert run_position(off, low=90.)[1].reason.item() == "intraday stop touch"
    assert run_position(off, target=101.)[1].reason.item() == "target touch"


def test_serialized_pipeline_predicts_held_out_rows_by_key(tmp_path):
    types = (("factor",), (), ())
    train = pd.DataFrame(dict(factor=np.arange(50.), hit=np.arange(50) % 3 == 0,
                              r=np.sin(np.arange(50)), planned_rr=3.))
    held = pd.DataFrame(dict(isin=["X", "Y"], date=pd.to_datetime(["2017-01-02"] * 2),
                             factor=[12., 130.], planned_rr=[3., 5.]))
    scores, p = dropone.fit_scores(train, held, types, "expected_R", .1, logistic_c=.1)
    model = dropone.fit_ranking(train, types, "expected_R", .1, .1)
    path = tmp_path / "fold.joblib"
    joblib.dump({"model": model}, path)
    expected = held[inputs.KEY].assign(p=p, score=scores).iloc[::-1]
    assert folds.verify_saved(path, held, expected) == dict(score=0., p=0.)
    with pytest.raises(ValueError, match="stock-days"):
        folds.verify_saved(path, held, expected.iloc[:1])
    with pytest.raises(ValueError, match="score differs"):
        folds.verify_saved(path, held, expected.assign(score=expected.score + 2e-9))
    np.testing.assert_allclose(scores, dropone.expected_r(p, held.planned_rr))
    changed, same_p = joblib.load(path)["model"].predict(held.assign(planned_rr=2.5))
    np.testing.assert_array_equal(p, same_p)
    np.testing.assert_allclose(changed, dropone.expected_r(p, 2.5))
