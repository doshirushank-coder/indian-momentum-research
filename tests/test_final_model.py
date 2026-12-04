"""The final-model study ranking, gate isolation, group permutations and resumable fold outputs."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.models import dropone as d
from src.models import final_model as fm
from tests.test_dropone import synthetic_study


def test_daily_lift_with_ties_and_day_size():
    # On A both tied leaders trade. On B one leader trades. C is too small.
    rows = pd.DataFrame(dict(date=["A"] * 5 + ["B"] * 5 + ["C"] * 4,
                             score=[0, 1, 2, 3, 3, 0, 1, 2, 3, 4, 0, 1, 2, 3],
                             r=[0, 0, 0, 4, 6, 1, 1, 1, 1, -4, 0, 0, 0, 99]))
    metrics = fm.within_day(rows)
    assert metrics["days"] == 2 and metrics["trades"] == 3
    assert metrics["mean_lift_R"] == -.5  # lifts are +3 and -4
    assert metrics["trade_weighted_lift_R"] == pytest.approx(2 / 3)
    assert metrics["share_positive"] == .5


def test_training_gate_uses_day_coverage_and_row_returns():
    train = pd.DataFrame({"date": list(range(9)) + [9] * 20, fm.BREADTH: [20] * 6 + [60] * 3 + [70] * 20,
                          "r": [0] * 6 + [2] * 3 + [10] * 20})
    # 70 covers most rows but just one day. 30 and 60 select the same four days.
    assert fm.choose_threshold(train) == 30
    assert fm.choose_threshold(train.assign(**{fm.BREADTH: 10})) is None
    held = train.assign(r=-train.r)
    assert fm.choose_threshold(held) == 20
    summary = fm.gate_metrics(held.assign(gate_on=held[fm.BREADTH] >= fm.choose_threshold(train),
                                          score=held.r))
    assert summary["share_days_on"] == .4
    assert summary["on_mean_R"] == pytest.approx(-206 / 23)


def test_hit_auc_and_trade_score_auc_are_distinct():
    held = pd.DataFrame(dict(hit=[0, 0, 1, 1], r=[-1, -1, 1, 1], episode_first=[True, False, True, False],
                             p=[.1, .2, .8, .9], planned_rr=[100., 100., 1., 1.]))
    held["score"] = d.expected_r(held.p, held.planned_rr)
    for result in [*d.metrics(held, held.score, held.p).values(), fm.ranking_metrics(held)]:
        assert result["hit_auc"] == 1 and result["score_auc"] == 0
    assert fm.ranking_metrics(held)["top20_median_R"] == -1
    assert np.isnan(fm.ranking_metrics(held.iloc[:0])["hit_auc"])


def test_joint_permutation_of_noise_has_no_importance():
    study = synthetic_study()
    _, frame, fold = d.cohort(study, *next(iter(study.choices)))
    train, held = frame.iloc[fold.train], frame.iloc[fold.test].copy()
    held["noise_copy"] = -held.noise
    model = d.fit_ranking(train, study.types, "expected_R", 1., 1.)
    original = held.copy()

    class CheckJointShuffle:
        def predict(self, changed):
            np.testing.assert_array_equal(changed.noise, -changed.noise_copy)
            return model.predict(changed)

    scores, p = model.predict(held)
    importance = fm.permutation_importance(CheckJointShuffle(), held,
                                           {"noise": ["noise", "noise_copy"], "trend": ["useful"]}, scores, p)
    for name in ("hit_auc_drop", "top20_mean_R_drop"):
        assert importance[0][name] == pytest.approx(0, abs=.01)
        assert importance[1][name] > .25
    pd.testing.assert_frame_equal(original, held)


def test_checkpoint_predictions_and_training_only_gate(tmp_path, monkeypatch):
    study = synthetic_study()
    study.rows["isin"] = np.arange(len(study.rows)).astype(str)
    study.factors[fm.BREADTH] = 20 + study.rows.date.dt.month * 4
    groups = {"trend": ["useful"], "rs": ["noise"], "market": [fm.BREADTH]}
    monkeypatch.setattr(d, "GROUPS", groups)
    monkeypatch.setattr(d, "load", lambda sample: study)
    monkeypatch.setattr(fm, "LEDGER", tmp_path / "fits.md")
    monkeypatch.setattr(fm, "STUDY", None)
    choose = fm.choose_threshold
    calls = []

    def track(train):
        calls.append(train.index.to_numpy())
        return choose(train)

    monkeypatch.setattr(fm, "choose_threshold", track)
    root = tmp_path / "checkpoints"
    args = SimpleNamespace(output_dir=root, folds=1, sample=1., workers=1, report_only=False)
    fm.run(args)
    for method, indices in zip(d.METHODS, calls, strict=True):
        start = min(start for m, start in study.choices if m == method)
        _, rows, fold = d.cohort(study, method, start)
        np.testing.assert_array_equal(indices, rows.iloc[fold.train].index)
        dest = root / method / start.date().isoformat()
        pred = pd.read_parquet(dest / "predictions.parquet")
        pd.testing.assert_frame_equal(pred[["isin", "date"]], rows.iloc[fold.test][["isin", "date"]].reset_index(drop=True))
        meta = json.loads((dest / "fold.json").read_text())
        assert meta["threshold"] == choose(rows.iloc[fold.train])
        assert pred.p.between(0, 1).all()
        assert sum(meta["trend_rs_fits"].values()) >= 1 and len(meta["importance"]) == 3
    before = fm.LEDGER.read_text()
    monkeypatch.setattr(d, "load", lambda sample: pytest.fail("Loaded a completed fold"))
    fm.run(args)
    args.report_only = True
    report = fm.run(args)
    assert "Partial study evaluation" in report.read_text()
    assert fm.LEDGER.read_text() == before


@pytest.mark.parametrize("scorer,parameter", [("expected_R", .1), ("hit_probability", .1), ("direct_R", 100)])
def test_subset_keeps_hit_probability_for_each_ranking_rule(scorer, parameter):
    study = synthetic_study()
    _, rows, fold = d.cohort(study, *next(iter(study.choices)))
    settings = dict(scorer=scorer, parameter=parameter, logistic_c=.1)
    result = d.fit_subset(rows, fold, study.types, settings, {"useful"})
    train, held = rows.iloc[fold.train], rows.iloc[fold.test]
    types = d.reduced_types(study.types, {"useful"})
    logistic = d.pipeline(types, "hit_probability", .1).fit(train[["useful"]], train.hit)
    p = logistic.predict_proba(held[["useful"]])[:, 1]
    np.testing.assert_allclose(result["p"], p)
    assert result["metrics"]["all"]["hit_auc"] == fm.auc(held.hit, p)
    if scorer == "expected_R":
        np.testing.assert_allclose(result["score"], d.expected_r(p, held.planned_rr))
    elif scorer == "hit_probability":
        np.testing.assert_allclose(result["score"], p)
    else:
        assert not np.allclose(result["score"], p)
