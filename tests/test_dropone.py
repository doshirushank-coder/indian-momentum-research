"""Signal-close geometry, purged training isolation and end-to-end the factor-selection study retention."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.models import dropone as d
from src.models import labels as lab
from src.models import multivariate as mv
from src.models import validation


def label_inputs():
    days = pd.bdate_range("2020-01-01", periods=26, tz=lab.ZONE)
    bars = pd.DataFrame(dict(date=days, open=100., high=101., low=99., close=100.,
                             atr_14=2., atr_pct_50=.02, bad_price=False, exchange="NSE",
                             series="EQ", ema_21=99., wma_50=95., ema_50=94., ema_100=90.,
                             pivot_in_forecast_window=False))
    for i in range(1, 4):
        bars[f"pp_m_R{i}"] = 100. + 4 * i
        bars[f"ppf_m_R{i}"] = 100. + 5 * i
    rows = [0, 5, 10, 15, 20, 24]
    bars.loc[5, "pivot_in_forecast_window"] = True
    bars.loc[1, "high"] = 116.
    bars.loc[6, ["low", "high"]] = [90., 120.]
    bars.loc[13, "open"] = 91.
    bars.loc[13, "low"] = 90.
    bars.loc[18, ["open", "high"]] = [115., 116.]
    candidates = pd.DataFrame(dict(isin="SYNTH", date=days[rows], close=100.,
                                   entry_date=days[np.array(rows) + 1], entry_open=100.,
                                   rider_name="ema_21"))
    settings = lab.study_settings()
    study = dict(settings, labels=dict(settings["labels"], horizon=4))
    return candidates, bars, days, study


def outcome_digest(result):
    digest = hashlib.sha256()
    for name in sorted(n for n in result.column_names if n.endswith(("__hit", "__r", "__outcome"))):
        digest.update(name.encode())
        digest.update(result[name].to_pandas().fillna(-999).to_numpy("<f8").tobytes())
    return digest.hexdigest()


def test_labels_preserve_outcomes_and_use_signal_close():
    candidates, bars, days, study = label_inputs()
    result = lab.stock_labels(candidates, bars, days, study)
    # Golden snapshot from stock_labels before adding the planned-price fields.
    assert outcome_digest(result) == "7c331f2962c6146c7051967475b369a49d7ed3955b95e95d0de85303924cdf9c"
    frame = result.to_pandas()
    for x in study["labels"]["stops_atr"]:
        np.testing.assert_allclose(frame[f"atr{x:g}__risk_pct"], 2 * x / 100)
    np.testing.assert_allclose(frame["next_avg__risk_pct"], .05)
    for x in study["labels"]["targets_atr"]:
        np.testing.assert_allclose(frame[f"atr{x:g}__reward_pct"], 2 * x / 100)
    for i in range(1, 4):
        np.testing.assert_allclose(frame[f"R{i}__reward_pct"], np.array([4, 5, 4, 4, 4, 4]) * i / 100)
    # Vary the future, including the entry price, with the signal candle fixed.
    bars.loc[1:, ["open", "high", "low", "close"]] = [103., 119., 90., 111.]
    first = candidates.iloc[:1].assign(entry_open=103.)
    again = lab.stock_labels(first, bars, days, study).to_pandas()
    plans = frame.filter(regex="__(risk|reward)_pct$").columns
    pd.testing.assert_frame_equal(again[plans], frame.loc[:0, plans])


def test_expected_r_ranks_planned_payoff():
    scores = d.expected_r(np.array([.4, .4]), np.array([2., 6.]))
    np.testing.assert_allclose(scores, [.2, 1.8])
    assert scores[1] > scores[0]


def test_retention_requires_both_declines_in_the_same_three_blocks():
    records = []
    for i in range(5):
        # Each metric declines three times, but they decline together just once.
        for subset, auc, r in (("full", .7, 1.), ("without_signal", .69 if i < 3 else .7,
                                                 .9 if i >= 2 else 1.)):
            records.append(dict(method="blocked", start=str(i), subset=subset,
                                metrics={"all": dict(auc=auc, top20=r)}))
    groups = ["signal"]
    evidence = d.evidence(records, groups)
    assert sum(row["both"] for row in evidence) == 1
    assert d.kept_groups(evidence, groups) == []


def synthetic_study():
    days = pd.bdate_range("2011-01-03", "2025-10-01")
    dates = np.arange(0, len(days) - 60, 43)
    # Each signal level has balanced, independent noise on each date.
    signal = np.repeat([-2., -1., 1., 2.], 2)
    frame = pd.DataFrame(dict(date=days[dates].repeat(8), label_end=days[dates + 59].repeat(8),
                              episode_first=np.tile([True, False], 4 * len(dates))))
    raw = pd.DataFrame(dict(useful=np.tile(signal, len(dates)),
                            noise=np.tile([-1., 1.], 4 * len(dates))))
    types = mv.factor_types(raw)
    pair = "stop__target"
    labels = pd.DataFrame({pair + "__hit": (raw.useful > 0).astype(int),
                           pair + "__r": np.where(raw.useful > 0, 2., -1.),
                           "stop__risk_pct": .02, "target__reward_pct": .04})
    choices = {(m, fold.start): (pair, 0., len(fold.train)) for m in d.METHODS
               for fold in validation.study_folds(frame, days, m)}
    return d.Study(frame, days, mv.prepare_values(raw, types), types, labels, choices)


def test_dropone_planted_group_resume_and_no_test_rows(tmp_path, monkeypatch):
    study = synthetic_study()
    groups = {"trend": ["useful"], "other": ["noise"]}
    monkeypatch.setattr(d, "GROUPS", groups)
    monkeypatch.setattr(d, "load", lambda sample: study)
    monkeypatch.setattr(mv, "REPORTS", tmp_path)
    (tmp_path / "configurations.md").write_text("# Earlier studies\n")
    original_fit = mv.StudyPipeline.fit
    seen = []

    def observe(self, X, y, **args):
        seen.append(set(X.index))
        return original_fit(self, X, y, **args)

    monkeypatch.setattr(mv.StudyPipeline, "fit", observe)
    original_finish = d.finish

    def guard(task):
        _, method, start, _ = task
        _, frame, fold = d.cohort(study, method, start)
        seen.clear()
        original_finish(task)
        assert seen
        allowed = set(frame.index[fold.train])
        assert all(fit <= allowed for fit in seen)
        assert all(fit.isdisjoint(frame.index[fold.test]) for fit in seen)

    monkeypatch.setattr(d, "finish", guard)
    root = tmp_path / "ckpts"
    args = SimpleNamespace(sample=1., folds=None, workers=1, output_dir=root, report_only=False)
    d.run(args)
    fits = d.records(root)
    assert d.kept_groups(d.evidence(fits, groups), groups) == ["trend"]
    assert d.kept_groups(d.evidence(fits, groups)[:-1], groups) is None
    full = {(f["method"], f["start"]): f for f in fits if f["subset"] == "full"}
    for f in fits:
        base = full[f["method"], f["start"]]
        assert (f["scorer"], f["parameter"], f["pair"]) == (base["scorer"], base["parameter"], base["pair"])
        if f["subset"] == "kept":
            assert f["groups"] == ["trend"]
            assert f["metrics"]["episode_first"]["score_auc"] == 1
    assert sum(f["subset"] == "kept" for f in fits) == len(study.choices)
    log = tmp_path / "configurations.md"
    first_log = log.read_text()
    assert "Earlier studies" in first_log and "Kept: trend" in (root / "dropone.md").read_text()
    monkeypatch.setattr(d, "finish", lambda task: pytest.fail("Repeated completed fit"))
    d.run(args)
    monkeypatch.setattr(d, "load", lambda sample: pytest.fail("Report-only loaded the study"))
    args.report_only = True
    d.run(args)
    assert log.read_text() == first_log


def test_ridge_clips_only_training_labels(monkeypatch):
    study = synthetic_study()
    rows = study.factors.join(study.labels.rename(columns={"stop__target__r": "r"}))
    rows.loc[::3, "r"] = 60.
    rows.loc[1::3, "r"] = -40.
    original = mv.StudyPipeline.fit

    def check(self, X, y, **params):
        if self[-1].__class__.__name__ == "Ridge":
            assert y.min() == -5 and y.max() == 10
        return original(self, X, y, **params)

    monkeypatch.setattr(mv.StudyPipeline, "fit", check)
    rows = rows.assign(hit=rows.r.gt(0), episode_first=True)
    train, test = rows.iloc[:200], rows.iloc[200:]
    scores, p = d.fit_scores(train, test, study.types, "direct_R", 100, logistic_c=.1)
    prob_only, _ = d.fit_scores(train, test, study.types, "hit_probability", .1)
    np.testing.assert_allclose(p, prob_only)
    metrics = d.metrics(test, scores, p)["all"]
    assert metrics["mean_r"] == test.r.mean()
    assert metrics["top20"] == mv.top_mean(scores, test.r, .2)
