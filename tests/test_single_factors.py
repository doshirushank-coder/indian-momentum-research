"""Synthetic checks of the single-factor study pair selection, fitting, ranking and calendar alignment."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.models import single_factors as sf
from src.models import validation


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(44)
    sessions = pd.bdate_range("2012-01-02", sf.ML_STUDY_CUTOFF)
    dates = np.repeat(sessions[:-60], 2)
    x = rng.normal(size=len(dates))
    hit = (x + rng.normal(scale=.6, size=len(x)) > 0).astype(int)
    rows = pd.DataFrame({"date": dates, "label_end": np.repeat(sessions[60:], 2),
                         "episode_first": np.tile([True, False], len(x) // 2)})
    features = pd.DataFrame({"signal": x, "noise": rng.normal(size=len(dates))})
    labels = pd.DataFrame({"a__hit": hit, "a__r": 2. * hit - .9,
                           "b__hit": 1 - hit, "b__r": np.full(len(x), -0.5)})
    return rows, sessions, features, labels


def test_oos_ranks_and_noise(sample):
    rows, sessions, features, labels = sample
    choices, pairs = sf.choose_pairs(rows, sessions, labels)
    assert len(pairs) == 2
    plans = sf.prediction_inputs(rows, labels, choices)
    summaries, fits = [], []
    for name in features:
        output, fitted = sf.study_factor(name, features[name], sessions, plans)
        summaries.extend(output)
        fits.extend(fitted)
    assert sum(record[-2] for record in fits) == 2 * len(choices)
    scores = sf.rank_results(pd.DataFrame(summaries))
    assert set(scores.period) == {"pooled", "year", "block"}
    for (_, _), pool in scores[scores.period == "pooled"].groupby(["method", "population"]):
        pool = pool.set_index("factor")
        assert pool.at["signal", "rank_auc"] == 1
        assert pool.at["signal", "q5_minus_q1_r"] > 1
        assert pool.at["signal", "auc"] > .85
        assert abs(pool.at["noise", "auc"] - .5) < .04


@pytest.mark.parametrize("method", sf.METHODS)
def test_training_only_pair_and_probabilities(sample, method):
    rows, sessions, features, original = sample
    fold = next(iter(validation.study_folds(rows, sessions, method)))
    labels = original.copy()
    outside = np.ones(len(rows), dtype=bool)
    outside[fold.train] = False
    # Even huge returns throughout the test and embargo cannot select pair b.
    labels.loc[outside, "b__r"] = 1e6
    labels["rare__hit"] = np.nan
    labels.loc[fold.train[:1999], "rare__hit"] = 1
    labels["rare__r"] = 2e6
    choices, _ = sf.choose_pairs(rows, sessions, labels)
    assert choices[(method, fold.start)][0] == "a"
    assert labels["b__r"].mean() > labels["a__r"].mean()

    # Independently reconstruct this fold's preprocessing and logistic predictions.
    x = features.signal.copy()
    x.loc[outside] += 2
    x.loc[::5] = np.nan
    train = x.iloc[fold.train]
    median = train.median()
    filled = train.fillna(median)

    def design(values):
        return np.column_stack(((values.fillna(median) - filled.mean()) / filled.std(ddof=0),
                                values.isna()))

    reference = LogisticRegression(tol=1e-8).fit(design(train), labels.a__hit.iloc[fold.train])
    test = x.iloc[fold.test]
    expected = reference.predict_proba(design(test))[:, 1]
    summaries, _ = sf.study_factor("x", x, sessions, sf.prediction_inputs(rows, labels, choices))
    record = next(r for r in summaries if r["method"] == method and r["population"] == "all"
                  and r["period"] == "block" and r["value"] == fold.start.date().isoformat())
    assert record["brier"] == pytest.approx(brier_score_loss(labels.a__hit.iloc[fold.test], expected))
    assert record["auc"] == pytest.approx(roc_auc_score(labels.a__hit.iloc[fold.test], expected))
    # Held-out values shift upwards, so a test-derived quintile would give a different count.
    threshold = np.sort(train.dropna())[4 * train.count() // 5]
    assert record["q5_n"] == (test >= threshold).sum()


def test_returns_accumulate_in_double_precision(sample):
    rows, sessions, _, labels = sample
    labels = labels.astype({"a__r": "float32", "b__r": "float32"})
    choices, _ = sf.choose_pairs(rows, sessions, labels)
    for _, _, _, frame in sf.prediction_inputs(rows, labels, choices):
        assert frame.r.dtype == np.float64


def test_sparse_tied_factor_and_missing_indicator():
    x = pd.Series(np.tile([np.nan] * 7 + [0., 0., 1.], 1000))
    y = x.isna().astype(int)
    model = sf.FactorClassifier().fit(x.to_frame(), y)
    groups = model.groups(x)
    shuffled = x.sample(frac=1, random_state=41)
    np.testing.assert_array_equal(model.groups(shuffled), groups[shuffled.index])
    rows = pd.DataFrame({"hit": y, "group": groups, "r": x.fillna(4.),
                         "prediction": model.predict_proba(x.to_frame())[:, 1]})
    record = sf.metrics(rows, ["missing", "q1", "q2", "q3", "q4", "q5"])
    assert [record[f"q{i}_n"] for i in range(1, 6)] == [600] * 5
    assert record["missing_n"] == 7000
    assert record["missing_mean_r"] == 4.
    assert record["q5_minus_q1_r"] == 1.
    assert record["missing_minus_observed_r"] == pytest.approx(4 - 1 / 3)
    assert record["auc"] == 1.


def test_boolean_and_unseen_categories():
    x = pd.Series([True, False, pd.NA], dtype="boolean")
    model = sf.FactorClassifier().fit(x.to_frame(), [0, 1, 1])
    assert model.groups(x).tolist() == ["true", "false", "missing"]
    x = pd.Series(["a", None, "b", "a"], dtype="string")
    model.fit(x.to_frame(), [1, 1, 0, 1])
    test = pd.Series(["new", None, "b"])
    assert model.groups(test).tolist() == ["category_new", "missing", "category_b"]
    assert np.isfinite(model.predict_proba(test.to_frame())).all()


def test_entry_window_and_calendar():
    s = pd.bdate_range("2020-01-01", periods=67)
    rows = pd.DataFrame({"date": [s[0], s[6], s[7], pd.Timestamp("2020-01-04")],
                         "entry_date": [s[2], s[7], s[8], s[4]]})
    out = sf.window_rows(rows, s, 60)
    assert out.index.tolist() == [0, 1]
    assert out.label_end.tolist() == [s[61], s[66]]
