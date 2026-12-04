"""Synthetic NSE sessions and outcomes only. No study parquet or holdout is needed."""
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ML_STUDY_CUTOFF
from src.models.validation import (
    classification_report, oos_predictions, regression_report, study_folds,
)

with (Path(__file__).resolve().parents[1] / "config/ml_study.toml").open("rb") as handle:
    CONFIG = tomllib.load(handle)["validation"]
GAP = CONFIG["purge_sessions"]
BLOCKS = pd.DatetimeIndex(CONFIG["blocks"])
CUTOFF = pd.Timestamp(ML_STUDY_CUTOFF)


@pytest.fixture
def calendar():
    days = pd.bdate_range(BLOCKS[0] - pd.Timedelta(days=150), CUTOFF + pd.Timedelta(days=150))
    return days.delete(np.arange(8, len(days), 37))  # synthetic exchange holidays


@pytest.fixture
def panel(calendar):
    # Two stocks per signal date, sparse candidates, shuffled with duplicate index labels.
    start = np.repeat(np.arange(0, len(calendar) - GAP, 9), 2)
    rng = np.random.default_rng(42)
    rows = pd.DataFrame({"date": calendar[start], "label_end": calendar[start + GAP],
                         "factor": rng.normal(size=len(start)), "other": rng.normal(size=len(start))})
    rows["hit"] = np.arange(len(rows)) % 2
    rows["r"] = rows["hit"] * 2.3 - 1
    rows["ret"] = 2 * rows["factor"] + 1
    rows["episode_first"] = rows["hit"].eq(0)
    rows.index = start
    return rows.sample(frac=1, random_state=9)


def assert_isolated(rows, fold, calendar):
    """Independent calendar-date oracle, including closed label endpoints."""
    sessions = calendar[(calendar >= fold.start) & (calendar < fold.stop)]
    train, test = rows.iloc[fold.train], rows.iloc[fold.test]
    left, right = calendar.get_loc(sessions[0]), calendar.get_loc(sessions[-1])
    before = train[train.date < sessions[0]]
    after = train[train.date >= sessions[0]]
    assert (before.label_end < sessions[0]).all(), "overlapping earlier label"
    assert not before.date.isin(calendar[max(0, left - GAP):left]).any(), "left embargo"
    assert not after.date.isin(calendar[left:right + 1 + GAP]).any(), "right embargo"
    if len(test):
        assert (after.date > test.label_end.max()).all(), "overlapping later label"


@pytest.mark.parametrize("method", ["blocked", "walk_forward"])
def test_calendar_folds_coverage_purge_and_cutoff(method, calendar, panel):
    folds = list(study_folds(panel, calendar, method))
    if method == "blocked":
        assert [f.start for f in folds] == list(BLOCKS)
        assert [f.stop for f in folds[:-1]] == list(BLOCKS[1:])
    else:
        assert [f.start for f in folds] == [pd.Timestamp(y, 1, 1) for y in CONFIG["walk_forward_years"]]
        assert all(f.stop == pd.Timestamp(f.start.year + 1, 1, 1) for f in folds[:-1])
    assert folds[-1].stop == CUTOFF + pd.Timedelta(days=1)
    eligible = (panel.date >= BLOCKS[0]) & (panel.label_end <= CUTOFF)
    for f in folds:
        assert len(f.train) and len(f.test)
        np.testing.assert_array_equal(f.test, np.flatnonzero(eligible & panel.date.ge(f.start)
                                                             & panel.date.lt(f.stop)))
        assert eligible.iloc[f.train].all()
        assert_isolated(panel, f, calendar)
        if method == "walk_forward":
            assert (panel.iloc[f.train].label_end < f.start).all()
    expected = np.flatnonzero(eligible & panel.date.ge(folds[0].start))
    np.testing.assert_array_equal(np.sort(np.concatenate([f.test for f in folds])), expected)


def test_exact_session_boundaries_and_planted_leaks(calendar):
    left, right = calendar.searchsorted(BLOCKS[1:3])
    # Delayed labels deliberately cross from outside the nominal 60-session gaps.
    signals = [left-GAP-2, left-GAP-1, left-GAP, left, right-1, right+GAP-1,
               right+GAP, right+GAP+1]
    ends = [left, left-1, left-GAP, left+1, right+GAP, right+GAP, right+GAP, right+GAP+1]
    rows = pd.DataFrame({"date": calendar[signals], "label_end": calendar[ends]})
    fold = list(study_folds(rows, calendar, "blocked"))[1]
    assert fold.train.tolist() == [1, 7]
    assert fold.test.tolist() == [3, 4]
    assert_isolated(rows, fold, calendar)
    for leak, message in [(0, "overlapping earlier label"), (2, "left embargo"),
                          (5, "right embargo"), (6, "overlapping later label")]:
        planted = replace(fold, train=np.append(fold.train, leak))
        with pytest.raises(AssertionError, match=message):
            assert_isolated(rows, planted, calendar)

    rows.loc[4, "label_end"] = calendar[right - 1]
    assert list(study_folds(rows, calendar, "blocked"))[1].train.tolist() == [1, 6, 7]


def test_cutoff_inclusive_local_sessions_and_missing_labels(calendar):
    last = calendar[calendar <= CUTOFF][-1]
    next_session = calendar[calendar > CUTOFF][0]
    rows = pd.DataFrame({"date": [last, last, next_session, last],
                         "label_end": [last, next_session, next_session, pd.NaT]})
    for col in rows:
        rows[col] = rows[col].dt.tz_localize("Asia/Kolkata").dt.tz_convert("UTC")
    assert list(study_folds(rows, calendar, "blocked"))[-1].test.tolist() == [0]


def test_invalid_window_or_session_calendar(calendar, panel):
    with pytest.raises(ValueError, match="ascending"):
        list(study_folds(panel, calendar[::-1], "blocked"))
    pos = calendar.searchsorted(BLOCKS[1])
    rows = pd.DataFrame({"date": [calendar[pos]], "label_end": [calendar[pos-1]]})
    with pytest.raises(ValueError, match="precedes"):
        list(study_folds(rows, calendar, "blocked"))
    with pytest.raises(ValueError, match="trading sessions"):
        list(study_folds(rows, calendar.delete(pos), "blocked"))


class RecordingScaler(StandardScaler):
    fits = []

    def fit(self, X, y=None):
        self.fits.append(frozenset(X.index))
        return super().fit(X, y)


@pytest.mark.parametrize("method", ["blocked", "walk_forward"])
def test_scaling_selection_and_tuning_are_inside_outer_train(method, calendar, panel):
    rows = panel.reset_index(drop=True)
    RecordingScaler.fits.clear()
    pipe = make_pipeline(RecordingScaler(), SelectKBest(), LogisticRegression())
    result = oos_predictions(rows, calendar, method, pipe, ["factor", "other"], "hit",
                             realized_r="r", param_grid={"selectkbest__k": [1, 2]}, scoring="roc_auc")
    assert not hasattr(pipe[0], "mean_")
    assert result.prediction.between(0, 1).all() and result.row.is_unique
    fits = iter(RecordingScaler.fits)
    for f in study_folds(rows, calendar, method):
        outer = set(f.train)
        inner_count = 0
        for seen in fits:
            assert seen <= outer
            if seen == outer:  # GridSearchCV refits the winner on all outer training rows
                break
            inner_count += 1
        else:
            pytest.fail("missing training-fold refit")
        assert inner_count >= 2
        test = result[result.fold == f.start]
        np.testing.assert_array_equal(test.row, f.test)
        np.testing.assert_array_equal(test.episode_first, rows.iloc[f.test].episode_first)
        np.testing.assert_array_equal(test.realized_r, rows.iloc[f.test].r)
    assert list(fits) == []


def test_training_rejects_outcome_as_feature(calendar, panel):
    with pytest.raises(ValueError, match="outcome columns"):
        oos_predictions(panel, calendar, "blocked", LogisticRegression(), ["r"], "hit", realized_r="r")


def example_oos():
    dates = pd.date_range("2020-12-25", periods=20)
    return pd.DataFrame({"row": range(20), "method": "blocked", "date": dates,
                         "fold": [dates[0]] * 10 + [dates[10]] * 10,
                         "prediction": [0.0] * 8 + [0.8, 1.0] + [0.5] * 10,
                         "actual": [0] * 8 + [1, 1] + [1] * 10,
                         "realized_r": [-1] * 8 + [2, 3] + [1] * 10,
                         "episode_first": [True, False] * 10})


def test_oos_calibration_ranked_r_and_year_grouping():
    frame = example_oos()
    metrics, calibration = classification_report(frame, bins=5)
    blocks = metrics[metrics.period == "block"]
    first, second = blocks.iloc[0], blocks.iloc[1]
    assert (first.auc, first.brier, first.mean_r_all) == pytest.approx((1, 0.004, -0.3))
    assert (first.n_top_decile, first.mean_r_top_decile) == (1, 3)
    assert (first.n_top_quintile, first.mean_r_top_quintile) == (2, 2.5)
    assert (first.episode_n, first.episode_mean_r_top_decile) == (5, 2)
    assert np.isnan(second.auc) and second.brier == 0.25
    assert second.n_top_decile == 10 and second.mean_r_top_decile == second.mean_r_all
    assert metrics.loc[metrics.period == "year", "n"].tolist() == [7, 13]
    table = calibration[(calibration.period == "block") & (calibration.period_label == first.period_label)]
    assert table.n.tolist() == [8, 0, 0, 0, 2]
    assert table.iloc[-1].mean_probability == pytest.approx(0.9)
    assert table.iloc[-1].observed_rate == 1
    assert table.loc[table.n == 0, "observed_rate"].isna().all()


@pytest.mark.parametrize("column", ["prediction", "realized_r"])
def test_report_rejects_missing_scores_and_outcomes(column):
    frame = example_oos()
    frame[column] = frame[column].astype("Float64")
    frame.loc[0, column] = pd.NA
    with pytest.raises(ValueError, match="probabilities"):
        classification_report(frame)


def test_regression_uses_held_out_predictions_and_adjustment(calendar, panel):
    preds = oos_predictions(panel, calendar, "walk_forward", LinearRegression(), ["factor"], "ret")
    np.testing.assert_allclose(preds.prediction, panel.iloc[preds.row].ret)
    assert regression_report(preds, 1).adjusted_r2.eq(1).all()
    example = example_oos().iloc[:4].copy()
    example["actual"] = [0, 1, 2, 3]
    example["prediction"] = [0, 1, 1, 1]  # SSE = SST = 5, adjusted R² = -0.5
    assert regression_report(example, 1).adjusted_r2.eq(-0.5).all()
    assert regression_report(example, 3).adjusted_r2.isna().all()
    assert regression_report(example.assign(actual=1), 1).adjusted_r2.isna().all()
