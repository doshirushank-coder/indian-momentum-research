"""Purged validation and held-out metrics for the entry-quality study (the validation framework).

Pass the full ordered NSE session calendar, including sessions without candidates.
Rows may be unsorted and share dates/index labels. `date` is the signal session and
`label_end` is the last session used by the outcome (inclusive). For several
outcomes on one row, use their latest end. Split indices are positions for iloc.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV

from src.config import ML_STUDY_CUTOFF, research_only

with (Path(__file__).resolve().parents[2] / "config/ml_study.toml").open("rb") as _file:
    _VALIDATION = tomllib.load(_file)["validation"]


@dataclass(frozen=True)
class Fold:
    """Calendar boundaries are [start, stop), independent of candidate density."""
    start: pd.Timestamp
    stop: pd.Timestamp
    train: np.ndarray
    test: np.ndarray


def _dates(values):
    dates = pd.DatetimeIndex(pd.to_datetime(values))
    if dates.tz is not None:
        dates = dates.tz_convert("Asia/Kolkata").tz_localize(None)
    return dates.normalize()


def study_folds(rows, sessions, method):
    """Yield all configured folds, including empty ones. Methods: blocked, walk_forward."""
    yield from _folds(rows, sessions, method, _VALIDATION["walk_forward_years"])


def _folds(rows, sessions, method, walk_years):
    calendar = _dates(sessions)
    if calendar.hasnans or not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("sessions must be unique trading dates in ascending order")
    blocks = pd.DatetimeIndex(_VALIDATION["blocks"])
    study_stop = pd.Timestamp(ML_STUDY_CUTOFF) + pd.Timedelta(days=1)
    if method == "blocked":
        periods = zip(blocks, [*blocks[1:], study_stop])
    elif method == "walk_forward":
        periods = ((pd.Timestamp(year, 1, 1), min(pd.Timestamp(year + 1, 1, 1), study_stop))
                   for year in walk_years if year <= ML_STUDY_CUTOFF.year)
    else:
        raise ValueError("method must be blocked or walk_forward")

    windows = pd.DataFrame({"date": _dates(rows["date"]), "label_end": _dates(rows["label_end"])})
    windows = research_only(research_only(windows, cutoff=ML_STUDY_CUTOFF),
                            column="label_end", cutoff=ML_STUDY_CUTOFF)
    windows = windows.loc[windows["date"] >= blocks[0]]
    signal = calendar.get_indexer(windows["date"])
    end = calendar.get_indexer(windows["label_end"])
    if (signal < 0).any() or (end < 0).any():
        raise ValueError("eligible signal and label_end dates must be trading sessions")
    if (end < signal).any():
        raise ValueError("label_end precedes its signal date")

    positions = windows.index.to_numpy()
    gap = _VALIDATION["purge_sessions"]
    for start, stop in periods:
        left, right = calendar.searchsorted([start, stop])
        test = (signal >= left) & (signal < right)
        train = (signal < left - gap) & (end < left)
        if method == "blocked":
            # A delayed label (e.g. a suspension) may outlast the fixed embargo.
            last_test_end = end[test].max(initial=right - 1)
            train |= (signal >= right + gap) & (signal > last_test_end)
        yield Fold(start, stop, positions[train], positions[test])


def oos_predictions(rows, sessions, method, estimator, features, target, *,
                    realized_r=None, param_grid=None, scoring=None):
    """Fit a fresh sklearn estimator/pipeline per fold and score only its test rows.

    Supply point-in-time feature columns and rows with valid outcomes for the
    chosen label. Put scaling and feature selection in the pipeline. For tuning,
    pass param_grid and scoring: inner splits use the same purged protocol on
    outer training rows. Binary outcomes use 0/1 and require a realized R column.
    If supplied, episode_first marks the true first candidate day of each episode.
    """
    features = list(features)
    if not features or set(features) & {target, realized_r, "label_end"}:
        raise ValueError("features must be nonempty and exclude outcome columns")
    binary = is_classifier(estimator)
    if binary and realized_r is None:
        raise ValueError("classification requires realized_r")
    if not binary and not is_regressor(estimator):
        raise ValueError("expected a classifier or regressor")
    if param_grid is not None and scoring is None:
        raise ValueError("supply a training-fold scoring criterion for tuning")

    parts = []
    for fold in study_folds(rows, sessions, method):
        if not len(fold.test):
            continue
        if not len(fold.train):
            raise ValueError(f"no eligible training rows for {fold.start.date()}")
        train = rows.iloc[fold.train]
        test = rows.iloc[fold.test]
        model = clone(estimator)
        if param_grid is not None:
            # Earlier study years provide past-only inner validation even for
            # the first configured outer walk-forward year.
            inner_years = range(_VALIDATION["blocks"][0].year + 1, fold.start.year)
            inner = [(f.train, f.test) for f in _folds(train, sessions, method, inner_years)
                     if len(f.train) and len(f.test)]
            if not inner:
                raise ValueError(f"no purged inner folds for tuning at {fold.start.date()}")
            model = GridSearchCV(model, param_grid, scoring=scoring, cv=inner, error_score="raise")
        model.fit(train[features], train[target])
        part = pd.DataFrame({"row": fold.test, "date": _dates(test["date"]), "method": method,
                             "fold": fold.start, "actual": test[target].to_numpy()})
        if binary:
            if set(model.classes_) != {0, 1}:
                raise ValueError("both binary classes (0 and 1) are needed in training")
            positive = list(model.classes_).index(1)
            part["prediction"] = model.predict_proba(test[features])[:, positive]
            part["realized_r"] = test[realized_r].to_numpy()
            if "episode_first" in test:
                part["episode_first"] = test["episode_first"].to_numpy()
        else:
            part["prediction"] = model.predict(test[features])
        parts.append(part)
    if not parts:
        raise ValueError("no eligible test rows")
    return pd.concat(parts, ignore_index=True)


def _groups(oos):
    if oos.duplicated(["method", "row"]).any():
        raise ValueError("duplicate out-of-sample prediction for a row and method")
    for method, frame in oos.groupby("method"):
        for period, key in (("block", frame["fold"]), ("year", frame["date"].dt.year)):
            for value, group in frame.groupby(key):
                label = value.date().isoformat() if period == "block" else str(value)
                yield {"method": method, "period": period, "period_label": label}, group


def _expected_r(group):
    """Include all ties at each top-k boundary and report the resulting counts."""
    result = {"n": len(group), "mean_r_all": group["realized_r"].mean()}
    for name, fraction in (("decile", 0.1), ("quintile", 0.2)):
        top = group.nlargest(int(np.ceil(len(group) * fraction)), "prediction", keep="all")
        result[f"n_top_{name}"] = len(top)
        result[f"mean_r_top_{name}"] = top["realized_r"].mean()
    return result


def classification_report(oos, bins=10):
    """Return (metrics, reliability) by test block and calendar year from oos_predictions.

    Reliability uses fixed equal-width bins, including zero and one. Single-class
    groups have undefined AUC. Optional episode metrics rank first days only.
    """
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    if not (oos["actual"].isin([0, 1]).all() and oos["prediction"].between(0, 1).fillna(False).all()
            and np.isfinite(oos["realized_r"]).fillna(False).all()):
        raise ValueError("expected binary outcomes, probabilities in [0, 1] and finite realized R")
    if "episode_first" in oos and not oos["episode_first"].isin([True, False]).all():
        raise ValueError("episode_first must be a complete boolean flag")

    metrics, reliability = [], []
    for key, group in _groups(oos):
        y, p = group["actual"], group["prediction"]
        auc = roc_auc_score(y, p) if y.nunique() == 2 else np.nan
        record = {**key, "auc": auc, "brier": brier_score_loss(y, p), **_expected_r(group)}
        if "episode_first" in group:
            first = _expected_r(group[group["episode_first"].astype(bool)])
            record.update({f"episode_{k}": v for k, v in first.items()})
        metrics.append(record)
        ids = np.minimum((p * bins).astype(int), bins - 1)
        table = group.groupby(ids).agg(n=("actual", "size"), mean_probability=("prediction", "mean"),
                                       observed_rate=("actual", "mean")).reindex(range(bins))
        table["n"] = table["n"].fillna(0).astype(int)
        table["lower"] = table.index / bins
        table["upper"] = (table.index + 1) / bins
        reliability.append(table.assign(**key))
    return pd.DataFrame(metrics), pd.concat(reliability, ignore_index=True)


def regression_report(oos, n_predictors):
    """Held-out adjusted R² for a regression with a common predictor count (excluding intercept)."""
    if not isinstance(n_predictors, (int, np.integer)) or n_predictors < 0:
        raise ValueError("n_predictors must be a nonnegative integer")
    if not np.isfinite(oos[["actual", "prediction"]].to_numpy()).all():
        raise ValueError("expected finite regression outcomes and predictions")
    metrics = []
    for key, group in _groups(oos):
        y = group["actual"]
        n = len(y)
        total = ((y - y.mean()) ** 2).sum()
        adjusted = np.nan
        if n > n_predictors + 1 and total > 0:
            residual = ((y - group["prediction"]) ** 2).sum()
            adjusted = 1 - (residual / total) * (n - 1) / (n - n_predictors - 1)
        metrics.append({**key, "n": n, "adjusted_r2": adjusted})
    return pd.DataFrame(metrics)
