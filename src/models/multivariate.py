"""The multivariate study candidate study. Run with python -m src.models.multivariate."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import tempfile
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import ML_STUDY_CUTOFF
from src.models import single_factors as single
from src.models import validation

DATA = Path("data/processed/ml")
REPORTS = Path("results/ml")
CATEGORIES = ("size_group", "channel_scale", "rider_name", "nearest_support", "industry")
MODELS = ("logistic", "lightgbm", "forward_20", "forward_60")
TUNING_LIMIT = 150_000
SEED = 33
AUDIT = ContextVar("multivariate_fit_audit", default=None)


def factor_types(frame):
    cats = [c for c in frame if c in CATEGORIES]
    binary = [c for c in frame if c not in cats and
              (pd.api.types.is_bool_dtype(frame[c]) or
               pd.api.types.infer_dtype(frame[c], skipna=True) == "boolean")]
    return tuple(c for c in frame if c not in binary + cats), tuple(binary), tuple(cats)


def prepare_values(frame, types):
    """Stateless storage conversion. All distribution-dependent work stays in fit."""
    numeric, binary, cats = types
    result = frame[list(numeric + binary)].astype(np.float32).replace([np.inf, -np.inf], np.nan)
    for name in cats:
        result[name] = frame[name].astype("string").fillna("<missing>").astype("category")
    return result


class FactorEncoder(TransformerMixin, BaseEstimator):
    """Training medians, standard deviations and pooled rare categories."""
    def __init__(self, types, min_frequency=0.005):
        self.types = types
        self.min_frequency = min_frequency

    def fit(self, X, y=None):
        numeric, binary, cats = self.types
        self.centers_, self.scales_, self.medians_ = {}, {}, {}
        self.groups_, self.names_ = {}, []
        for name in numeric + binary:
            a = X[name].to_numpy(dtype=np.float32, na_value=np.nan)
            valid = a[np.isfinite(a)]
            median = float(np.median(valid)) if name in numeric and len(valid) else 0.
            self.medians_[name] = median
            values = np.where(np.isfinite(a), a, median)
            self.centers_[name] = values.mean(dtype=np.float64) if name in numeric else 0.
            sd = values.std(dtype=np.float64) if name in numeric else 1.
            self.scales_[name] = sd or 1.
            idx = len(self.names_)
            self.names_.append(name)
            # Keep a numeric missing indicator even for an all-observed training column.
            if name in numeric or len(valid) != len(a):
                self.names_.append(name + "__missing")
            self.groups_[name] = slice(idx, len(self.names_))
        self.encoders_ = {}
        for name in cats:
            enc = OneHotEncoder(min_frequency=self.min_frequency, drop="first",
                                handle_unknown="infrequent_if_exist", sparse_output=False,
                                dtype=np.float32).fit(X[[name]])
            self.encoders_[name] = enc
            idx = len(self.names_)
            self.names_.extend(enc.get_feature_names_out([name]))
            self.groups_[name] = slice(idx, len(self.names_))
        return self

    def transform(self, X):
        numeric, binary, cats = self.types
        a = np.empty((len(X), len(self.names_)), dtype=np.float32, order="F")
        for name in numeric + binary:
            values = X[name].to_numpy(dtype=np.float32, na_value=np.nan)
            col = self.groups_[name].start
            missing = ~np.isfinite(values)
            a[:, col] = (np.where(missing, self.medians_[name], values)
                         - self.centers_[name]) / self.scales_[name]
            if self.groups_[name].stop > col + 1:
                a[:, col + 1] = missing
        with warnings.catch_warnings():
            # Unknown levels are expected on held-out dates and handled by the encoder.
            warnings.filterwarnings("ignore", message="Found unknown categories in columns",
                                    category=UserWarning, module="sklearn.preprocessing._encoders")
            for name in cats:
                a[:, self.groups_[name]] = self.encoders_[name].transform(X[[name]])
        return a


def index_key(index):
    return hashlib.blake2b(np.asarray(index, dtype=np.int64).tobytes(), digest_size=16).digest()


class StudyPipeline(Pipeline):
    """Observe the validation framework actual fits and retain its refits for test-fold interpretation."""
    def fit(self, X, y=None, **params):
        audit = AUDIT.get()
        if audit is None:
            return super().fit(X, y, **params)
        fold = audit["outer"].get(index_key(X.index))
        parameter = self[-1].get_params()[audit["parameter"]]
        kind = "inner" if fold is None else "outer"
        audit["counts"][kind, parameter] += 1
        if audit.get("trace") is not None:
            audit["trace"].append((kind, X.index.copy()))
        super().fit(X, y, **params)
        if fold is not None:
            audit["models"][fold] = self
            audit["means"][fold] = float(np.mean(y))
        return self


def specification(name, types):
    if name == "logistic":
        model = LogisticRegression(solver="lbfgs", max_iter=2000, tol=1e-5)
        param, values, scoring = "C", [0.01, 0.1], "roc_auc"
    elif name == "lightgbm":
        model = LGBMClassifier(n_estimators=64, learning_rate=.05, min_child_samples=500,
                               subsample=.8, subsample_freq=1, colsample_bytree=.8,
                               reg_lambda=5., verbosity=-1, n_jobs=-1, random_state=SEED,
                               deterministic=True, force_col_wise=True)
        param, values, scoring = "num_leaves", [7, 15], "roc_auc"
    elif name in MODELS[2:]:
        model = Ridge(solver="cholesky")
        param, values, scoring = "alpha", [100., 1000.], "neg_mean_squared_error"
    else:
        raise ValueError(f"Unknown the multivariate study model {name}")
    pipe = StudyPipeline([("encode", FactorEncoder(types)), ("model", model)])
    return pipe, {"model__" + param: values}, scoring, param


@contextmanager
def only_fold(fold):
    """the validation framework exposes a fold iterator but no outer-fold selector.

    Scope its public iterator to one precomputed the validation framework fold in this worker.
    the validation framework constructs its purged inner splits separately. Workers are processes.
    """
    original = validation.study_folds
    validation.study_folds = lambda rows, sessions, method: iter((fold,))
    try:
        yield
    finally:
        validation.study_folds = original


def nested_fit(frame, sessions, method, name, types, target, fold, trace=None):
    features = list(sum(types, ()))
    pipe, grid, scoring, parameter = specification(name, types)
    train = fold.train
    if len(train) > TUNING_LIMIT:
        rng = np.random.default_rng(SEED)
        train = np.sort(rng.choice(train, TUNING_LIMIT, replace=False))
    tuning_fold = validation.Fold(fold.start, fold.stop, train, fold.test)
    audit = dict(outer={index_key(frame.index[train]): fold.start}, models={}, means={},
                 parameter=parameter, counts=Counter(), trace=trace)
    token = AUDIT.set(audit)
    kwargs = dict(realized_r="r" if target == "hit" else None)
    try:
        with only_fold(tuning_fold):
            predictions = validation.oos_predictions(
                frame, sessions, method, pipe, features, target,
                param_grid=grid, scoring=scoring, **kwargs)
        if len(train) < len(fold.train):
            # the validation framework refits the winning setting on the sampled cohort. Transfer
            # only that setting to a fresh pipeline for its all-row refit.
            best = audit["models"].pop(fold.start)[-1].get_params()[parameter]
            pipe.set_params(**{"model__" + parameter: best})
            audit["outer"] = {index_key(frame.index[fold.train]): fold.start}
            with only_fold(fold):
                predictions = validation.oos_predictions(
                    frame, sessions, method, pipe, features, target, **kwargs)
    finally:
        AUDIT.reset(token)
    if set(predictions.fold.unique()) != {fold.start} or fold.start not in audit["models"]:
        raise RuntimeError("Could not match the validation framework refit to its held-out predictions")
    return predictions, audit


def load_study():
    rows, sessions, factors, labels = single.load_inputs()
    cutoff = pd.Timestamp(ML_STUDY_CUTOFF)
    assert rows.label_end.max() <= cutoff and sessions.max() <= cutoff
    cutoff_local = cutoff.tz_localize("Asia/Kolkata")
    filters = [("date", "<=", cutoff_local)]
    keys = ["isin", "date"]
    candidates = pd.read_parquet(DATA / "candidates.parquet", filters=filters,
                                 columns=keys + ["episode_first", "episode_id", "entry_date"])
    for name in ["date", "entry_date"]:
        candidates[name] = candidates[name].dt.tz_localize(None)
    windows = single.window_rows(candidates, sessions, 60).reset_index(drop=True)
    pd.testing.assert_frame_equal(rows, windows[rows.columns])
    check = labels.columns[0]
    returns = pd.read_parquet(DATA / "labels.parquet", filters=filters,
                              columns=keys + ["forward_20", "forward_60", check])
    returns["date"] = returns.date.dt.tz_localize(None)
    extra = windows.merge(returns, on=keys, how="left", validate="one_to_one", indicator=True)
    assert extra._merge.eq("both").all()
    pd.testing.assert_series_equal(labels[check], extra[check], check_dtype=False)
    types = factor_types(factors)
    return rows, sessions, prepare_values(factors, types), labels, extra, types


def top_mean(scores, r, share):
    scores = np.asarray(scores)
    count = max(1, int(np.ceil(len(scores) * share)))
    threshold = np.partition(scores, -count)[-count]
    return float(np.mean(np.asarray(r)[scores >= threshold], dtype=np.float64))


def permutation_drops(pipe, X, actual, realized_r, seed=33):
    """One common permutation per fold, moving every encoded column of a factor together."""
    enc, model = pipe.steps[0][1], pipe[-1]
    matrix = enc.transform(X)
    order = np.random.default_rng(seed).permutation(len(X))
    if isinstance(model, LogisticRegression):
        base = model.decision_function(matrix)
    else:
        base = model.booster_.predict(matrix, num_threads=model.n_jobs)
    auc = roc_auc_score(actual, base)
    top = top_mean(base, realized_r, .2)
    for name, cols in enc.groups_.items():
        original = matrix[:, cols].copy()
        if isinstance(model, LogisticRegression):
            contribution = original @ model.coef_[0, cols]
            score = base + (contribution[order] - contribution)
        else:
            matrix[:, cols] = original[order]
            score = model.booster_.predict(matrix, num_threads=model.n_jobs)
            matrix[:, cols] = original
        yield dict(factor=name, auc_drop=auc-roc_auc_score(actual, score),
                   quintile_r_drop=top-top_mean(score, realized_r, .2), n=len(X))


def class_tables(oos):
    out = []
    for population, group in [("all", oos), ("episode_first", oos[oos.episode_first])]:
        if group.empty:
            continue
        pooled = group.assign(fold=pd.Timestamp("2000-01-01"))
        for is_pool, part in [(False, group), (True, pooled)]:
            summary, calibration = validation.classification_report(part)
            for kind, t in [("classification", summary), ("calibration", calibration)]:
                if is_pool:
                    t = t[t.period.eq("block")].assign(period="pooled", period_label="all")
                out.append(t.loc[:, ~t.columns.str.startswith("episode_")].assign(
                    kind=kind, population=population))
        baseline = single.metrics(group.assign(hit=group.actual, r=group.realized_r, group="all"),
                                  ["all", "missing"])
        pooled_row = out[-2].iloc[0]
        if not np.isclose(baseline["mean_r"], pooled_row.mean_r_all, equal_nan=True):
            raise ValueError("All-candidate baseline disagrees with the single-factor study")
    return pd.concat(out, ignore_index=True)


def regression_tables(oos, folds):
    # A calendar year may cross a blocked-fold boundary. Use the larger design
    # dimension for its finite-sample adjustment, on both reference baselines.
    oos = oos.astype({"actual": "float64", "prediction": "float64"})
    dimensions = folds.set_index("fold").n_predictors
    tables = []
    for population, rows in [("all", oos), ("episode_first", oos[oos.episode_first])]:
        if rows.empty:
            continue
        groups = [("pooled", "all", rows)]
        groups += [("block", str(k.date()), g) for k, g in rows.groupby("fold")]
        groups += [("year", str(k), g) for k, g in rows.groupby(rows.date.dt.year)]
        for period, label, g in groups:
            p = int(g.fold.map(dimensions).max())
            # One artificial block lets the validation framework compute the exact test-mean
            # statistic on this group, including mixed-fold years and pooling.
            t = validation.regression_report(g.assign(fold=pd.Timestamp("2000-01-01")), p)
            test_mean = t.loc[t.period.eq("block"), "adjusted_r2"].item()
            y, pred = g.actual.to_numpy(dtype=float), g.prediction.to_numpy(dtype=float)
            sse = np.sum((y - pred)**2)
            reference = np.sum((y - g.train_mean.to_numpy())**2)
            n = len(y)
            train_mean = 1 - (sse/reference)*(n-1)/(n-p-1) if reference and n > p+1 else np.nan
            tables.append(dict(kind="regression", period=period, period_label=label, n=n,
                               population=population, n_predictors=p, adjusted_r2=test_mean,
                               adjusted_r2_train_mean=train_mean))
    return pd.DataFrame(tables)


def numeric_gram(values):
    """Accumulate centered training cross-products once for iterative VIF pruning."""
    gram = np.zeros((values.shape[1], values.shape[1]))
    sums = np.zeros(values.shape[1])
    for start in range(0, len(values), 8192):
        block = values[start:start+8192].astype(float)
        gram += block.T @ block
        sums += block.sum(axis=0)
    return gram - np.outer(sums, sums) / len(values)


def vif_from_gram(gram):
    """Return infinity for an exact dependency, NaN for a constant."""

    scale = np.sqrt(np.maximum(0., np.diag(gram)))
    nonconstant = scale > 1e-9
    corr = gram[np.ix_(nonconstant, nonconstant)] / np.outer(scale[nonconstant], scale[nonconstant])
    if not corr.size:
        return np.full(len(scale), np.nan)
    eig, vectors = np.linalg.eigh(corr)
    kept = eig > np.max(eig)*1e-12
    vif = np.sum(vectors[:, kept]**2 / eig[kept], axis=1)
    vif[np.sum(vectors[:, ~kept]**2, axis=1) > 1e-10] = np.inf
    result = np.full(len(scale), np.nan)
    result[nonconstant] = vif
    return result


def independent_columns(matrix):
    """Select identifiable columns for unpenalized inference only, retaining intercept."""
    gram = np.zeros((matrix.shape[1], matrix.shape[1]))
    for start in range(0, len(matrix), 8192):
        chunk = matrix[start:start+8192].astype(float)
        gram += chunk.T @ chunk
    scale = np.sqrt(np.maximum(np.diag(gram), 0))
    scaled = gram / np.outer(np.where(scale, scale, 1.), np.where(scale, scale, 1.))
    kept = []
    for i in np.flatnonzero(scale > 0):
        if not kept or scaled[i, i] - scaled[i, kept] @ np.linalg.solve(
                scaled[np.ix_(kept, kept)], scaled[kept, i]) > 1e-9:
            kept.append(i)
    return kept


def interpret(enc, train, episodes):
    design = enc.transform(train)
    numeric = enc.types[0]
    positions = [enc.groups_[key].start for key in numeric]
    values = design[:, positions]
    gram = numeric_gram(values)
    del values
    vif = vif_from_gram(gram)
    active = list(np.flatnonzero(~np.isnan(vif)))
    remaining = vif[active]
    removed = []
    while active and remaining.max() > 10:
        removed.append(active.pop(int(np.argmax(remaining))))
        remaining = vif_from_gram(gram[np.ix_(active, active)])
    vifs = pd.DataFrame(dict(kind="vif", factor=numeric, vif=vif,
                             removed_for_vif=[i in removed for i in range(len(numeric))]))
    names = ["intercept", *enc.names_]
    x = np.empty((len(train), len(names)), order="F", dtype=np.float32)
    x[:, 0], x[:, 1:] = 1., design
    del design
    allowed = np.delete(np.arange(len(names)), [1 + positions[i] for i in removed])
    keep = allowed[independent_columns(x[:, allowed])]
    phi = x[:, keep]
    del x
    if episodes.isna().any() or episodes.nunique() < 2:
        raise ValueError("Episode-clustered inference requires valid episode IDs")
    model = sm.Logit(train.hit.to_numpy(dtype=float), phi, check_rank=False)
    groups = {"groups": pd.factorize(episodes)[0]}
    coef = pd.DataFrame(dict(kind="coefficient", factor=names, n=len(train),
                             clusters=episodes.nunique(), coefficient=np.nan, cluster_se=np.nan, status=""))
    # Interpretation only (not used for held-out results): Newton, then BFGS; if neither converges with finite
    # clustered errors (e.g. quasi-separation by sparse indicators), record that and carry on.
    fit = None
    for method, iters in (("newton", 80), ("bfgs", 600)):
        try:
            trial = model.fit(method=method, maxiter=iters, disp=False, cov_type="cluster", cov_kwds=groups)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if trial.mle_retvals.get("converged") and np.all(np.isfinite(trial.bse)):
            fit = trial
            coef["status"] = f"converged ({method})"
            break
    if fit is None:
        coef["status"] = "not converged: coefficients not reported"
        return [vifs, coef]
    coef.loc[keep, ["coefficient", "cluster_se"]] = np.column_stack([fit.params, fit.bse])
    return [vifs, coef]


@dataclass
class Study:
    sessions: pd.DatetimeIndex
    factors: pd.DataFrame
    extra: pd.DataFrame
    types: tuple
    cohorts: dict
    last_walk: pd.Timestamp


def prepare_study(sample):
    rows, sessions, factors, labels, extra, types = load_study()
    if sample < 1:
        ids = rows.sample(frac=sample, random_state=SEED).sort_index().index
        rows, factors, labels, extra = (x.loc[ids] for x in (rows, factors, labels, extra))
    choices, _ = single.choose_pairs(rows, sessions, labels)
    cohorts = {}
    for method, pair, selected, cohort in single.prediction_inputs(rows, labels, choices):
        for fold in validation.study_folds(cohort, sessions, method):
            if fold.start in selected:
                for name in MODELS[:2]:
                    cohorts[method, name, fold.start] = cohort, fold, pair
    for name in MODELS[2:]:
        cohort = rows[np.isfinite(extra[name])].assign(**{name: extra[name]})
        for method in ("walk_forward", "blocked"):
            for fold in validation.study_folds(cohort, sessions, method):
                cohorts[method, name, fold.start] = cohort, fold, name
    return Study(sessions, factors, extra, types, cohorts,
                 max(start for method, start in choices if method == "walk_forward"))


def checkpoint(root, key):
    method, name, start = key
    return root / method / name / start.date().isoformat()


def finish_fold(study, root, key):
    dest = checkpoint(root, key)
    if dest.is_dir():
        return
    method, name, start = key
    clock = monotonic()
    cohort, fold, pair = study.cohorts[key]
    target = "hit" if name in MODELS[:2] else name
    frame = cohort.join(study.factors)
    oos, audit = nested_fit(frame, study.sessions, method, name, study.types, target, fold)
    ids = frame.index.take(oos.row)
    oos["signal_id"] = ids
    oos["episode_first"] = frame.episode_first.loc[ids].to_numpy()
    oos["train_mean"] = audit["means"][start]
    pipe = audit["models"][start]
    enc = pipe.named_steps["encode"]
    parameter = audit["parameter"]
    meta = dict(method=method, model=name, fold=str(start.date()), pair=pair,
                n_train=len(fold.train), n_test=len(oos), n_tune=min(len(fold.train), TUNING_LIMIT),
                n_predictors=len(enc.names_), parameter=parameter, value=pipe[-1].get_params()[parameter],
                inner_fits=sum(v for (kind, _), v in audit["counts"].items() if kind == "inner"),
                refits=sum(v for (kind, _), v in audit["counts"].items() if kind == "outer"),
                interpretation_fits=0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        # Rename the whole directory so interrupted work never appears complete.
        stage = Path(tmp) / "fold"
        stage.mkdir()
        oos.to_parquet(stage / "predictions.parquet", index=False)
        if target == "hit":
            importance = permutation_drops(pipe, study.factors.loc[ids], oos.actual.to_numpy(),
                                           oos.realized_r.to_numpy())
            pd.DataFrame(importance).to_parquet(stage / "importance.parquet", index=False)
        if name == "logistic" and method == "walk_forward" and start == study.last_walk:
            train = frame.iloc[fold.train]
            vifs, coefficients = interpret(enc, train, study.extra.loc[train.index, "episode_id"])
            vifs.to_parquet(stage / "vif.parquet", index=False)
            coefficients.to_parquet(stage / "coefficients.parquet", index=False)
            meta["interpretation_fits"] = 1
        meta["seconds"] = round(monotonic() - clock, 2)
        (stage / "fit.json").write_text(json.dumps(meta, indent=2) + "\n")
        stage.rename(dest)
    print(f"{method} {name} {start.date()} · {len(oos):,} held out · {meta['seconds']:.1f}s", flush=True)


def atomic_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(content)
    Path(f.name).replace(path)


def record_configurations(path, meta, sample):
    """Replace this run's cumulative counts when additional checkpoints arrive."""
    label = "smoke" if sample < 1 else "full"
    start = f"<!-- the multivariate study {label} fits -->"
    end = f"<!-- end the multivariate study {label} fits -->"
    counts = meta.groupby("method").agg(
        model_folds=("model", "size"), inner_fits=("inner_fits", "sum"),
        refits=("refits", "sum"), clustered_logit=("interpretation_fits", "sum"))
    counts["total_fits"] = counts.inner_fits + counts.refits + counts.clustered_logit
    section = "\n".join([start, f"## the multivariate study models · {label} run", "",
                         f"Candidate sampling fraction {sample:g}. "
                         f"The completed checkpoints contain **{counts.total_fits.sum()} fits**. "
                         "Each inner-fold parameter fit and each refit counts once. "
                         "Permutation, episode, calendar and report-only calculations reuse predictions or models.",
                         "", single.table(counts.reset_index()), end])
    previous = path.read_text() if path.exists() else ""
    before, found, tail = previous.partition(start)
    if found:
        _, closed, after = tail.partition(end)
        if not closed:
            raise ValueError(f"Incomplete the multivariate study {label} count section in {path}")
        updated = before + section + after
    else:
        updated = previous.rstrip() + "\n\n" + section + "\n"
    if updated != previous:
        atomic_text(path, updated)


def report(root, output):
    paths = sorted(root.glob("*/*/*/fit.json"))
    if not paths:
        raise ValueError(f"No completed folds under {root}")
    manifest = json.loads((root / "run.json").read_text())
    meta = pd.DataFrame([json.loads(p.read_text()) for p in paths])
    meta["path"] = [p.parent for p in paths]
    counts = meta[["inner_fits", "refits", "interpretation_fits"]].sum()
    title = "# the multivariate study models" + (" · smoke run" if manifest["sample"] < 1 else "")
    lines = [title, "",
             f"Study cutoff {ML_STUDY_CUTOFF}. Candidate sampling fraction {manifest['sample']:g}. "
             f"Includes {len(meta)} completed model folds and {int(counts.sum())} fits "
             f"({counts.inner_fits} inner, {counts.refits} refits, {counts.interpretation_fits} clustered logit).",
             "", "Classification ranks candidates for each training fold’s selected after-cost R outcome. "
             "The all-candidate mean R is the baseline within each population and period. "
             "Calibration uses ten equal-width probability bins. Permutation drops compare the original "
             "held-out ranking with one seeded shuffle of all encoded columns for each factor. "
             "For ridge, the training-mean reference uses each observation’s own fold. "
             "The adjustment uses the largest encoded predictor count in a pooled period.", ""]
    for (method, model), records in meta.groupby(["method", "model"]):
        lines.extend([f"## {method} · {model}", "",
                      single.table(records[["fold", "pair", "parameter", "value", "n_train", "n_test",
                                            "n_tune", "n_predictors", "inner_fits", "refits"]]), ""])
        oos = pd.concat([pd.read_parquet(p / "predictions.parquet") for p in records.path],
                        ignore_index=True)
        # the validation framework row numbers are local to a pair cohort. The candidate ID is
        # unique across pair-specific cohorts when combining held-out folds.
        oos["row"] = oos.signal_id
        if oos.row.duplicated().any():
            raise ValueError("Duplicate held-out candidates within method and model")
        if model in MODELS[:2]:
            tables = class_tables(oos)
            for kind, cols in [
                ("classification", ["n", "auc", "brier", "mean_r_all", "n_top_decile",
                                    "mean_r_top_decile", "n_top_quintile", "mean_r_top_quintile"]),
                ("calibration", ["lower", "upper", "n", "mean_probability", "observed_rate"])]:
                t = tables[tables.kind.eq(kind)]
                lines += [f"### {kind.capitalize()}", "",
                          single.table(t[["population", "period", "period_label", *cols]]), ""]
            importance = pd.concat([pd.read_parquet(p / "importance.parquet").assign(fold=p.name)
                                    for p in records.path])
            lines += ["### Test-fold permutation importance", "",
                      single.table(importance.sort_values(["fold", "auc_drop"], ascending=[True, False])), ""]
        else:
            t = regression_tables(oos, records.assign(fold=pd.to_datetime(records.fold)))
            lines += [single.table(t.drop(columns="kind")), ""]
        for p in records.path:
            if (p / "vif.parquet").exists():
                v = pd.read_parquet(p / "vif.parquet")
                lines += ["### Numeric factors with initial VIF above 10", "",
                          single.table(v[v.vif.gt(10)].drop(columns="kind")), "",
                          "### Interpretation-only logit with episode-clustered standard errors", "",
                          "The inference design iteratively drops the highest numeric VIF above 10, "
                          "then excludes constants and exact linear dependencies. Blank coefficients "
                          "denote excluded terms. Predictive fits retain every factor.", "",
                          single.table(pd.read_parquet(p / "coefficients.parquet").drop(columns="kind")), ""]
    atomic_text(output, "\n".join(lines))
    if root.resolve() in ((DATA / "multivariate_folds").resolve(), (DATA / "multivariate_smoke").resolve()):
        record_configurations(REPORTS / "configurations.md", meta, manifest["sample"])


def ensure_manifest(root, sample):
    manifest = dict(version=1, sample=sample, seed=SEED, cutoff=str(ML_STUDY_CUTOFF),
                    inputs={p: (DATA / p).stat().st_mtime_ns for p in
                            ("factors.parquet", "labels.parquet", "candidates.parquet")})
    root.mkdir(parents=True, exist_ok=True)
    path = root / "run.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f"Inputs or sampling changed. Choose a separate --output-dir for {root}")
    else:
        atomic_text(path, json.dumps(manifest, indent=2) + "\n")


def worker_init(sample):
    global worker_study
    worker_study = prepare_study(sample)


def worker_run(task):
    root, key = task
    finish_fold(worker_study, root, key)


def run(args):
    root = args.output_dir or DATA / ("multivariate_folds" if args.sample == 1 else "multivariate_smoke")
    output = REPORTS / "multivariate_models.md" if root == DATA / "multivariate_folds" else root / "multivariate_models.md"
    if args.report_only:
        report(root, output)
        return
    ensure_manifest(root, args.sample)
    study = prepare_study(args.sample)
    keys = []
    for method in ("walk_forward", "blocked") if args.method == "all" else (args.method,):
        starts = sorted({k[2] for k in study.cohorts if k[0] == method})[:args.folds]
        for start in starts:
            for model in MODELS:
                key = method, model, start
                if not checkpoint(root, key).is_dir():
                    keys.append(key)
    if args.workers == 1:
        for key in keys:
            finish_fold(study, root, key)
    elif keys:
        del study
        with ProcessPoolExecutor(max_workers=min(args.workers, len(keys)), initializer=worker_init,
                                 initargs=(args.sample,)) as pool:
            list(pool.map(worker_run, ((root, key) for key in keys)))
    report(root, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["blocked", "walk_forward", "all"], default="all")
    parser.add_argument("--sample", type=float, default=1.)
    parser.add_argument("--folds", type=int, help="first N chronological folds of each method")
    parser.add_argument("--workers", type=int, default=1, help="concurrent fold processes")
    parser.add_argument("--output-dir", type=Path, help="separate checkpoint and report directory")
    parser.add_argument("--report-only", action="store_true", help="read only completed checkpoints")
    args = parser.parse_args()
    if not 0 < args.sample <= 1 or args.workers < 1 or (args.folds is not None and args.folds < 1):
        parser.error("require 0 < sample <= 1 and positive workers and folds")
    run(args)


if __name__ == "__main__":
    main()
