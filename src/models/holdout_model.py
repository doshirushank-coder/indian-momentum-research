"""Fit the single the holdout study deployment model entirely within the study boundary."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

from src.backtest import ml_portfolio as portfolio
from src.backtest.ml_variant_inputs import REWARD, RISK, _with_dependencies, cand_mod
from src.config import ML_STUDY_CUTOFF
from src.models import dropone as d, final_model

ROOT = portfolio.ROOT
ML = portfolio.DATA / "ml"
MODEL = ML / "holdout_model"
CALENDAR = ML / "study_calendar.parquet"
FREEZE = portfolio.RESULTS / "frozen_holdout.md"
REFERENCE = portfolio.RESULTS / "frozen_model.md"
START = pd.Timestamp(ML_STUDY_CUTOFF) + pd.Timedelta(days=1)
PAIR = "next_avg__R3"
HASH_ROW = re.compile(r"^\| `([^`]+)` \| `([a-f0-9]{64})` \|$", re.MULTILINE)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def training_indices(rows, sessions, start):
    cfg = cand_mod.study_settings()["validation"]
    start = pd.Timestamp(start)
    if start > START:
        raise ValueError("Training boundary exceeds the study")
    signal = sessions.get_indexer(rows.date)
    stop = sessions.get_indexer(rows.label_end)
    if (signal < 0).any() or (stop < signal).any():
        raise ValueError("Invalid study window")
    return np.flatnonzero((rows.date >= pd.Timestamp(cfg["blocks"][0]))
                          & (signal < sessions.searchsorted(start) - cfg["purge_sessions"])
                          & (rows.label_end < start))


def fit(study, start=START):
    ids = training_indices(study.rows, study.sessions, start)
    rows = study.rows.iloc[ids].reset_index(drop=True)
    labels = study.labels.iloc[ids].reset_index(drop=True)
    features = study.factors.iloc[ids].reset_index(drop=True)
    assert rows.label_end.lt(start).all() and rows.label_end.lt(START).all()
    # the single-factor study accepts a fold provider. Bind just the deployment fold without
    # creating a synthetic future observation or changing validation globals.
    method = "walk_forward"
    fold = d.validation.Fold(start, start, np.arange(len(rows)), np.array([], dtype=int))
    selector = _with_dependencies(d.sf.choose_pairs, METHODS=(method,),
                                  validation=SimpleNamespace(study_folds=lambda *_: [fold]))
    choices, _ = selector(rows, study.sessions, labels)
    pair = choices[method, start][0]
    if pair != PAIR:
        raise ValueError(f"the single-factor study selected {pair}, expected {PAIR}")
    hit, r = labels[pair + "__hit"], labels[pair + "__r"]
    valid = hit.isin([0, 1]) & np.isfinite(r)
    rr = labels[REWARD] / labels[RISK]
    if not (labels.loc[valid, RISK].gt(0) & rr[valid].gt(0) & np.isfinite(rr[valid])).all():
        raise ValueError("Invalid planned reward/risk in training cohort")
    train = rows.assign(hit=hit, r=r, planned_rr=rr).join(features).loc[valid].reset_index(drop=True)
    train["hit"] = train.hit.astype(int)
    train["r"] = train.r.astype(float)
    threshold = final_model.choose_threshold(train)
    if threshold not in final_model.THRESHOLDS:
        raise ValueError("No eligible breadth threshold")
    # fit_full also computes diagnostics on its test indices. Supply one
    # training observation for that API, and discard its in-sample diagnostics.
    fold = d.validation.Fold(start, start, np.arange(len(train)), np.array([0]))
    full, model, _, _ = d.fit_full(train, study.sessions, method, fold, study.types, return_model=True)
    choices = {k: full[k] for k in ("scorer", "parameter", "logistic_c")}
    choices.update(pair=pair, threshold=threshold, training_rows=len(train), eligible_rows=len(rows),
                   start=str(pd.Timestamp(start).date()), first_signal=str(train.date.min().date()),
                   last_signal=str(train.date.max().date()), last_label_end=str(train.label_end.max().date()),
                   factors=model.names)
    return dict(model=model, types=study.types, choices=choices)


def study_calendar(path=CALENDAR):
    # Keep a separate, hashable input. Its upstream price file also contains
    # reserved dates, so only project the verified study dates on first use.
    if not path.exists():
        dates = portfolio.read_days(portfolio.PRICE_INDEX, [], None, portfolio.local_day(ML_STUDY_CUTOFF))
        dates = dates.sort_values("date", ignore_index=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            temp = Path(tmp) / path.name
            dates.to_parquet(temp, index=False)
            temp.replace(path)
    sessions = pd.DatetimeIndex(pd.read_parquet(path, columns=["date"]).date)
    if sessions.hasnans or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Invalid training session calendar")
    assert sessions.max() < portfolio.local_day(START)
    return sessions


def load_training():
    sessions = study_calendar()
    horizon = cand_mod.study_settings()["labels"]["horizon"]
    bounds = [("date", "<=", sessions[-horizon-1])]
    candidates = pd.read_parquet(portfolio.CANDIDATES, filters=bounds,
                                 columns=[*d.sf.KEY, "entry_date", "episode_first"])
    rows = d.sf.window_rows(candidates, sessions, horizon).reset_index(drop=True)
    index = pd.MultiIndex.from_frame(rows[d.sf.KEY])
    if not index.is_unique:
        raise ValueError("Duplicate study candidate keys")

    def aligned(path, columns=None):
        values = pd.read_parquet(path, columns=columns, filters=bounds).set_index(d.sf.KEY)
        positions = values.index.get_indexer(index)
        if (positions < 0).any():
            raise ValueError(f"Missing candidate keys in {path.name}")
        return values.take(positions).reset_index(drop=True)

    features = aligned(ML / "factors.parquet")
    d.check_groups(features.columns)
    types = d.mv.factor_types(features)
    features = d.mv.prepare_values(features, types)
    path = ML / "labels.parquet"
    schema = pd.read_parquet(path, filters=[("date", "<", sessions[0]), ("date", ">=", sessions[0])])
    outcomes = [c for c in schema if c.endswith(("__hit", "__r"))]
    labels = aligned(path, [*d.sf.KEY, *outcomes, RISK, REWARD])
    rows = rows.drop(columns="entry_date")
    for col in ("date", "label_end"):
        rows[col] = rows[col].dt.tz_localize(None)
    assert rows.label_end.lt(START).all()
    return d.Study(rows, sessions.tz_localize(None), features, types, labels, {})


def frozen_inputs():
    references = dict(HASH_ROW.findall(REFERENCE.read_text()))
    if not references:
        raise ValueError("Missing frozen input hashes")
    for path, expected in references.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Frozen input changed: {path}")
    return references


def main():
    if FREEZE.exists():
        raise FileExistsError(f"Freeze already exists: {FREEZE}")
    hashes = frozen_inputs()
    study = load_training()
    with d.threadpool_limits(limits=1):
        artifact = fit(study)
    choices = artifact["choices"]
    MODEL.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL) as tmp:
        tmp = Path(tmp)
        joblib.dump(artifact, tmp / "model.joblib")
        (tmp / "choices.json").write_text(json.dumps(choices, indent=2, allow_nan=False) + "\n")
        for path in tmp.iterdir():
            path.replace(MODEL / path.name)
    import sys
    paths = {Path(m.__file__).resolve() for m in list(sys.modules.values())
             if getattr(m, "__file__", None) and getattr(m, "__name__", "").startswith("src.")}
    paths.update([REFERENCE, Path(__file__).resolve(), ROOT / "src/backtest/ml_holdout.py", ROOT / "src/backtest/ml_portfolio_variants.py",
                  MODEL / "choices.json", MODEL / "model.joblib", CALENDAR])
    for path in sorted(paths):
        hashes[str(path.relative_to(ROOT))] = digest(path)
    lines = ["# the holdout study frozen holdout model", "",
             f"{choices['training_rows']:,} training rows from {choices['first_signal']} through "
             f"{choices['last_signal']}. Latest label end {choices['last_label_end']}.", "",
             f"Pair `{PAIR}`, logistic C {choices['logistic_c']}, scorer `{choices['scorer']}`, "
             f"parameter {choices['parameter']}, breadth threshold {choices['threshold']}%.", "",
             "## Model input columns", "", *[f"- `{n}`" for n in choices["factors"]], "",
             "Expected R also uses the row’s signal-close planned reward/risk.", "",
             "## SHA-256", "", "The training calendar is the study-only date projection of "
             "`data/raw/day/NSE_NIFTY 50.parquet`, captured in `study_calendar.parquet`.", "",
             "| File | SHA-256 |", "|---|---|",
             *[f"| `{k}` | `{v}` |" for k, v in sorted(hashes.items())], ""]
    with FREEZE.open("x") as stream:
        stream.write("\n".join(lines))


if __name__ == "__main__":
    main()
