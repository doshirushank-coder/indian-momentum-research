"""Refit the final-model study chosen outer pipeline and verify its serialized predictions."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from src.backtest.ml_portfolio import DATA, THRESHOLDS
from src.models import dropone
from src.models.final_model import DEFAULT_ROOT

MODELS = DATA / "ml/wf_models"
KEY = ["isin", "date"]


def verify_saved(path, held, reference):
    artifact = joblib.load(path)
    scores, p = artifact["model"].predict(held)
    actual = held[KEY].assign(p=p, score=scores)
    paired = reference.merge(actual, on=KEY, how="outer", validate="1:1", indicator=True,
                             suffixes=("_saved", ""))
    if paired.empty or not paired._merge.eq("both").all():
        raise ValueError("Different held-out stock-days in refit and the final-model study")
    errors = {}
    for field in ("p", "score"):
        delta = (paired[field] - paired[field + "_saved"]).abs().to_numpy()
        if not np.isfinite(delta).all() or delta.max() > 1e-9:
            raise ValueError(f"the final-model study held-out {field} differs by {delta.max()}")
        errors[field] = float(delta.max())
    return errors


def refit(year, study, directory):
    start = pd.Timestamp(year, 1, 1)
    folder = DEFAULT_ROOT / "walk_forward" / str(start.date())
    choices = json.loads((folder / "fold.json").read_text())
    pair, frame, fold = dropone.cohort(study, "walk_forward", start)
    train, held = frame.iloc[fold.train], frame.iloc[fold.test]
    if (choices["method"] != "walk_forward" or choices["fold"] != str(start.date())
            or pair != choices["pair"] or pair != "next_avg__R3"
            or choices["threshold"] != THRESHOLDS[year]
            or len(train) != choices["training_rows"] or len(held) != choices["held_rows"]
            or train.label_end.max() >= start or not held.date.dt.year.eq(year).all()):
        raise ValueError(f"Inconsistent the final-model study fold {year}")
    # the final-model study already selected these hyperparameters inside this fold. Refit only the outer model.
    model = dropone.fit_ranking(train, study.types, choices["scorer"], choices["parameter"],
                                choices["logistic_c"])
    artifact = dict(model=model, types=study.types, choices=choices)
    path = directory / "model.joblib"
    joblib.dump(artifact, path)
    reference = pd.read_parquet(folder / "predictions.parquet", columns=[*KEY, "p", "score"])
    errors = verify_saved(path, held, reference)
    (directory / "verification.json").write_text(json.dumps(dict(rows=len(held), max_error=errors)))


def ensure_models(years):
    study = None
    MODELS.mkdir(parents=True, exist_ok=True)
    for year in years:
        dest = MODELS / str(year)
        if (dest / "verification.json").is_file():
            continue
        if study is None:
            study = dropone.load(1)
        with TemporaryDirectory(dir=MODELS) as tmp:
            stage = Path(tmp) / str(year)
            stage.mkdir()
            refit(year, study, stage)
            try:
                stage.rename(dest)
            except OSError:
                if not (dest / "verification.json").is_file():
                    raise
