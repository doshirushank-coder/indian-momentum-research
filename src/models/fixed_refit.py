"""Refit the price-only rerun models in the current ROOT using choices saved by the final-model study or the holdout study."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.models import dropone as d, final_model, holdout_model as hm


WALK_FORWARD = "walk_forward"
CHOICE_FIELDS = ("pair", "scorer", "parameter", "logistic_c", "threshold")
FREEZE = hm.FREEZE.with_name("price_only_freeze.md")


def fixed_choices(path):
    original = json.loads(path.read_text())
    return {key: original[key] for key in CHOICE_FIELDS}


def load_walk_forward(choices):
    # Use the final-model study loader and join only the signal-close geometry needed by the fixed pairs.
    rows, sessions, factors, labels, extra, types = d.mv.load_study()
    d.check_groups(factors.columns)
    columns = set()
    for choice in choices.values():
        stop, target = choice["pair"].split("__")
        columns.update((stop + "__risk_pct", target + "__reward_pct"))
    keys = d.sf.KEY
    geometry = pd.read_parquet(d.mv.DATA / "labels.parquet", columns=[*keys, *sorted(columns)])
    geometry["date"] = geometry.date.dt.tz_localize(None)
    aligned = extra[keys].merge(geometry, on=keys, how="left", sort=False, validate="1:1", indicator=True)
    if not aligned._merge.eq("both").all():
        raise ValueError("Study candidate missing from label geometry")
    aligned.index = rows.index
    pairs = {(WALK_FORWARD, pd.Timestamp(start)): (choice["pair"], None, None)
             for start, choice in choices.items()}
    return d.Study(rows.assign(isin=aligned["isin"]), sessions, factors, types,
                   labels.join(aligned[sorted(columns)]), pairs)


def fit_fixed(train, types, choice):
    return d.fit_ranking(train, types, choice["scorer"], choice["parameter"], choice["logistic_c"])


def write_fold(study, start, choice, dest):
    if dest.exists():
        raise FileExistsError(dest)
    pair, frame, fold = d.cohort(study, WALK_FORWARD, pd.Timestamp(start))
    if pair != choice["pair"]:
        raise ValueError("Fold pair differs from saved choice")
    train, held = frame.iloc[fold.train], frame.iloc[fold.test]
    with threadpool_limits(limits=1):
        scores, p = fit_fixed(train, study.types, choice).predict(held)
    columns = ["isin", "date", "fold", "hit", "r", "p", "score", "scorer",
               "planned_rr", "episode_first", final_model.BREADTH]
    preds = held[["isin", "date", "hit", "r", "planned_rr", "episode_first", final_model.BREADTH]].assign(
        fold=start, p=p, score=scores, scorer=choice["scorer"])[columns]
    if preds[["isin", "date"]].isna().any().any() or preds.duplicated(["isin", "date"]).any():
        raise ValueError("Invalid held-out candidate keys")
    meta = dict(choice, method=WALK_FORWARD, fold=start, training_rows=len(train), held_rows=len(held))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "fold"
        stage.mkdir()
        preds.to_parquet(stage / "predictions.parquet", index=False)
        (stage / "fold.json").write_text(json.dumps(meta, allow_nan=False) + "\n")
        stage.rename(dest)


def walk_forward(choices_dir, years, output):
    paths = (sorted(choices_dir.glob("????-01-01/fold.json")) if years is None else
             [choices_dir / f"{year:04d}-01-01/fold.json" for year in years])
    if not paths:
        raise ValueError(f"No walk-forward folds in {choices_dir}")
    choices = {path.parent.name: fixed_choices(path) for path in paths}
    for start in choices:
        if (output / start).exists():
            raise FileExistsError(output / start)
    study = load_walk_forward(choices)
    for start, choice in choices.items():
        write_fold(study, start, choice, output / start)


def fit_holdout(study, choice):
    if choice["pair"] != hm.PAIR:
        raise ValueError(f"Holdout model requires {hm.PAIR}")
    ids = hm.training_indices(study.rows, study.sessions, hm.START)
    rows, labels = study.rows.iloc[ids], study.labels.iloc[ids]
    if not rows.label_end.lt(hm.START).all():
        raise ValueError("Training label extends into the holdout")
    hit, r = labels[hm.PAIR + "__hit"], labels[hm.PAIR + "__r"]
    valid = hit.isin([0, 1]) & np.isfinite(r)
    rr = labels[hm.REWARD] / labels[hm.RISK]
    if not (labels.loc[valid, hm.RISK].gt(0) & rr[valid].gt(0) & np.isfinite(rr[valid])).all():
        raise ValueError("Invalid holdout training geometry")
    train = rows.assign(hit=hit, r=r, planned_rr=rr).join(study.factors.iloc[ids]).loc[valid]
    train = train.astype({"hit": int, "r": float})
    with threadpool_limits(limits=1):
        model = fit_fixed(train, study.types, choice)
    meta = dict(choice, training_rows=len(train), eligible_rows=len(rows), start=str(hm.START.date()),
                first_signal=str(train.date.min().date()), last_signal=str(train.date.max().date()),
                last_label_end=str(train.label_end.max().date()), factors=model.names)
    return dict(model=model, types=study.types, choices=meta)


def holdout(choices_path, freeze):
    dest = hm.MODEL
    if dest.exists() or freeze.exists():
        raise FileExistsError(dest if dest.exists() else freeze)
    artifact = fit_holdout(hm.load_training(), fixed_choices(choices_path))
    dest.parent.mkdir(parents=True, exist_ok=True)
    freeze.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        joblib.dump(artifact, stage / "model.joblib")
        (stage / "choices.json").write_text(json.dumps(artifact["choices"], indent=2, allow_nan=False) + "\n")
        lines = ["# the price-only rerun fixed-choice holdout refit", "", "| File | SHA-256 |", "|---|---|"]
        for path in sorted(stage.iterdir()):
            lines.append(f"| `{(dest / path.name).relative_to(hm.ROOT)}` | `{hm.digest(path)}` |")
        stage.rename(dest)
        with freeze.open("x") as stream:
            stream.write("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    wf = modes.add_parser("walk-forward")
    wf.add_argument("--choices-dir", type=Path, required=True)
    wf.add_argument("--years", nargs="+", type=int, help="Default: all saved years")
    deploy = modes.add_parser("holdout")
    deploy.add_argument("--choices", type=Path, required=True)
    deploy.add_argument("--freeze", type=Path, default=FREEZE)
    args = parser.parse_args(argv)
    if args.mode == "walk-forward":
        walk_forward(args.choices_dir, args.years, final_model.DEFAULT_ROOT / WALK_FORWARD)
    else:
        holdout(args.choices, args.freeze)


if __name__ == "__main__":
    main()
