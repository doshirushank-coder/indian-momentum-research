"""The final-model study held-out evaluation of the full factor set on the ML study calendar."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.config import ML_STUDY_CUTOFF
from src.models import dropone as d

DEFAULT_ROOT = d.mv.DATA / "final_folds"
REPORT = d.mv.REPORTS / "final_model_report.md"
LEDGER = d.mv.REPORTS / "configurations.md"
BREADTH = "breadth_above_ema50_pct"
THRESHOLDS = (20, 30, 40, 50, 60, 70)
SEEDS = (35, 36, 37)
STUDY = None


def auc(hit, values):
    return roc_auc_score(hit, values) if hit.nunique() == 2 else np.nan


def top_rows(rows, share):
    # the multivariate study/the factor-selection study include all ties at the percentile boundary.
    return rows.loc[rows.score >= rows.score.quantile(1 - share)]


def ranking_metrics(rows):
    result = dict(rows=len(rows), hit_auc=auc(rows.hit, rows.p), score_auc=auc(rows.hit, rows.score))
    for name, selected in (("all", rows), ("top20", top_rows(rows, .2)), ("top10", top_rows(rows, .1))):
        result.update({name + "_mean_R": selected.r.mean(), name + "_median_R": selected.r.median()})
    return result


def day_results(rows, min_candidates=5):
    """One observation per eligible signal date, including ties at the daily cutoff."""
    grouped = rows.groupby("date", sort=False)
    days = grouped.r.agg(candidates="size", day_mean="mean")
    cutoff = grouped.score.quantile(.8)
    selected = rows.loc[rows.score >= rows.date.map(cutoff)].groupby("date").r
    days = days.join(selected.agg(trades="size", top_mean="mean"))
    days["lift"] = days.top_mean - days.day_mean
    return days.loc[days.candidates >= min_candidates]


def within_day(rows):
    days = day_results(rows)
    return dict(days=len(days), trades=days.trades.sum(), mean_lift_R=days.lift.mean(),
                trade_weighted_lift_R=np.average(days.lift, weights=days.trades) if len(days) else np.nan,
                candidate_weighted_lift_R=np.average(days.lift, weights=days.candidates) if len(days) else np.nan,
                share_positive=days.lift.gt(0).mean())


def breadth_by_day(rows):
    grouped = rows.groupby("date")[BREADTH]
    if grouped.nunique(dropna=False).gt(1).any():
        raise ValueError("Breadth must be common to all candidates on a signal date")
    return grouped.first()


def choose_threshold(train):
    """Maximize in-sample row mean R. Ties favor the first (lowest) threshold."""
    daily = breadth_by_day(train)
    best, best_mean = None, -np.inf
    for threshold in THRESHOLDS:
        if daily.ge(threshold).mean() >= .30:
            mean = train.loc[train[BREADTH].ge(threshold), "r"].mean()
            if mean > best_mean:
                best, best_mean = threshold, mean
    return best


def gate_metrics(rows):
    on = rows.loc[rows.gate_on]
    top = top_rows(on, .2)
    daily = day_results(on, min_candidates=1)
    return dict(days=rows.date.nunique(), share_days_on=on.date.nunique() / rows.date.nunique(),
                all_rows=len(rows), all_mean_R=rows.r.mean(), all_median_R=rows.r.median(),
                on_rows=len(on), on_mean_R=on.r.mean(), on_median_R=on.r.median(),
                on_top20_rows=len(top), on_top20_mean_R=top.r.mean(), on_top20_median_R=top.r.median(),
                daily_top20_mean_R=np.average(daily.top_mean, weights=daily.trades) if len(daily) else np.nan)


def permutation_importance(model, held, groups, scores, p):
    """Shuffle the raw columns jointly before applying the frozen training encoder."""
    base_r = d.mv.top_mean(scores, held.r, .2)
    base_auc = auc(held.hit, p)
    orders = [np.random.default_rng(seed).permutation(len(held)) for seed in SEEDS]
    records = []
    for group, columns in groups.items():
        drops_r, drops_auc = [], []
        for order in orders:
            changed = held.copy(deep=False)
            for col in columns:
                changed[col] = held[col].array.take(order)
            score_perm, p_perm = model.predict(changed)
            drops_r.append(base_r - d.mv.top_mean(score_perm, held.r, .2))
            drops_auc.append(base_auc - auc(held.hit, p_perm))
        records.append(dict(group=group, top20_mean_R_drop=np.mean(drops_r),
                            hit_auc_drop=np.mean(drops_auc) if np.isfinite(base_auc) else None))
    return records


def evaluate(study, method, start, dest):
    began = monotonic()
    pair, frame, fold = d.cohort(study, method, pd.Timestamp(start))
    train, held = frame.iloc[fold.train], frame.iloc[fold.test]
    threshold = choose_threshold(train)
    breadth_by_day(held)
    full, model, scores, p = d.fit_full(frame, study.sessions, method, fold, study.types, return_model=True)
    diagnostic = d.fit_subset(frame, fold, study.types, full, set(d.GROUPS["trend"] + d.GROUPS["rs"]))
    preds = held[["isin", "date", "hit", "r", "planned_rr", "episode_first", BREADTH]].assign(
        fold=start, p=p, score=scores, scorer=full["scorer"])
    preds = preds[["isin", "date", "fold", "hit", "r", "p", "score", "scorer", "planned_rr",
                   "episode_first", BREADTH]]
    if preds[["isin", "date"]].isna().any().any() or preds.duplicated(["isin", "date"]).any():
        raise ValueError("Invalid held-out candidate keys")
    preds.to_parquet(dest / "predictions.parquet", index=False)
    pd.DataFrame({"trend_rs_p": diagnostic["p"], "trend_rs_score": diagnostic["score"]}).to_parquet(
        dest / "trend_rs.parquet", index=False)
    importance = permutation_importance(model, held, d.GROUPS, scores, p)
    meta = dict(method=method, fold=start, pair=pair, training_rows=len(train), held_rows=len(held),
                scorer=full["scorer"], parameter=full["parameter"], logistic_c=full["logistic_c"],
                threshold=threshold, full_fits=full["counts"], trend_rs_fits=diagnostic["counts"],
                importance=importance, seconds=monotonic() - began)
    (dest / "fold.json").write_text(json.dumps(meta, allow_nan=False))


def initialize(sample):
    global STUDY
    STUDY = d.load(sample)


def finish(task, study=None):
    root, method, fold = task
    dest = root / method / fold
    if (dest / "fold.json").is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp, threadpool_limits(limits=1):
        staging = Path(tmp) / "fold"
        staging.mkdir()
        evaluate(STUDY if study is None else study, method, fold, staging)
        # Publish all three files together. An interrupted fold is retried as a unit.
        staging.rename(dest)


def summarize(rows, period, threshold, tables):
    for population, subset in (("All", rows), ("Episode first", rows.loc[rows.episode_first])):
        tables["ranking"].append(dict(period=period, population=population, **ranking_metrics(subset)))
        tables["diagnostic"].append(dict(period=period, population=population,
                                         hit_auc=auc(subset.hit, subset.trend_rs_p),
                                         score_auc=auc(subset.hit, subset.trend_rs_score)))
    tables["daily"].append(dict(period=period, **within_day(rows)))
    tables["gate"].append(dict(period=period, threshold=threshold, **gate_metrics(rows)))


def table(rows):
    frame = pd.DataFrame(rows).round(5).fillna("—")
    labels = {"top20": "top 20%", "top10": "top 10%", "auc": "AUC", "rs": "RS"}
    frame.columns = [" ".join(labels.get(word, word) for word in name.split("_")) for name in frame]
    return d.sf.table(frame)


def count_fits(records, root, sample, ledger):
    # Replace this run's totals on resume, preserving other runs and studies.
    key = root.resolve()
    if key.is_relative_to(Path.cwd()):
        key = key.relative_to(Path.cwd())
    begin = f"<!-- the final-model study fits {key} -->"
    end = "<!-- end the final-model study fits -->"
    full = sum(sum(row["full_fits"].values()) for row in records)
    diag = sum(sum(row["trend_rs_fits"].values()) for row in records)
    section = (f"{begin}\n### the final-model study-model evaluation\n\n"
               f"`{key}`, sample {sample:g}, {len(records)} completed folds. "
               f"{full} full-model fits (inner tuning and refits), {diag} trend + RS diagnostic fits, "
               f"**{full + diag} fits total**. Permutations and six breadth cutoffs require zero model fits.\n{end}")
    old = ledger.read_text() if ledger.exists() else ""
    if begin in old:
        before, rest = old.split(begin, 1)
        _, after = rest.split(end, 1)
        updated = before + section + after
    else:
        updated = old.rstrip() + "\n\n" + section + "\n"
    d.mv.atomic_text(ledger, updated)


def report(root, manifest):
    records = []
    parts = []
    for method in d.METHODS:
        tables = {k: [] for k in ("ranking", "diagnostic", "daily", "gate", "importance", "choices")}
        frames = []
        for fold in manifest["folds"][method]:
            path = root / method / fold
            if not (path / "fold.json").exists():
                continue
            meta = json.loads((path / "fold.json").read_text())
            records.append(meta)
            rows = pd.read_parquet(path / "predictions.parquet")
            diag = pd.read_parquet(path / "trend_rs.parquet")
            if len(rows) != len(diag) or len(rows) != meta["held_rows"]:
                raise ValueError(f"Incomplete predictions in {path}")
            rows = rows.join(diag)
            threshold = meta["threshold"]
            rows["gate_on"] = False if threshold is None else rows[BREADTH].ge(threshold)
            summarize(rows, fold, threshold if threshold is not None else "None eligible", tables)
            tables["choices"].append({k: meta[k] for k in ("fold", "pair", "training_rows", "held_rows",
                                                            "scorer", "parameter", "logistic_c")})
            tables["importance"].extend(dict(fold=fold, **item) for item in meta["importance"])
            frames.append(rows)
        if not frames:
            continue
        summarize(pd.concat(frames, ignore_index=True), "Pooled", "Fold-specific", tables)
        title = "Blocked validation" if method == "blocked" else "Walk-forward validation"
        parts += [f"## {title}", "Fold labels give the first calendar day of each test period.",
                  "### Training choices", table(tables["choices"]),
                  "### Full model returns and AUC", table(tables["ranking"]),
                  "### Trend and relative strength only", table(tables["diagnostic"]),
                  "### Held-out factor group importance", table(tables["importance"]),
                  "### Ranking stocks on the same signal day", table(tables["daily"]),
                  "### Returns on days that pass the breadth threshold", table(tables["gate"])]
    if not records:
        raise ValueError(f"No completed folds at {root}")
    total = sum(map(len, manifest["folds"].values()))
    sample = manifest["sample"]
    complete = sample == 1 and len(records) == total
    status = "Full study evaluation" if complete else "Partial study evaluation"
    if sample < 1:
        status = "Sampled evaluation (smoke run)"
    body = "\n\n".join(["# the final-model study-model evaluation",
        f"**{status}.** Sample fraction {sample:g}. Completed {len(records)} of {total} study folds. "
        f"The ML study cutoff is {manifest['cutoff']}. Each validation method is pooled separately.",
        "All factor groups enter the full model. Each outer training fold selects the stop/target pair, "
        "the logistic penalty by inner hit AUC, and the ranking rule by inner top-quintile mean realized R.",
        "Hit AUC ranks hits using logistic probability. Score AUC ranks the same hits using the trade score. "
        "Expected R equals p × planned reward/risk − (1 − p), so a higher planned payoff can outrank a "
        "higher hit probability. the factor-selection study approximately 0.51 for trend and relative strength used the trade score. "
        "The diagnostic reuses the full fold's scorer and hyperparameters with only those two groups.",
        "R measures the realized outcome in units of planned risk. Return tables rank candidates within each "
        "reported population and period, including ties at the cutoff. Pooled rankings use all held-out "
        "scores for that method. Episode first includes only the first signal of each episode.",
        "Importance is the original metric minus its value after shuffling a group's columns together among "
        "test rows. Planned reward/risk stays with its trade. Each entry averages three permutations. Positive values "
        "mean that shuffling reduced performance.",
        "Daily lift subtracts the day's candidate mean R from its top-quintile mean R. Days need at least "
        "five candidates. The table weights days equally, by selected trades, and by all candidates. "
        "Share positive counts strict improvements.",
        "Breadth is the percentage above the 50-day EMA. Training selects the threshold with the highest "
        "row mean R among thresholds with at least 30% of signal days on. Ties favor the lowest threshold. "
        "A day is on at or above the threshold. Missing breadth is off. On-top20 ranks the on-day pool. "
        "Daily-top20 reranks each on day and weights selected trades equally. Returns describe signal rows.",
        *parts]) + "\n"
    output = REPORT if root.resolve() == DEFAULT_ROOT.resolve() else root / REPORT.name
    d.mv.atomic_text(output, body)
    count_fits(records, root, sample, LEDGER)
    return output


def run(args):
    study = None
    root = args.output_dir
    if not 0 < args.sample <= 1 or args.workers < 1 or (args.folds is not None and args.folds < 1):
        raise ValueError("Use 0 < sample <= 1 and positive workers and folds")
    if args.sample != 1 and root.resolve() == DEFAULT_ROOT.resolve():
        raise ValueError("Use a separate --output-dir for a sampled evaluation")
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["cutoff"] != str(ML_STUDY_CUTOFF) or (not args.report_only and manifest["sample"] != args.sample):
            raise ValueError("Checkpoint settings differ from this study")
    else:
        if args.report_only:
            raise ValueError(f"No manifest at {root}")
        root.mkdir(parents=True, exist_ok=True)
        study = d.load(args.sample)
        folds = {m: sorted(start.date().isoformat() for method, start in study.choices if method == m)
                 for m in d.METHODS}
        manifest = dict(sample=args.sample, cutoff=str(ML_STUDY_CUTOFF), folds=folds)
        d.mv.atomic_text(manifest_path, json.dumps(manifest))
    if not args.report_only:
        tasks = [(root, m, f) for m in d.METHODS for f in manifest["folds"][m][:args.folds]
                 if not (root / m / f / "fold.json").is_file()]
        if tasks and args.workers == 1:
            if study is None:
                study = d.load(args.sample)
            for task in tasks:
                finish(task, study)
        elif tasks:
            study = None
            with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.sample,)) as pool:
                list(pool.map(finish, tasks))
    return report(root, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=float, default=1.)
    parser.add_argument("--folds", type=int, help="first N folds of each method")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    began = monotonic()
    output = run(args)
    print(f"Wrote {output} in {monotonic() - began:.1f}s")


if __name__ == "__main__":
    main()
