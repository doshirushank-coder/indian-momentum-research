"""The factor-selection study grouped ablation on the ML study calendar. Run as python -m src.models.dropone."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.models import multivariate as mv
from src.models import single_factors as sf
from src.models import validation

# The factor table source families, split where a source produces several kinds of signal.
GROUPS = {
    "trend": """ma_stack_separate bars_since_wma_ema_cross distance_52w_high extension_atr
        wma50_above_ema50 close_vs_ema50_pct stage_2""",
    "rs": "rs_rating rs_new_high rs_new_high_before_price rs_rank_1m rs_rank_3m",
    "channel": """near_channel_lower channel_valid channel_scale channel_position channel_slope_pct
        channel_travel channel_width_atr""",
    "support": """rider_name near_rider near_ema_21 near_wma_50 near_ema_50 rider_touches
        nearest_support support_distance_pct support_distance_atr""",
    "volume": """up_down_volume_ratio pp_signal relative_volume dry_up_red_day dry_up_in_base
        strong_red_day strong_red_in_base strong_red_last_20 strong_red_last_40 volume_high_year
        volume_high_ever shakeout_day fake_breakout_day strong_red_atr""",
    "pivots": """near_pivot_P pivot_expansion pivot_contraction pivot_mixed entry_pivot_contraction_streak
        close_vs_P_pct close_vs_R1_pct close_vs_R2_pct distance_to_R3_pct""",
    "volatility_base": "atr_pct atr_pct_50 efficiency_60 base_length base_depth_pct base_tightness_pct",
    "pattern_base": """base_active base_breakout base_uptrend base_strong_red base_strong_red_prev
        base_breakout_rvol base_breakout_rvol_ok""",
    "pattern_flag": """flag_event flag_active pole_flag_ratio pole_bars pole_gain flag_retrace
        flag_double_bottom flag_heavy_red""",
    "pattern_double_bottom": """double_bottom_active db_bars db_uptrend db_near_top db_weekly
        db_heavy_red db_min_leg_atr db_tilt_atr db_align_atr db_peak_vs_close""",
    "pattern_inverse_hs": """inverse_hs_active ihs_span ihs_head_depth ihs_neck_vs_close
        ihs_grade ihs_min_leg_atr ihs_weekly""",
    "pattern_resistance": """resistance_event falling_resistance_event resistance_active
        falling_resistance_active res_touches res_level_vs_close dres_touches dres_line_vs_close
        dres_slope_pct""",
    "market": """sector_in_momentum sector_above_50ema size_in_momentum size_above_50ema
        breadth_above_ema50_pct breadth_rs_high_pct sector_rs_above_80_pct""",
    "stock_type": "size_group avg_traded_value industry",
    "other": "fake_breakout_red_recent fake_breakout_red",
}
GROUPS = {group: names.split() for group, names in GROUPS.items()}
SCORERS = ("hit_probability", "expected_R", "direct_R")
FIVE_BLOCKS = 5
METHODS = ("blocked", "walk_forward")


def check_groups(columns):
    names = [name for group in GROUPS.values() for name in group]
    if Counter(names) != Counter(list(columns)):
        raise ValueError(f"the factor table group dictionary differs from factors: {set(names) ^ set(columns)}")


def expected_r(probability, planned_rr):
    return probability * planned_rr - (1 - probability)


@dataclass
class Study:
    rows: pd.DataFrame
    sessions: pd.DatetimeIndex
    factors: pd.DataFrame
    types: tuple
    labels: pd.DataFrame
    choices: dict


def load(sample):
    # load_study performs the multivariate study cutoff/window checks, factor_types and prepare_values.
    rows, sessions, factors, labels, extra, types = mv.load_study()
    check_groups(factors.columns)
    ids = rows.index if sample == 1 else rows.sample(frac=sample, random_state=mv.SEED).sort_index().index
    rows, labels = rows.loc[ids], labels.loc[ids]
    choices, _ = sf.choose_pairs(rows, sessions, labels)
    path = mv.DATA / "labels.parquet"
    names = [n for n in pq.read_schema(path).names if n.endswith(("__risk_pct", "__reward_pct"))]
    plans = pd.read_parquet(path, columns=sf.KEY + names)
    plans["date"] = plans.date.dt.tz_localize(None)
    aligned = extra.loc[ids, sf.KEY].merge(plans, on=sf.KEY, how="left", validate="one_to_one",
                                          sort=False, indicator=True)
    if not aligned._merge.eq("both").all():
        raise ValueError("Candidate missing from rebuilt labels")
    aligned.index = ids
    return Study(rows.assign(isin=aligned["isin"]), sessions, factors.loc[ids], types, labels.join(aligned[names]), choices)


def cohort(study, method, start):
    pair, _, _ = study.choices[method, start]
    stop, target = pair.split("__")
    labels = study.labels
    valid = labels[[pair + "__hit", pair + "__r"]].notna().all(axis=1)
    rows = study.rows.loc[valid].copy()
    rows["hit"] = labels.loc[valid, pair + "__hit"].astype(int)
    rows["r"] = labels.loc[valid, pair + "__r"].astype(float)
    risk = labels.loc[valid, stop + "__risk_pct"]
    rows["planned_rr"] = labels.loc[valid, target + "__reward_pct"] / risk
    if not (risk.gt(0) & rows.planned_rr.gt(0) & np.isfinite(rows.planned_rr)).all():
        raise ValueError(f"Invalid signal-close geometry on valid {pair} rows")
    fold = next(f for f in validation.study_folds(rows, study.sessions, method) if f.start == start)
    return pair, rows.join(study.factors), fold


def pipeline(types, scorer, parameter):
    name = "forward_20" if scorer == "direct_R" else "logistic"
    estimator, _, _, key = mv.specification(name, types)
    return estimator.set_params(**{"model__" + key: parameter})


@dataclass
class RankingModel:
    names: list
    scorer: str
    logistic: object
    ridge: object
    hit_rate: float
    mean_r: float

    def predict(self, test):
        if self.names:
            x = test[self.names]
            p = self.logistic.predict_proba(x)[:, 1]
        else:
            p = np.full(len(test), self.hit_rate)
        if self.scorer == "expected_R":
            scores = expected_r(p, test.planned_rr.to_numpy())
        elif self.scorer == "direct_R":
            scores = self.ridge.predict(x) if self.names else np.full(len(test), self.mean_r)
        else:
            scores = p
        return scores, p


def fit_ranking(train, types, scorer, parameter, logistic_c, logistic=None):
    names = list(sum(types, ()))
    ridge = None
    if names and logistic is None:
        logistic = pipeline(types, "hit_probability", logistic_c).fit(train[names], train.hit)
    target = train.r.clip(-5, 10)
    if names and scorer == "direct_R":
        ridge = pipeline(types, scorer, parameter).fit(train[names], target)
    return RankingModel(names, scorer, logistic, ridge, train.hit.mean(), target.mean())


def fit_scores(train, test, types, scorer, parameter, *, logistic_c=None):
    """Return ranking scores and logistic hit probabilities, in test-row order."""
    if logistic_c is None:
        if scorer == "direct_R":
            raise ValueError("direct_R needs the training fold's logistic_c for hit probabilities")
        logistic_c = parameter
    return fit_ranking(train, types, scorer, parameter, logistic_c).predict(test)


def choose_scorer(train, sessions, types, method, c):
    """Compare equal-weight inner-fold top-quintile means on original realized R."""
    if len(train) > mv.TUNING_LIMIT:
        train = train.sample(n=mv.TUNING_LIMIT, random_state=mv.SEED).sort_index()
    if method == "walk_forward":
        years = sorted(train.date.dt.year.unique())[1:]
        splits = validation._folds(train, sessions, method, years)
    else:
        splits = validation.study_folds(train, sessions, method)
    _, grid, _, _ = mv.specification("forward_20", types)
    alphas = grid["model__alpha"]
    values = {(SCORERS[0], c): [], (SCORERS[1], c): [], **{("direct_R", a): [] for a in alphas}}
    for f in splits:
        if not len(f.test) or train.iloc[f.train].hit.nunique() < 2:
            continue
        inner, held = train.iloc[f.train], train.iloc[f.test]
        _, prob = fit_scores(inner, held, types, "hit_probability", c)
        values["hit_probability", c].append(mv.top_mean(prob, held.r, .2))
        values["expected_R", c].append(mv.top_mean(expected_r(prob, held.planned_rr), held.r, .2))
        names = list(sum(types, ()))
        for a in alphas:
            ridge = pipeline(types, "direct_R", a).fit(inner[names], inner.r.clip(-5, 10))
            pred = ridge.predict(held[names])
            values["direct_R", a].append(mv.top_mean(pred, held.r, .2))
    if not values["hit_probability", c]:
        raise ValueError("No eligible purged inner folds for scorer comparison")
    best = max(values, key=lambda k: np.mean(values[k]))
    evidence = [dict(scorer=s, parameter=p, top20=v) for (s, p), v in values.items()]
    return best[0], best[1], evidence


def metrics(test, scores, p):
    result = {}
    for population, mask in (("all", np.ones(len(test), dtype=bool)),
                             ("episode_first", test.episode_first.to_numpy(bool))):
        held, score = test.loc[mask], np.asarray(scores)[mask]
        score_auc = hit_auc = None
        if held.hit.nunique() == 2:
            score_auc = roc_auc_score(held.hit, score)
            hit_auc = roc_auc_score(held.hit, np.asarray(p)[mask])
        result[population] = dict(n=len(held), score_auc=score_auc, hit_auc=hit_auc,
                                  mean_r=held.r.mean() if len(held) else None,
                                  top20=mv.top_mean(score, held.r, .2) if len(held) else None,
                                  top10=mv.top_mean(score, held.r, .1) if len(held) else None)
    return result


def fit_full(frame, sessions, method, fold, types, *, return_model=False):
    # Retain the multivariate study inner-AUC choice of C and reuse its full-training logistic refit.
    _, audit = mv.nested_fit(frame, sessions, method, "logistic", types, "hit", fold)
    logistic = audit["models"][fold.start]
    c = logistic[-1].C
    train, test = frame.iloc[fold.train], frame.iloc[fold.test]
    scorer, parameter, comparisons = choose_scorer(train, sessions, types, method, c)
    model = fit_ranking(train, types, scorer, parameter, c, logistic)
    scores, p = model.predict(test)
    counts = {f"the multivariate study logistic {stage} C={p:g}": int(n) for (stage, p), n in audit["counts"].items()}
    for item in comparisons:
        if item["scorer"] != "expected_R":  # same logistic fit supplies both rankings
            counts[f"inner {item['scorer']} {item['parameter']:g}"] = len(item["top20"])
    if scorer == "direct_R":
        counts[f"outer direct_R {parameter:g}"] = 1
    result = dict(scorer=scorer, parameter=parameter, logistic_c=c, comparisons=comparisons,
                  counts=counts, metrics=metrics(test, scores, p))
    if return_model:
        return result, model, scores, p
    return result


def reduced_types(types, names):
    return tuple(tuple(c for c in cols if c in names) for cols in types)


def fit_subset(frame, fold, types, full, names):
    types = reduced_types(types, names)
    train, test = frame.iloc[fold.train], frame.iloc[fold.test]
    scorer, parameter = full["scorer"], full["parameter"]
    c = full["logistic_c"]
    scores, p = fit_scores(train, test, types, scorer, parameter, logistic_c=c)
    counts = {f"outer logistic C={c:g}": 1}
    if scorer == "direct_R":
        counts[f"outer direct_R {parameter:g}"] = 1
    return dict(scorer=scorer, parameter=parameter, counts=counts, score=scores, p=p,
                metrics=metrics(test, scores, p))


def score_auc(metrics):
    # Earlier the factor-selection study checkpoint files called the ranking AUC "auc".
    return metrics.get("score_auc", metrics.get("auc"))


def evidence(records, groups):
    by_key = {(r["start"], r["subset"]): r["metrics"]["all"] for r in records if r["method"] == "blocked"}
    starts = sorted(start for start, subset in by_key if subset == "full")
    rows = []
    for group in groups:
        for start in starts:
            base = by_key[start, "full"]
            drop = by_key.get((start, "without_" + group))
            if drop is None:
                continue
            dr = base["top20"] - drop["top20"]
            base_auc, drop_auc = score_auc(base), score_auc(drop)
            da = None if base_auc is None or drop_auc is None else base_auc - drop_auc
            rows.append(dict(group=group, block=start, delta_top20=dr, delta_score_auc=da,
                             both=bool(da is not None and da > 0 and dr > 0)))
    return rows


def kept_groups(rows, groups):
    if any(len({r["block"] for r in rows if r["group"] == g}) != FIVE_BLOCKS for g in groups):
        return None
    return [g for g in groups if sum(r["both"] for r in rows if r["group"] == g) >= 3]


def checkpoint(root, method, subset, start):
    return mv.checkpoint(root, (method, subset, start)) / "fit.json"


def records(root):
    return [json.loads(p.read_text()) for p in sorted(root.glob("*/*/*/fit.json"))]


def init_worker(sample):
    global STUDY
    STUDY = load(sample)


def finish(task):
    root, method, start, subsets = task
    pending = [(k, v) for k, v in subsets.items() if not checkpoint(root, method, k, start).exists()]
    if not pending:
        return
    pair, frame, fold = cohort(STUDY, method, start)
    full_path = checkpoint(root, method, "full", start)
    full = json.loads(full_path.read_text()) if full_path.exists() else None
    with threadpool_limits(limits=1):
        for subset, groups in pending:
            clock = monotonic()
            if subset == "full":
                full = fit_full(frame, STUDY.sessions, method, fold, STUDY.types)
                result = full
            else:
                names = {c for g in groups for c in GROUPS[g]}
                result = fit_subset(frame, fold, STUDY.types, full, names)
                result.pop("score")
                result.pop("p")
            result.update(method=method, start=start.date().isoformat(), pair=pair,
                          subset=subset, groups=groups, seconds=monotonic() - clock)
            path = checkpoint(root, method, subset, start)
            path.parent.mkdir(parents=True, exist_ok=True)
            mv.atomic_text(path, json.dumps(result, allow_nan=False))
            print(f"{method} {start.date()} {subset} {result['seconds']:.1f}s", flush=True)


def write_report(root, sample, canonical=False):
    fits = records(root)
    if not fits:
        raise ValueError("No completed the factor-selection study checkpoints")
    ev = evidence(fits, GROUPS)
    kept = kept_groups(ev, GROUPS)
    title = "the factor-selection study drop-one study" if sample == 1 else f"the factor-selection study smoke run ({sample:.0%} sample)"
    sections = [f"# {title}", "Each fold chooses the stop/target on training rows. Purged inner fits choose "
                "logistic C by AUC, then compare hit probability, planned expected R and ridge by mean "
                "top-20% realized R across inner folds. Ridge training clips R to [−5, 10]. All evaluation "
                "uses original R. Top shares include boundary ties. Fit settings stay fixed for ablations.",
                "## Group decisions"]
    if kept is None:
        sections.append("Pending all five blocked ablations. Partial evidence cannot decide the final factor set.")
    else:
        sections += ["Kept: " + (", ".join(kept) or "(intercept only)"),
                     "Dropped: " + (", ".join(g for g in GROUPS if g not in kept) or "(none)"),
                     "The five blocks selected this set. Its blocked and historical walk-forward metrics "
                     "therefore include factor-selection effects. The study holdout remains reserved."]
    def table(rows):
        return sf.table(pd.DataFrame(rows).round(6).fillna("—"))
    sections += ["## Retention evidence", "AUC deltas use the ranking score. Positive deltas mean that removal lowered the metric. "
                 "Retention requires both declines in the same three or more blocks, on all candidates."]
    if ev:
        sections.append(table([dict(group=g, blocks=sum(r["group"] == g for r in ev),
                                    joint_declines=sum(r["both"] for r in ev if r["group"] == g))
                               for g in GROUPS]))
        sections.append(table([dict(r, delta_score_auc="—" if r["delta_score_auc"] is None else f"{r['delta_score_auc']:+.6g}",
                                    delta_top20=f"{r['delta_top20']:+.6g}") for r in ev]))
    by_fold = {(f["method"], f["start"], f["subset"]): f for f in fits}
    comparison = []
    for (method, start, subset), full in by_fold.items():
        if subset != "full":
            continue
        final = by_fold.get((method, start, "kept"))
        for population, base in full["metrics"].items():
            row = dict(method=method, start=start, population=population, all_rows_R=base["mean_r"],
                       full_top20=base["top20"], full_top10=base["top10"], full_score_auc=score_auc(base),
                       full_hit_auc=base.get("hit_auc"))
            if final is not None:
                kept_metrics = final["metrics"][population]
                row.update(kept_top20=kept_metrics["top20"], kept_top10=kept_metrics["top10"],
                           kept_score_auc=score_auc(kept_metrics), kept_hit_auc=kept_metrics.get("hit_auc"))
            comparison.append(row)
    if comparison:
        sections += ["## Full and kept models against all rows", table(comparison)]
    sections += ["## Fold results", "Each row gives ranking-score AUC, available logistic hit AUC and realized R on the selected pair. "
                 "Mean R covers all eligible rows of that population. Walk-forward folds are calendar years."]
    metrics_rows, choices, tuning = [], [], []
    for f in fits:
        for pop, vals in f["metrics"].items():
            labeled = dict(vals)
            if "auc" in labeled:
                labeled["score_auc"] = labeled.pop("auc")
                labeled["hit_auc"] = None
            metrics_rows.append(dict(method=f["method"], start=f["start"], subset=f["subset"],
                                     population=pop, **labeled))
        if f["subset"] == "full":
            choices.append({k: f[k] for k in ("method", "start", "pair", "logistic_c", "scorer", "parameter")})
            for trial in f["comparisons"]:
                tuning.append(dict(method=f["method"], start=f["start"], scorer=trial["scorer"],
                                   parameter=trial["parameter"], folds=len(trial["top20"]),
                                   inner_top20=np.mean(trial["top20"])))
    sections += [table(metrics_rows), "## Training-fold choices", table(choices), table(tuning),
                 "## the factor table assignments", table([dict(group=g, factors=", ".join(v)) for g, v in GROUPS.items()])]
    content = "\n\n".join(sections) + "\n"
    mv.atomic_text(root / "dropone.md", content)
    if canonical:
        mv.atomic_text(mv.REPORTS / "dropone.md", content)
    return fits


def ledger(fits, root, sample):
    # Replace only this run's section so report-only and resumed runs count each fit once.
    path = mv.REPORTS / "configurations.md"
    heading = f"## the factor-selection study {root.name} (sample {sample:g})"
    previous = path.read_text()
    rows = []
    for f in fits:
        counts = f["counts"]
        rows.append(dict(method=f["method"], start=f["start"], factor_set=f["subset"],
                         fits=sum(counts.values()), configurations=", ".join(f"{k} × {v}" for k, v in counts.items())))
    body = (heading + "\n\n" + f"{len(rows)} completed model/factor-set folds, {sum(r['fits'] for r in rows)} "
            "estimator fits. Hit probability and expected R share logistic fits. Each full-model fold also "
            "compares those two rankings and both ridge settings. Pair selection considers the 35 configured "
            "pairs on training rows. The drop-one report lists group membership and individual comparisons.\n\n"
            + sf.table(pd.DataFrame(rows)) + "\n")
    marker = "\n" + heading + "\n"
    if marker in previous:
        before, after = previous.split(marker, 1)
        _, sep, tail = after.partition("\n## ")
        previous = before.rstrip() + "\n\n" + body + sep + tail
    else:
        previous = previous.rstrip() + "\n\n" + body
    mv.atomic_text(path, previous)


def run(args):
    smoke = args.sample < 1 or (args.folds is not None and args.folds < FIVE_BLOCKS)
    root = args.output_dir or mv.DATA / ("dropone_smoke" if smoke else "dropone_folds")
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "study.json"
    settings = dict(sample=args.sample, seed=mv.SEED, groups=GROUPS, version=1)
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if args.report_only:
            settings["sample"] = saved["sample"]
        if saved != settings:
            raise ValueError("Incompatible checkpoint manifest. Choose a different --output-dir.")
    if not args.report_only:
        mv.atomic_text(manifest, json.dumps(settings))
        init_worker(args.sample)
        pool = None
        try:
            if args.workers > 1:
                pool = ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(args.sample,))
            def dispatch(tasks):
                tasks = [(root, method, start, subsets) for root, method, start, subsets in tasks
                         if any(not checkpoint(root, method, k, start).exists() for k in subsets)]
                if pool is None:
                    for t in tasks:
                        finish(t)
                else:
                    list(pool.map(finish, tasks))
            keys = [(m, start) for m in METHODS for start in
                    sorted(s for method, s in STUDY.choices if method == m)[:args.folds]]
            full = {"full": list(GROUPS)}
            drops = {"without_" + g: [v for v in GROUPS if v != g] for g in GROUPS}
            dispatch([(root, m, s, full | drops if m == "blocked" else full) for m, s in keys])
            kept = kept_groups(evidence(records(root), GROUPS), GROUPS)
            if kept is not None:
                dispatch([(root, m, s, {"kept": kept}) for m, s in keys])
        finally:
            if pool is not None:
                pool.shutdown()
    canonical = args.output_dir is None and (not smoke or not (mv.DATA / "dropone_folds").exists())
    fits = write_report(root, settings["sample"], canonical)
    ledger(fits, root, settings["sample"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=float, default=1.)
    parser.add_argument("--folds", type=int, help="first N folds of each method")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not 0 < args.sample <= 1 or args.workers < 1 or (args.folds is not None and args.folds < 1):
        parser.error("require 0 < sample <= 1 and positive folds and workers")
    run(args)


if __name__ == "__main__":
    main()
