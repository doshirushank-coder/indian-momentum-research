"""Fit frozen the robustness study ranking models and describe their factors across study periods."""
import argparse
from contextlib import chdir, contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import ML_STUDY_CUTOFF
from src.models import dropone as d, final_model, fixed_refit, validation

ROOT = Path(__file__).resolve().parents[2]
BLOCKS = tuple(pd.to_datetime(validation._VALIDATION["blocks"]))
ONCE = ("once_2012_2016", "once_2020_2025")
FITS = tuple(f"block{i}" for i in range(1, len(BLOCKS) + 1)) + ONCE
RUNS = FITS + tuple(f"wf{year}" for year in range(2017, 2026))
BREADTH = final_model.BREADTH
PRED_COLUMNS = ["isin", "date", "fold", "hit", "r", "p", "score", "scorer",
                "planned_rr", "episode_first", BREADTH, "rider_name", "size_group"]
# The multivariate study selected 7 leaves in 10 of 14 blocked and walk-forward folds.
NUM_LEAVES = 7

# Short labels and units from results/ml/factors_report.md. Ratios/fractions are
# displayed on their stored scales, so a fractional gain of 0.1 means 10%.
FACTOR_LABELS = {
    "ma_stack_separate": "Moving averages in descending order",
    "bars_since_wma_ema_cross": "Bars since the 50-bar WMA and EMA crossed",
    "distance_52w_high": "Distance below the 52-week closing high",
    "extension_atr": "Extension above the 50-day simple moving average",
    "wma50_above_ema50": "50-day WMA above the 50-day EMA",
    "close_vs_ema50_pct": "Close relative to the 50-day EMA",
    "stage_2": "Stock in a Stage 2 uptrend",
    "rs_rating": "Relative strength rating",
    "rs_new_high": "Relative strength at a 40-bar high",
    "rs_new_high_before_price": "Relative strength at a high before price",
    "rs_rank_1m": "One-month return rank",
    "rs_rank_3m": "Three-month return rank",
    "near_channel_lower": "Close within 3% above the lower channel line",
    "channel_valid": "Valid rising channel",
    "channel_scale": "Channel price scale",
    "channel_position": "Position between the lower and upper channel lines",
    "channel_slope_pct": "Channel rise per bar",
    "channel_travel": "Channel rise since its start in channel widths",
    "channel_width_atr": "Channel width",
    "rider_name": "Fastest respected moving average",
    "near_rider": "Close within 3% above the respected moving average",
    "near_ema_21": "Close within 3% above the 21-day EMA",
    "near_wma_50": "Close within 3% above the 50-day WMA",
    "near_ema_50": "Close within 3% above the 50-day EMA",
    "rider_touches": "Swing lows touching the respected moving average",
    "nearest_support": "Type of nearest support below the close",
    "support_distance_pct": "Percentage distance above nearest support",
    "support_distance_atr": "ATR distance above nearest support",
    "up_down_volume_ratio": "Up-day volume divided by down-day volume over 50 bars",
    "pp_signal": "Up-day volume exceeds the prior 10 bars’ highest down-day volume",
    "relative_volume": "Volume relative to its 20-bar average",
    "dry_up_red_day": "Down day with volume at most half its average",
    "dry_up_in_base": "Low-volume down day in the current base",
    "strong_red_day": "Down day on at least twice average volume",
    "strong_red_in_base": "High-volume down day in the current base",
    "strong_red_last_20": "High-volume down day in the last 20 bars",
    "strong_red_last_40": "High-volume down day in the last 40 bars",
    "volume_high_year": "Highest volume in 252 bars",
    "volume_high_ever": "New all-time volume high",
    "shakeout_day": "Low below and close above the 50-day WMA",
    "fake_breakout_day": "Large up day on at most 1.5 times average volume",
    "strong_red_atr": "Drop exceeding one ATR on high volume",
    "near_pivot_P": "Close within 3% above the monthly pivot",
    "pivot_expansion": "Monthly outer pivot levels expanding",
    "pivot_contraction": "Monthly outer pivot levels contracting",
    "pivot_mixed": "Monthly outer pivot levels mixed",
    "entry_pivot_contraction_streak": "Consecutive months of contracting pivots",
    "close_vs_P_pct": "Close relative to the monthly central pivot",
    "close_vs_R1_pct": "Close relative to monthly resistance R1",
    "close_vs_R2_pct": "Close relative to monthly resistance R2",
    "distance_to_R3_pct": "Upside to monthly resistance R3",
    "atr_pct": "14-day ATR as a percentage of price",
    "atr_pct_50": "50-bar average ATR as a percentage of price",
    "efficiency_60": "60-bar net price change relative to total price movement",
    "base_length": "Length of the base since its swing top",
    "base_depth_pct": "Depth of the base below its swing top",
    "base_tightness_pct": "Closing price range within the base",
    "base_active": "Recently active base",
    "base_breakout": "Recent breakout above the base’s swing top",
    "base_uptrend": "Uptrend at the latest active base",
    "base_strong_red": "High-volume down days in the latest base",
    "base_strong_red_prev": "High-volume down days in the base before breakout",
    "base_breakout_rvol": "Relative volume at the latest base breakout",
    "base_breakout_rvol_ok": "Base breakout met the volume minimum",
    "flag_event": "Recent onset of a flag",
    "flag_active": "Recently active flag",
    "pole_flag_ratio": "Pole height relative to flag width",
    "pole_bars": "Length of the flagpole",
    "pole_gain": "Gain from the pole low to its high",
    "flag_retrace": "Flag retracement as a fraction of pole height",
    "flag_double_bottom": "Double bottom within the flag",
    "flag_heavy_red": "High-volume down day inside the flag",
    "double_bottom_active": "Recent double-bottom breakout",
    "db_bars": "Spacing between the two bottoms",
    "db_uptrend": "First bottom above the 200-day simple moving average",
    "db_near_top": "Middle peak within 15% of the yearly high",
    "db_weekly": "Double bottom meets weekly spacing and size criteria",
    "db_heavy_red": "Elevated down-day volume at the double bottom",
    "db_min_leg_atr": "Shortest double-bottom leg",
    "db_tilt_atr": "Signed price change between the two bottoms",
    "db_align_atr": "Divergence of the double-bottom trend lines",
    "db_peak_vs_close": "Double-bottom middle peak relative to breakout close",
    "inverse_hs_active": "Recent inverse head-and-shoulders breakout",
    "ihs_span": "Spacing between the shoulders",
    "ihs_head_depth": "Depth of the head below the lower shoulder",
    "ihs_neck_vs_close": "Neckline relative to breakout close",
    "ihs_grade": "Neckline breakout grade (0–3)",
    "ihs_min_leg_atr": "Shortest inverse head-and-shoulders leg",
    "ihs_weekly": "Inverse head-and-shoulders meets weekly spacing and size criteria",
    "resistance_event": "Recent appearance or change of horizontal resistance",
    "falling_resistance_event": "Recently established falling resistance",
    "resistance_active": "Intact horizontal resistance near the yearly high",
    "falling_resistance_active": "Intact falling resistance",
    "res_touches": "Swing highs touching horizontal resistance",
    "res_level_vs_close": "Horizontal resistance relative to close",
    "dres_touches": "Swing highs touching falling resistance",
    "dres_line_vs_close": "Falling resistance relative to close",
    "dres_slope_pct": "Slope per bar of falling resistance",
    "sector_in_momentum": "Sector index moving averages in bullish order",
    "sector_above_50ema": "Sector index above its 50-day EMA",
    "size_in_momentum": "Size index moving averages in bullish order",
    "size_above_50ema": "Size index above its 50-day EMA",
    "breadth_above_ema50_pct": "Share of universe stocks above their 50-day EMA",
    "breadth_rs_high_pct": "Share of universe stocks at a relative strength high",
    "sector_rs_above_80_pct": "Share of sector stocks with relative strength above 80",
    "size_group": "Stock size group",
    "avg_traded_value": "Average daily traded value over 30 bars",
    "industry": "Stock sector",
    "fake_breakout_red_recent": "Recent high-volume down day after a breakout",
    "fake_breakout_red": "High-volume down day 1–3 sessions after a breakout",
}


def unit(name):
    if name.endswith("_pct") or name in ("atr_pct_50", "distance_52w_high"):
        return "%"
    if name.endswith("_atr"):
        return "ATR"
    if name.endswith("_bars") or name in ("base_length", "ihs_span", "bars_since_wma_ema_cross"):
        return "bars"
    if name in ("pole_gain", "flag_retrace", "ihs_head_depth", "channel_position", "efficiency_60"):
        return "fraction"
    if name in ("rs_rank_1m", "rs_rank_3m", "rs_rating"):
        return "points"
    if name.endswith("touches") or name.startswith("base_strong_red"):
        return "count"
    return {"avg_traded_value": "₹", "entry_pivot_contraction_streak": "months",
            "ihs_grade": "grade", "channel_travel": "channel widths"}.get(name, "×")


def period(run):
    if run.startswith("block"):
        return "blocked", BLOCKS[int(run[5:]) - 1]
    year = int(run[2:]) if run.startswith("wf") else (2017 if run == ONCE[0] else 2020)
    return "walk_forward", pd.Timestamp(year, 1, 1)


def split(study, run):
    method, start = period(run)
    _, frame, fold = d.cohort(study, method, start)
    cutoff = pd.Timestamp(ML_STUDY_CUTOFF)
    if not (frame.date.between(BLOCKS[0], cutoff) & frame.label_end.le(cutoff)).all():
        raise ValueError("Cohort outside the ML study window")
    train, test = frame.iloc[fold.train], frame.iloc[fold.test]
    if run == ONCE[0]:
        # The first walk-forward training set already enforces the left purge.
        test = frame.loc[frame.date >= start]
    elif run == ONCE[1]:
        test = frame.loc[frame.date.between(BLOCKS[0], start, inclusive="left")]
        calendar = study.sessions
        right = calendar.searchsorted(start)
        gap = validation._VALIDATION["purge_sessions"]
        signal = calendar.get_indexer(frame.date)
        train = frame.loc[(signal >= right + gap) & (frame.date > test.label_end.max())]
    if train.empty or test.empty:
        raise ValueError(f"Empty train or test period for {run}")
    return train, test


def load_period(ml, run):
    method, start = period(run)
    annual = ml / "final_folds" / "walk_forward" / start.date().isoformat()
    path = annual / "fold.json" if run.startswith("wf") else ml / "holdout_model" / "choices.json"
    choice = fixed_refit.fixed_choices(path)
    # Existing study readers use paths relative to their project root.
    with chdir(ROOT):
        study = fixed_refit.load_walk_forward({start.date().isoformat(): choice})
    study.choices[method, start] = (choice["pair"], None, None)
    train, held = split(study, run)
    return choice, study.types, train, held


@contextmanager
def new_directory(dest):
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        yield stage
        stage.rename(dest)


def date_span(rows):
    return [rows.date.min().date().isoformat(), rows.date.max().date().isoformat()]


def fit(run, dest, choice, types, train, held):
    threshold = final_model.choose_threshold(train)
    if threshold is None:
        raise ValueError("No eligible breadth threshold on training dates")
    model = fixed_refit.fit_fixed(train, types, choice)
    scores, p = model.predict(held)
    start = (BLOCKS[0] if run == ONCE[1] else period(run)[1]).date().isoformat()
    preds = held[[c for c in PRED_COLUMNS if c in held]].assign(
        fold=start, p=p, score=scores, scorer=choice["scorer"])[PRED_COLUMNS]
    for key in ("rider_name", "size_group"):
        preds[key] = preds[key].astype("string").replace("<missing>", pd.NA)
    if (preds[["isin", "date"]].isna().any().any() or preds.duplicated(["isin", "date"]).any()
            or not np.isfinite(preds[["score", "p"]]).all().all()):
        raise ValueError("Invalid test keys or predictions")
    spans = [date_span(side) for side in (train.loc[train.date < held.date.min()],
                                          train.loc[train.date > held.date.max()]) if not side.empty]
    meta = dict(choice, threshold=threshold, method="blocked" if run.startswith("block") else "train_once",
                fold=start, run=run, train_dates=spans, test_dates=date_span(held),
                last_training_label_end=train.label_end.max().date().isoformat(),
                training_rows=len(train), held_rows=len(held))
    with new_directory(dest) as stage:
        joblib.dump(model, stage / "model.joblib")
        (stage / "fold.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        preds.to_parquet(stage / "predictions.parquet", index=False)


def directions(model, train):
    """Per raw factor, keep its strongest one-SD change in logistic log odds."""
    encoder, logistic = model.logistic["encode"], model.logistic["model"]
    squares = np.zeros(len(encoder.names_))
    sums = np.zeros_like(squares)
    for start in range(0, len(train), 8192):
        x = encoder.transform(train.iloc[start:start + 8192]).astype(np.float64)
        sums += x.sum(axis=0)
        squares += np.einsum("ij,ij->j", x, x)
    sd = np.sqrt(np.maximum(0, squares / len(train) - (sums / len(train)) ** 2))
    coef = logistic.coef_[0] * sd
    records = []
    for factor, cols in encoder.groups_.items():
        if not np.any(coef[cols]):
            continue
        pos = cols.start + np.abs(coef[cols]).argmax()
        component = encoder.names_[pos]
        sign = "better" if coef[pos] > 0 else "worse"
        if component == factor:
            direction = "higher = " + sign
        elif component == factor + "__missing":
            direction = "missing = " + sign
        else:
            level = component.removeprefix(factor + "_").replace("infrequent_sklearn", "pooled rare levels")
            direction = f"{level} = {sign} vs reference"
        records.append(dict(factor=factor, name=FACTOR_LABELS[factor], component=component,
                            coefficient=coef[pos], direction=direction))
    records.sort(key=lambda row: -abs(row["coefficient"]))
    return pd.DataFrame([dict(rank=i, **row) for i, row in enumerate(records[:15], 1)],
                        columns=["rank", "factor", "name", "component", "coefficient", "direction"])


def best_range(grid, pd_hit, kind, units):
    """Keep contiguous qualifying grid points separate across sub-threshold gaps."""
    values = np.asarray(pd_hit)
    keep = values >= values.min() + (2 / 3) * (values.max() - values.min())
    indices = np.flatnonzero(keep)
    if kind == "category":
        return ", ".join(str(grid[i]) for i in indices)
    if kind == "binary":
        return ", ".join("yes" if grid[i] else "no" for i in indices)
    chunks = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    intervals = []
    for chunk in chunks:
        low, high = grid[chunk[0]], grid[chunk[-1]]
        interval = f"{low:.4g}" if low == high else f"{low:.4g}–{high:.4g}"
        intervals.append(interval + ("%" if units == "%" else f" {units}"))
    return ", ".join(intervals)


def ranges(train, types, top):
    """Marginal hit probabilities averaged over the multivariate study training sample."""
    if len(train) > d.mv.TUNING_LIMIT:
        rng = np.random.default_rng(d.mv.SEED)
        train = train.iloc[np.sort(rng.choice(len(train), d.mv.TUNING_LIMIT, replace=False))]
    pipe, _, _, _ = d.mv.specification("lightgbm", types)
    pipe.set_params(model__num_leaves=NUM_LEAVES).fit(train, train.hit)
    encoder, tree = pipe["encode"], pipe["model"]
    design = encoder.transform(train)
    records = []
    for row in top.head(10).itertuples():
        factor = row.factor
        observed = train[factor].dropna()
        if factor in types[2]:
            kind, grid = "category", sorted(observed.unique().tolist())
        elif factor in types[1]:
            kind, grid = "binary", sorted(observed.unique().tolist())
        else:
            kind = "numeric"
            grid = np.unique(observed.quantile(np.linspace(0, 1, 11))).tolist()
        # Intervene in the raw factor. Update all of its encoded components
        # together (including missingness), preserving every other feature.
        probes = train.iloc[[0] * len(grid)].copy()
        probes[factor] = grid
        cols = encoder.groups_[factor]
        interventions = encoder.transform(probes)[:, cols]
        original = design[:, cols].copy()
        curve = []
        for encoded in interventions:
            design[:, cols] = encoded
            curve.append(float(tree.booster_.predict(design, num_threads=1).mean()))
        design[:, cols] = original
        units = unit(factor) if kind == "numeric" else ""
        records.append(dict(factor=factor, name=row.name, rank=row.rank, kind=kind, unit=units,
                            numeric_grid=grid if kind != "category" else None,
                            levels=grid if kind == "category" else None,
                            pd_hit=curve, best_range=best_range(grid, curve, kind, units),
                            training_sample=len(train), num_leaves=NUM_LEAVES))
    return pd.DataFrame(records, columns=["factor", "name", "rank", "kind", "unit", "numeric_grid", "levels", "pd_hit",
                                          "best_range", "training_sample", "num_leaves"])


def factors(run, ml, choice, types, train, held):
    folder = ml / "robustness"
    paths = [folder / run / "model.joblib"]
    if run.startswith("wf"):
        paths.append(ml / "final_folds" / "walk_forward" / f"{run[2:]}-01-01" / "model.joblib")
    saved = next((path for path in paths if path.exists()), None)
    model = joblib.load(saved) if saved else fixed_refit.fit_fixed(train, types, choice)
    scores, probability = model.predict(held)
    importance = pd.DataFrame(final_model.permutation_importance(model, held, d.GROUPS, scores, probability))
    direction = directions(model, train)
    best = ranges(train, types, direction)
    with new_directory(folder / "factors" / run) as stage:
        for name, frame in (("importance", importance), ("direction", direction), ("best_range", best)):
            frame.to_parquet(stage / f"{name}.parquet", index=False)
            frame.to_json(stage / f"{name}.json", orient="records", indent=2, double_precision=15)


def markdown(frame):
    def cell(value):
        return str(value).replace("|", r"\|").replace("\n", " ")
    rows = [frame.columns, ["---"] * len(frame.columns), *frame.itertuples(index=False, name=None)]
    return "\n".join("| " + " | ".join(map(cell, row)) + " |" for row in rows)


def summary(ml, output):
    table = pd.DataFrame({"Factor": FACTOR_LABELS})
    importance = []
    for run in RUNS:
        folder = ml / "robustness" / "factors" / run
        ranked = pd.read_parquet(folder / "direction.parquet").set_index("factor")
        best = pd.read_parquet(folder / "best_range.parquet").set_index("factor")
        table[run] = "—"
        for factor, row in ranked.iterrows():
            detail = f"#{row['rank']} {row.direction}"
            if factor in best.index:
                detail += ", best " + best.at[factor, "best_range"]
            table.at[factor, run] = detail
        importance.append(pd.read_parquet(folder / "importance.parquet").assign(run=run))
    sections = ["# the robustness study factor evolution", markdown(table.sort_values("Factor")),
                "Ranks use the largest absolute standardized logistic coefficient per factor. "
                "A dash means the factor fell outside the top 15. Best ranges use training partial "
                "dependence for the top 10. Better and worse refer to target-hit probability."]
    groups = pd.concat(importance)
    for column, title in (("top20_mean_R_drop", "Drop in top-quintile mean R"),
                          ("hit_auc_drop", "Drop in hit AUC")):
        wide = groups.pivot(index="group", columns="run", values=column)[list(RUNS)]
        sections.extend(["## " + title, markdown(wide.round(5).reset_index())])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(sections) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, names in (("fit", FITS), ("factors", RUNS)):
        commands.add_parser(command).add_argument("--run", required=True, choices=names)
    commands.add_parser("summary")
    args = parser.parse_args(argv)
    ml = ROOT / "data/processed/ml"
    if args.command == "summary":
        summary(ml, ROOT / "results/ml/robustness_factors.md")
        return
    with threadpool_limits(limits=1):
        inputs = load_period(ml, args.run)
        if args.command == "fit":
            fit(args.run, ml / "robustness" / args.run, *inputs)
        else:
            factors(args.run, ml, *inputs)


if __name__ == "__main__":
    main()
