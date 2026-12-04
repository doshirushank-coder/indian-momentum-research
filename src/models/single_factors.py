"""The single-factor study-factor study. Run with python -m src.models.single_factors."""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ML_STUDY_CUTOFF
from src.models import validation


ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "data/processed/ml"
RESULTS = ROOT / "results/ml"
METHODS = ("blocked", "walk_forward")
KEY = ["isin", "date"]


class FactorClassifier(ClassifierMixin, BaseEstimator):
    """Fit the value and its missing flag together on the selected training cohort."""

    def design(self, x, fit=False):
        missing = x.isna().to_numpy()
        if self.categorical_:
            if fit:
                modes = x.mode()
                self.fill_ = modes.iloc[0] if len(modes) else ""
                self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            values = x.astype(object).where(~missing, self.fill_).astype(str).to_numpy()[:, None]
            encoded = self.encoder_.fit_transform(values) if fit else self.encoder_.transform(values)
        else:
            values = x.to_numpy(dtype=float, na_value=np.nan)
            missing = ~np.isfinite(values)
            if fit:
                self.fill_ = np.median(values[~missing]) if (~missing).any() else 0.
                self.scaler_ = StandardScaler()
            values = np.where(missing, self.fill_, values)[:, None]
            encoded = self.scaler_.fit_transform(values) if fit else self.scaler_.transform(values)
        return np.column_stack((encoded, missing))

    def fit(self, X, y):
        x = X.iloc[:, 0]
        self.classes_ = np.array([0, 1])
        self.boolean_ = pd.api.types.is_bool_dtype(x)
        self.categorical_ = not self.boolean_ and not pd.api.types.is_numeric_dtype(x)
        design = self.design(x, fit=True)
        self.prior_ = np.mean(y)
        self.model_ = None
        if 0 < self.prior_ < 1:
            self.model_ = LogisticRegression(solver="lbfgs", tol=1e-8, max_iter=1000).fit(design, y)
        if not (self.boolean_ or self.categorical_):
            values, keys = self.ordered_keys(x)
            finite = np.isfinite(values)
            order = np.lexsort((keys[finite], values[finite]))
            positions = len(order) * np.arange(1, 5) // 5
            boundaries = order[positions] if len(order) else []
            self.edges_ = list(zip(values[finite][boundaries], keys[finite][boundaries]))
        return self

    @staticmethod
    def ordered_keys(x):
        # Candidate IDs survive every fold and slice. Hashing avoids date/order bias in ties.
        keys = pd.util.hash_pandas_object(x.index, index=False).to_numpy()
        return x.to_numpy(dtype=float, na_value=np.nan), keys

    def groups(self, x):
        if self.boolean_:
            return x.map({True: "true", False: "false"}).astype(object).fillna("missing")
        if self.categorical_:
            return ("category_" + x.astype("string")).fillna("missing")
        values, keys = self.ordered_keys(x)
        bins = np.ones(len(x), dtype=int)
        for edge, key in self.edges_:
            bins += (values > edge) | ((values == edge) & (keys >= key))
        # A fold without observed training values has no quintile boundaries.
        names = np.array(["missing", "q1", "q2", "q3", "q4", "q5", "unbinned"])
        return names[np.where(np.isfinite(values), bins if self.edges_ else 6, 0)]

    def predict_proba(self, X):
        if self.model_ is None:
            return np.tile([1 - self.prior_, self.prior_], (len(X), 1))
        return self.model_.predict_proba(self.design(X.iloc[:, 0]))


def window_rows(candidates, sessions, horizon):
    """Keep complete entry-based windows within the supplied cutoff calendar."""
    entry = sessions.get_indexer(candidates.entry_date)
    signal = sessions.get_indexer(candidates.date)
    if ((signal >= 0) & (entry >= 0) & (entry <= signal)).any():
        raise ValueError("Invalid candidate signal or entry session")
    last = entry + horizon - 1
    keep = (signal >= 0) & (entry >= 0) & (last < len(sessions))
    rows = candidates.loc[keep].copy()
    rows["label_end"] = sessions.take(last[keep])
    return rows


def load_inputs():
    with (ROOT / "config/ml_study.toml").open("rb") as stream:
        horizon = tomllib.load(stream)["labels"]["horizon"]
    cutoff = pd.Timestamp(ML_STUDY_CUTOFF, tz="Asia/Kolkata")
    sessions = pd.DatetimeIndex(pd.read_parquet(
        ROOT / "data/raw/day/NSE_NIFTY 50.parquet", columns=["date"],
        filters=[("date", "<=", cutoff)],
    ).date).sort_values()
    if not sessions.is_unique:
        raise ValueError("Duplicate NIFTY sessions")
    filters = [("date", "<=", sessions[-horizon - 1])]
    candidates = pd.read_parquet(ML / "candidates.parquet", filters=filters,
                                 columns=KEY + ["episode_first", "entry_date"])
    rows = window_rows(candidates, sessions, horizon).set_index(KEY)
    if not rows.index.is_unique:
        raise ValueError("Duplicate candidate keys")

    def aligned(path, columns):
        frame = pd.read_parquet(path, columns=KEY + columns, filters=filters)
        frame = frame.set_index(KEY)
        if not frame.index.is_unique:
            raise ValueError(f"Duplicate keys in {path.name}")
        indexer = frame.index.get_indexer(rows.index)
        if (indexer < 0).any():
            raise ValueError(f"Missing candidate keys in {path.name}")
        return frame.take(indexer).reset_index(drop=True)

    path = ML / "factors.parquet"
    features = aligned(path, [x for x in pq.read_schema(path).names if x not in KEY])
    path = ML / "labels.parquet"
    labels = aligned(path, [x for x in pq.read_schema(path).names if x.endswith(("__r", "__hit"))])
    rows["label_end"] = rows.label_end.dt.tz_localize(None)
    rows = rows.reset_index()[["date", "label_end", "episode_first"]]
    rows["date"] = rows.date.dt.tz_localize(None)
    rows.attrs["excluded"] = len(candidates) - len(rows)
    return rows, sessions.tz_localize(None), features, labels


def choose_pairs(rows, sessions, labels, min_valid=2000):
    """Choose each outer fold's outcome from jointly valid training hit/R rows."""
    folds = [(method, f) for method in METHODS for f in validation.study_folds(rows, sessions, method)]
    choices = {}
    summary = []
    for hit in sorted(name for name in labels if name.endswith("__hit")):
        pair = hit.removesuffix("__hit")
        r = labels[pair + "__r"].to_numpy(dtype=float, na_value=np.nan)
        valid = labels[hit].isin([0, 1]).to_numpy() & np.isfinite(r)
        r = np.where(valid, r, np.nan)
        summary.append((pair, valid.sum(), np.nanmean(r) if valid.any() else np.nan))
        for method, fold in folds:
            training = r[fold.train]
            n = np.isfinite(training).sum()
            if n < min_valid:
                continue
            mean = np.nanmean(training)
            key = (method, fold.start)
            if key not in choices or mean > choices[key][1]:
                choices[key] = (pair, mean, n)
    if len(choices) != len(folds):
        raise ValueError("A fold has no eligible training pair")
    return choices, pd.DataFrame(summary, columns=["pair", "valid", "mean_r"])


def prediction_inputs(rows, labels, choices):
    """Project each selected pair onto its valid cohort before calling the validation framework."""
    plans = []
    for method in METHODS:
        selected = {fold: v[0] for (m, fold), v in choices.items() if m == method}
        for pair in sorted(set(selected.values())):
            hit, r = labels[pair + "__hit"], labels[pair + "__r"]
            valid = hit.isin([0, 1]) & np.isfinite(r)
            frame = rows.loc[valid].copy()
            frame["hit"] = hit[valid].astype(int)
            frame["r"] = r[valid].astype("float64")
            plans.append((method, pair, [k for k, v in selected.items() if v == pair], frame))
    return plans


def metrics(rows, group_names):
    means = rows.groupby("group").r.agg(["count", "mean"])
    result = dict(n=len(rows), mean_r=rows.r.mean(),
                  auc=roc_auc_score(rows.hit, rows.prediction) if rows.hit.nunique() > 1 else np.nan,
                  brier=brier_score_loss(rows.hit, rows.prediction))
    for name in group_names:
        result[name + "_n"] = int(means.at[name, "count"]) if name in means.index else 0
        result[name + "_mean_r"] = means.at[name, "mean"] if name in means.index else np.nan
    result["q5_minus_q1_r"] = result.get("q5_mean_r", np.nan) - result.get("q1_mean_r", np.nan)
    result["missing_minus_observed_r"] = result["missing_mean_r"] - rows.loc[rows.group != "missing", "r"].mean()
    return result


def study_factor(name, series, sessions, plans):
    missing = series.isna()
    if pd.api.types.is_numeric_dtype(series):
        missing = missing | ~np.isfinite(series)
    missing_share = float(missing.mean())
    output = []
    fitted = []
    for method in METHODS:
        predictions = []
        for m, pair, selected, frame in plans:
            if m != method:
                continue
            x = series.loc[frame.index].to_frame()
            used = set()
            for fold in validation.study_folds(frame, sessions, method):
                if fold.start not in selected:
                    continue
                model = FactorClassifier().fit(x.iloc[fold.train], frame.hit.iloc[fold.train])
                test = x.iloc[fold.test]
                predictions.append(frame.iloc[fold.test].assign(
                    fold=fold.start, group=model.groups(test.iloc[:, 0]),
                    prediction=model.predict_proba(test)[:, 1]))
                used.add(fold.start)
            if used != set(selected):
                raise ValueError(f"Missing selected test folds for {pair}")
            fitted.append((name, method, pair, len(used), len(used)))
        groups = pd.concat(predictions, ignore_index=True)
        groups["year"] = groups.date.dt.year
        if model.boolean_:
            group_names = ["false", "true"]
        elif model.categorical_:
            group_names = sorted(set(groups.group) - {"missing"})
        else:
            group_names = ["q1", "q2", "q3", "q4", "q5"]
            if groups.group.eq("unbinned").any():
                group_names.append("unbinned")
        group_names.append("missing")
        for population in ("all", "episode_first"):
            subset = groups if population == "all" else groups[groups.episode_first]
            slices = [("pooled", "all", subset)]
            slices.extend(("block", k.date().isoformat(), g) for k, g in subset.groupby("fold"))
            slices.extend(("year", str(k), g) for k, g in subset.groupby("year"))
            for period, value, group in slices:
                output.append(dict(factor=name, method=method, population=population, period=period,
                                   value=value, missing_share=missing_share, missing_gt_30pct=missing_share > .3,
                                   **metrics(group, group_names)))
    return output, fitted


def _init_worker(sessions, plans):
    global _sessions, _plans
    _sessions, _plans = sessions, plans


def _worker(series):
    return study_factor(series.name, series, _sessions, _plans)


def rank_results(results):
    by = results.groupby(["method", "population", "period", "value"])
    results["rank_auc"] = by["auc"].rank(method="min", ascending=False).astype("Int64")
    return results


def table(frame):
    """Small Markdown tables without optional pandas rendering dependencies."""
    def cell(x):
        if pd.isna(x):
            return "—"
        return f"{x:.4f}" if isinstance(x, (float, np.floating)) else str(x)

    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def blocked_return_range(rows, sessions, labels, choices):
    """Identify the largest absolute held-out R and its contribution to the block mean."""
    records = []
    for fold in validation.study_folds(rows, sessions, "blocked"):
        pair = choices["blocked", fold.start][0]
        hits = labels[pair + "__hit"].iloc[fold.test]
        returns = labels[pair + "__r"].iloc[fold.test]
        valid = returns[hits.isin([0, 1]) & np.isfinite(returns)].astype(float)
        if len(valid):
            extreme = valid.loc[valid.abs().idxmax()]
            records.append((abs(extreme), extreme, pair, fold.start, len(valid), valid.mean()))
    return max(records)


def report(results, choices, pairs, fits, rows, excluded, return_range):
    fields = ["factor", "rank_auc", "auc", "brier", "q5_minus_q1_r", "missing_minus_observed_r", "missing_n", "missing_mean_r"]
    pooled = results[results.period == "pooled"]
    walk = pooled[pooled.method == "walk_forward"]
    def describe(population):
        best = walk[walk.population == population].sort_values(["rank_auc", "factor"]).iloc[0]
        return f"`{best.factor}` led with held-out AUC {best.auc:.4f} across {best.n:,} rows."

    _, extreme, pair, start, count, mean = return_range
    text = [
        "# the single-factor study-factor study",
        "On all walk-forward candidates, " + describe("all") + " On episode-first candidates, "
        + describe("episode_first"),
        f"In the blocked test starting "
        f"{start:%Y-%m-%d}, the selected pair `{pair}` had a {extreme:,.1f}R outcome. That single "
        f"row contributed {extreme/count:.5f}R to the block mean of {mean:.3f}R over {count:,} rows. "
        "All reported metrics retain the supplied returns.",
        f"The study covers {len(rows):,} complete candidate windows. Signals run from "
        f"{rows.date.min():%Y-%m-%d} through {rows.date.max():%Y-%m-%d}. The latest label ends "
        f"on {rows.label_end.max():%Y-%m-%d}, before or on the study cutoff of {ML_STUDY_CUTOFF}. "
        f"The NIFTY calendar and complete-window check excluded {excluded:,} additional rows "
        "among signals early enough for a 60-session window.",
        "Within each purged training fold, the chosen stop/target pair maximized mean after-cost R "
        "among pairs with at least 2,000 jointly valid hit and R labels. Each factor predicts the "
        "probability of hitting the target first. Each univariate logistic fit includes a missing indicator and the factor value. "
        "Numeric and boolean values use training median imputation and standardization. "
        "Categorical values use training mode imputation and one-hot encoding.",
        "Each test fold uses its selected pair's valid rows. Both the all-row and episode-first "
        "reports use the same fitted models. Numeric Q1–Q5 boundaries use observed training values "
        "in ascending order, breaking ties by a stable hash of the candidate row ID. Test rows "
        "keep their fold groups across all slices. Boolean and categorical values retain their "
        "own groups. Missing values always form a separate group. Pooled R weights rows equally. Pooled AUC and Brier "
        "use all held-out predictions for the indicated method and population.",
        f"The reported run fitted {fits.fits.sum():,} models and used {fits.used.sum():,} fold models for "
        "reporting. Screening 110 factors makes the highest observed AUCs exploratory. The study "
        "holdout remains reserved.",
        "The [Parquet results](../../data/processed/ml/single_factors.parquet) contain every "
        "factor's AUC rank, AUC, Brier, group counts and mean R, Q5 minus Q1 mean R, and missing minus observed mean R "
        "for both populations, pooled and by test block and year. Missing shares use all complete "
        "candidate windows before pair-specific validity filtering.",
    ]
    for method in METHODS:
        for pop in ("all", "episode_first"):
            group = pooled[(pooled.method == method) & (pooled.population == pop)]
            best = group.sort_values(["rank_auc", "factor"]).iloc[0]
            text.extend([f"## {method} · {pop}",
                         table(group.sort_values(["rank_auc", "factor"])[fields].head(10)),
                         f"The highest pooled AUC was {group.auc.max():.4f} for "
                         f"{', '.join(group.loc[group.rank_auc.eq(1), 'factor'])}. "
                         f"The group, block and year results below track "
                         f"the pooled AUC leader, `{best.factor}`.",
                         table(pd.DataFrame([(col[:-2], int(best[col]), best[col[:-2] + "_mean_r"])
                                             for col in best.index if col.endswith("_n") and pd.notna(best[col])],
                                            columns=["factor group", "rows", "mean R"])),
                         table(results[(results.factor == best.factor) & (results.method == method)
                                       & (results.population == pop) & (results.period != "pooled")][
                             ["period", "value", "n", "auc", "brier", "q5_minus_q1_r", "missing_minus_observed_r"]])])
    text.extend(["## Missing factors above 30%",
                 table(pooled[pooled.missing_gt_30pct][["factor", "missing_share"]].drop_duplicates()
                       .sort_values("missing_share", ascending=False)),
                 "## Fold choices",
                 table(pd.DataFrame([(m, k.date(), *v) for (m, k), v in choices.items()],
                                    columns=["method", "test start", "selected pair", "train mean R", "train rows"])),
                 "## Pair comparison",
                 "Descriptive means over all complete, valid study rows. Fold selection used only "
                 "the training means in the preceding table.",
                 table(pairs.sort_values("pair"))])
    return "\n\n".join(text) + "\n"


def configuration_entry(fits, choices):
    counts = fits.groupby(["method", "pair"], as_index=False)[["fits", "used"]].sum()
    return ("## the single-factor study-factor study\n\n"
            f"110 factors × {len(choices)} selected outer folds = {fits.used.sum():,} reported fold models. "
            f"Total fits were **{fits.fits.sum():,}**. Each fit uses the pair selected inside its training fold. "
            "The 35 training-mean comparisons "
            "per fold also increase selection opportunities. Episode and calendar breakdowns reuse "
            "predictions. Rankings are exploratory given this multiple testing.\n\n" + table(counts) + "\n")


def run(workers):
    rows, sessions, features, labels = load_inputs()
    choices, pairs = choose_pairs(rows, sessions, labels)
    plans = prediction_inputs(rows, labels, choices)
    return_range = blocked_return_range(rows, sessions, labels, choices)
    del labels
    output, fits = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(sessions, plans)) as pool:
        for i, (metrics_rows, fit_rows) in enumerate(pool.map(_worker, (features[k] for k in features)), 1):
            output.extend(metrics_rows)
            fits.extend(fit_rows)
            if i % 10 == 0:
                print(f"Completed {i}/{len(features.columns)} factors", flush=True)
    results = rank_results(pd.DataFrame(output))
    counts = pd.DataFrame(fits, columns=["factor", "method", "pair", "fits", "used"])
    results.to_parquet(ML / "single_factors.parquet", index=False)
    (RESULTS / "single_factors.md").write_text(report(results, choices, pairs, counts, rows, rows.attrs["excluded"],
                                                          return_range))
    ledger = RESULTS / "configurations.md"
    existing = ledger.read_text() if ledger.exists() else "# ML study configurations\n"
    section = configuration_entry(counts, choices)
    pattern = r"(?ms)^## the single-factor study-factor study\n.*?(?=^## |\Z)"
    prior = re.search(pattern, existing)
    if prior:
        body = prior.group().rstrip()
        previous = re.findall(r"Total fits were \*\*([\d,]+)\*\*", body)
        body = re.sub(r"\n\nCumulative fits across completed runs[^\n]*", "", body)
        addition = section.split("\n\n", 1)[1].rstrip()
        total = sum(int(x.replace(",", "")) for x in previous) + counts.fits.sum()
        record = (f"{body}\n\n### Run {len(previous) + 1}\n\n{addition}\n\n"
                  f"Cumulative fits across completed runs equal **{total:,}**.\n\n")
        updated = existing[:prior.start()] + record + existing[prior.end():]
    else:
        updated = existing.rstrip() + "\n\n" + section
    ledger.write_text(updated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args().workers)
