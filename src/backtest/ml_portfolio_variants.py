"""The portfolio-rules study single-rule ablations under the frozen walk-forward breadth gate."""
from __future__ import annotations

import argparse
import hashlib
import json
from fcntl import LOCK_EX, flock
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from src.backtest import ml_portfolio as portfolio
from src.backtest import ml_variant_inputs as inputs
from src.backtest import ml_variant_model as folds
from src.models import dropone

VARIANTS = {
    "a": "Stage 2 gate off", "b": "3% support band off", "c": "8% maximum loss off",
    "d": "Minimum 2:1 reward/risk off", "e": "EMA50 close exit off",
}
ROOT = portfolio.DATA / "ml/rule_variants"
KEY = inputs.KEY
BREADTH = "breadth_above_ema50_pct"
PART2 = portfolio.PART2_HEADER


def fixed_rules(variant):
    return portfolio.FixedRules(max_loss=variant != "c", min_reward_risk=variant != "d",
                                exit_below_ema50=variant != "e")


def checkpoint(path, build):
    if path.is_file():
        return pd.read_parquet(path)
    frame = build()
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        frame.to_parquet(stage, index=False)
        stage.replace(path)
    return frame


def score_candidates(rows, factors, labels, artifact):
    frame = inputs.factor_mod.join_exact(factors, labels[[*KEY, inputs.RISK, inputs.REWARD]])
    if len(frame) != len(rows) or len(inputs.missing_rows(rows, frame)):
        raise ValueError("Candidate/factor/label keys differ")
    x = dropone.mv.prepare_values(frame, artifact["types"])
    x["planned_rr"] = frame[inputs.REWARD].div(frame[inputs.RISK].where(frame[inputs.RISK] > 0))
    scores, probability = artifact["model"].predict(x)
    out = frame[[*KEY, BREADTH]].assign(planned_rr=x.planned_rr, p=probability, score=scores)
    return out.merge(rows[[*KEY, "rider_name", "size_group"]], validate="1:1")


def annual_inputs(variant, start, end, stocks, sample, workers, sessions):
    folder = ROOT / variant / sample / f"{start.date()}_{end.date()}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "scores.parquet"
    if path.exists():
        return pd.read_parquet(path)
    # the final-model study includes a signal only if its entire 60-session label window fits before cutoff.
    last_signal = min(end, sessions[-1-inputs.cand_mod.study_settings()["labels"]["horizon"]])
    def candidates():
        built = inputs.build_candidates(variant, start, last_signal, stocks, workers)
        return built.loc[built.date.isin(sessions)].reset_index(drop=True)

    rows = checkpoint(folder / "candidates.parquet", candidates)
    labels = checkpoint(folder / "labels.parquet", lambda: inputs.build_labels(
        rows, variant, fixed_rules(variant), start, last_signal, stocks, sessions))
    factors = checkpoint(folder / "factors.parquet", lambda: inputs.build_factors(
        rows, start, last_signal, stocks, workers, folder))
    def score():
        if rows.empty:
            return rows[[*KEY, "rider_name", "size_group"]].assign(
                planned_rr=np.nan, p=np.nan, score=np.nan, replayable=False,
                breadth_above_ema50_pct=np.nan)
        artifact = joblib.load(folds.MODELS / str(start.year) / "model.joblib")
        out = score_candidates(rows, factors, labels, artifact)
        out["replayable"] = np.isfinite(out.score)
        if variant in ("a", "b", "e"):
            # Retain the final-model study original evaluation cohort for unchanged the candidate build stock-days.
            # Expanded stock-days enter on close-known rules and the actual next open.
            original = inputs.study_rows(inputs.cand_mod.OUTPUT, start, last_signal, stocks, KEY)
            reference = portfolio.predictions(start, last_signal)
            held = pd.MultiIndex.from_frame(reference[KEY])
            keys = pd.MultiIndex.from_frame(out[KEY])
            new = ~keys.isin(pd.MultiIndex.from_frame(original))
            out["replayable"] &= new | keys.isin(held)
            ref = reference.merge(out, on=KEY, suffixes=("_t35", ""), validate="1:1")
            expected = reference.loc[reference["isin"].isin(stocks)] if stocks else reference
            if len(ref) != len(expected) or not np.allclose(ref.score, ref.score_t35, atol=1e-9, rtol=0):
                raise ValueError("Variant lost or changed a frozen held-out score")
        return out
    return checkpoint(path, score)


def valid_label_keys(variant, sample, scores):
    """Stock-days whose variant label exists (full 60-session window), as in the final-model study held-out cohort."""
    if scores.empty:
        return scores[KEY]
    folders = {f"{d.year}" for d in scores.date}
    parts = [pd.read_parquet(f, columns=[*KEY, "next_avg__R3__r"])
             for f in sorted((ROOT / variant / sample).glob("*/labels.parquet")) if f.parent.name[:4] in folders]
    labels = pd.concat(parts, ignore_index=True)
    return labels.loc[np.isfinite(labels["next_avg__R3__r"]), KEY].drop_duplicates()


def scope_name(stocks):
    if not stocks:
        return "all-stocks"
    digest = hashlib.sha256(",".join(sorted(stocks)).encode()).hexdigest()[:16]
    return f"stocks-{digest}"


def run_one(variant, start, end, stocks, workers, sessions):
    sample = scope_name(stocks)
    # "valid-labels": only stock-days with a complete label window, the same cohort as the final-model study and part 1.
    dest = ROOT / variant / sample / "portfolios" / f"{start.date()}_{end.date()}_valid-labels"
    if (dest / "run.json").exists():
        return dest
    begin = perf_counter()
    market = portfolio.calendar(start, end)
    if not len(market):
        raise ValueError("No NSE sessions in interval")
    rules = fixed_rules(variant)
    book = portfolio.Portfolio("breadth", rules=rules)
    build_seconds, candidate_count = 0., 0
    for year in market.year.unique():
        chunk = market[market.year == year]
        t = perf_counter()
        scores = annual_inputs(variant, max(start, portfolio.local_day(f"{year}-01-01")),
                               min(end, portfolio.local_day(f"{year}-12-31")), stocks, sample, workers, sessions)
        build_seconds += perf_counter() - t
        candidate_count += len(scores)
        carried = {pos.plan.isin for pos in book.positions} | {p.isin for p in book.queue}
        signals = scores.loc[scores.replayable & scores.date.isin(chunk)]
        signals = signals.merge(valid_label_keys(variant, sample, scores), on=KEY, validate="1:1")
        bars, plans = portfolio.prepare(chunk, signals, carried, rules)
        for i, date in enumerate(chunk):
            book.day(date, i, bars, plans.get(date, ()))
    daily, trades = book.frames()
    meta = dict(variant=variant, start=str(start.date()), end=str(end.date()), stocks=stocks,
                candidates=candidate_count, days=len(daily), trades=len(trades),
                build_seconds=build_seconds, seconds=perf_counter()-begin)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "portfolio"
        stage.mkdir()
        daily.to_parquet(stage / "daily.parquet")
        trades.to_parquet(stage / "trades.parquet", index=False)
        (stage / "run.json").write_text(json.dumps(meta))
        try:
            stage.rename(dest)
        except OSError:
            if not (dest / "run.json").exists():
                raise
    return dest


def record(marker, description):
    path = portfolio.RESULTS / "configurations.md"
    with path.open("a+") as file:
        flock(file, LOCK_EX)
        file.seek(0)
        if not any(marker in line for line in file):
            file.write(f"\n{description} <!-- {marker} -->\n")


def baseline_comparison(lines, daily, meta):
    """Pair each period with the matching part-1 equity curve, when both began in cash."""
    beginning = "2017-01-01"
    folder = portfolio.DATA / f"ml/portfolio_rules/{beginning}_{portfolio.ML_STUDY_CUTOFF}/breadth"
    if meta["stocks"] or meta["start"] != beginning or not (folder / "run.json").exists():
        return
    baseline = pd.read_parquet(folder / "daily.parquet").loc[:daily.index[-1]]
    if not baseline.index.equals(daily.index):
        raise ValueError("Breadth baseline and variant session calendars differ")
    trades = pd.read_parquet(folder / "trades.parquet")
    base_lines = portfolio.report_section("breadth", baseline, trades.loc[trades.exit <= daily.index[-1]])
    i = next(n for n, line in enumerate(lines) if line.startswith("| Period | Return"))
    j = next(n for n, line in enumerate(base_lines) if line.startswith("| Period | Return"))
    end = lines.index("", i)
    paired = ["| Portfolio " + lines[i], "|---" + lines[i + 1]]
    for original, ablated in zip(base_lines[j+2:base_lines.index("", j)], lines[i+2:end], strict=True):
        paired.extend(["| Breadth baseline " + original, f"| ({meta['variant']}) " + ablated])
    lines[i:end] = paired


def publish(dest):
    meta = json.loads((dest / "run.json").read_text())
    variant = meta["variant"]
    scope = f"{meta['start']} to {meta['end']}"
    sample = ", ".join(meta["stocks"]) if meta["stocks"] else "all stocks"
    marker = f"rules_run-part2/{dest.relative_to(ROOT)}"
    record(marker, f"- the portfolio-rules study ({variant}), {scope}, {sample}. One breadth-gated portfolio, "
           f"{meta['days']} sessions, {meta['trades']} trades, {meta['seconds']:.1f} seconds.")
    daily = pd.read_parquet(dest / "daily.parquet")
    trades = pd.read_parquet(dest / "trades.parquet")
    title = f"({variant}) {VARIANTS[variant]} · {scope} · {sample}"
    lines = portfolio.report_section(title, daily, trades)
    lines[0] = "### " + title
    baseline_comparison(lines, daily, meta)
    lines += [f"Build and score {meta['build_seconds']:.1f} seconds. Total {meta['seconds']:.1f} seconds"
              f" excluding the shared fold refit. Scored {meta['candidates']:,} stock-days.", ""]
    path = portfolio.RESULTS / "portfolio_rules.md"
    # Keep the authored part-1 report intact. Each result is appended just once.
    with path.open("a+") as file:
        flock(file, LOCK_EX)
        file.seek(0)
        has_section = False
        for line in file:
            if marker + " -->" in line:
                return meta
            has_section |= line.rstrip() == PART2
        if not has_section:
            file.write(f"\n{PART2}\n\nThe full-universe [breadth baseline](#breadth) returned "
                       "37.0% CAGR with a −16.9% maximum drawdown. Each variant removes one rule. "
                       "Sample portfolios cover only the listed entry candidates. All use full the liquidity universe breadth.\n")
        file.write("\n" + "\n".join(lines) + f"\n<!-- {marker} -->\n")
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=[*VARIANTS, "all"], required=True)
    parser.add_argument("--start", default="2017-01-01")
    parser.add_argument("--end", default=str(portfolio.ML_STUDY_CUTOFF))
    parser.add_argument("--stocks", nargs="+", metavar="ISIN", default=[])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    start, end = map(portfolio.local_day, (args.start, args.end))
    if not portfolio.local_day("2017-01-01") <= start <= end <= portfolio.local_day(portfolio.ML_STUDY_CUTOFF):
        parser.error("Range must lie between 2017 and the ML study cutoff")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    years = range(start.year, end.year + 1)
    folds.ensure_models(years)
    for year in years:
        record(f"rules_run-part2-model/{year}", f"- the portfolio-rules study fold {year}. One outer pipeline refit with the final-model study "
               "saved choices, checked against all saved held-out probabilities and scores.")
    sessions = pd.DatetimeIndex(portfolio.read_days(
        portfolio.DATA / "nse_sessions.parquet", [], None,
        portfolio.local_day(portfolio.ML_STUDY_CUTOFF)).date.unique()).sort_values()
    for variant in VARIANTS if args.variant == "all" else [args.variant]:
        dest = run_one(variant, start, end, sorted(set(args.stocks)), args.workers, sessions)
        meta = publish(dest)
        print(f"({variant}) {meta['days']} sessions · {meta['trades']} trades · {meta['seconds']:.1f}s")


if __name__ == "__main__":
    main()
