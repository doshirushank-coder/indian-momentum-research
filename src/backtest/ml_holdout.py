"""Build and replay close-known the holdout study signals with a single frozen model."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

from src.backtest import ml_portfolio as p, ml_variant_inputs as inp
from src.backtest.ml_portfolio_variants import score_candidates
from src.config import ML_STUDY_CUTOFF, RESEARCH_CUTOFF
from src.models import holdout_model as hm

KEY = inp.KEY
cand_mod, factor_mod = inp.cand_mod, inp.factor_mod
bind = inp._with_dependencies
OUTPUT = p.DATA / "ml/holdout"
STUDY_END = p.local_day(ML_STUDY_CUTOFF)
BT_START = p.local_day("2017-01-01")


def check_freeze(model, root=p.ROOT, manifest=hm.FREEZE, *, require_commit=True):
    """Verify the artifact digest. The original the holdout study freeze must also match HEAD."""
    root = root.resolve()

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True).returncode
    if require_commit:
        relative = manifest.resolve().relative_to(root)
        if (not manifest.is_file() or git("ls-files", "--error-unmatch", "--", str(relative))
                or git("cat-file", "-e", f"HEAD:{relative.as_posix()}")
                or git("diff", "--quiet", "HEAD", "--", str(relative))
                or git("diff", "--cached", "--quiet", "HEAD", "--", str(relative))):
            raise ValueError("A clean committed the holdout study freeze is required")
    recorded = dict(hm.HASH_ROW.findall(manifest.read_text()))
    path = (model / "model.joblib").resolve()
    if recorded.get(str(path.relative_to(root))) != hm.digest(path):
        raise ValueError("Frozen model hash mismatch")


def read_days(path, columns, start, end, extra=()):
    if end > p.local_day(RESEARCH_CUTOFF):
        raise ValueError("End exceeds research cutoff")
    filters = [("date", "<=", end), *extra]
    if start is not None:
        filters.append(("date", ">=", start))
    return pd.read_parquet(path, columns=["date", *columns], filters=filters)


def calendar(start, end):
    return pd.DatetimeIndex(read_days(p.PRICE_INDEX, [], start, end).date.unique()).sort_values()


def close_candidates(frame, days, sessions, study, tuned, isin, *, start, end):
    """Use the candidate build signal rules even when the following open is unavailable.

    The the candidate build study export also annotates entry_open. Supply neutral positive
    opens to its entry lookup, including at the end of each tradable segment.
    Attach observed execution metadata only after the signal rows are known.
    """
    frame = frame.sort_values("date")
    observed = frame.set_index("date")
    neutral = frame.assign(open=1.)
    # Gaps can suppress the preceding close in the candidate build historical label cohort.
    good = pd.DatetimeIndex(frame.loc[frame.bad_price.eq(False), "date"])
    member_days = pd.DatetimeIndex(days).intersection(good).intersection(sessions)
    if member_days.empty:
        return None
    nxt = sessions.get_indexer(member_days) + 1
    gaps = (nxt == len(sessions)) | ~sessions.take(np.minimum(nxt, len(sessions)-1)).isin(good)
    normal = member_days[~gaps]
    parts = []
    if len(normal):
        built = cand_mod.stock_candidates(neutral, normal, sessions, study, tuned, isin, end.date())
        if built is not None and len(built):
            parts.append(built)
    for day in member_days[gaps]:
        prior = neutral.loc[neutral.date <= day]
        # Interior to the signal day, so no out-of-range date is manufactured.
        sentinel = day + pd.Timedelta(seconds=1)
        tail = prior.tail(1).assign(date=sentinel, open=1.)
        local = sessions[sessions <= day].append(pd.DatetimeIndex([sentinel]))
        signal = cand_mod.stock_candidates(pd.concat([prior, tail]), pd.DatetimeIndex([day]), local,
                                      study, tuned, isin, day.date())
        if signal is not None and len(signal):
            parts.append(signal)
    if not parts:
        return None
    out = pd.concat(parts).sort_values("date").reset_index(drop=True)
    pos = sessions.get_indexer(out.date)
    first = np.r_[True, np.diff(pos) > 5]
    out["episode_first"] = first
    out["episode_id"] = (isin + "-" + out.date.dt.strftime("%Y%m%d")).where(first).ffill()
    out = out.loc[out.date >= start].copy()
    idx = sessions.get_indexer(out.date) + 1
    entry = pd.Series(sessions.take(np.minimum(idx, len(sessions)-1)), index=out.index)
    out["entry_date"] = entry.where(idx < len(sessions))
    out["entry_open"] = out.entry_date.map(observed.open.where(observed.bad_price.eq(False)))
    return out


def candidate_job(job, *, sessions, start, end):
    builder = partial(close_candidates, start=start, end=end)
    loader = bind(cand_mod._stock_job, stock_candidates=builder, ML_STUDY_CUTOFF=end.date())
    return loader(job, sessions=sessions, study=cand_mod.study_settings(),
                  tuned=cand_mod.channel.settings(section="channel_tuned"))


def run_jobs(fn, jobs, workers):
    if workers == 1:
        return list(map(fn, jobs))
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fn, jobs, chunksize=2))


def candidates(start, end, workers, stocks=()):
    extra = [("in_universe", "==", True)]
    if stocks:
        extra.append(("isin", "in", list(stocks)))
    path = p.DATA / "universe.parquet"
    dates = read_days(path, [], None, end)
    sessions = pd.DatetimeIndex(dates.date.unique()).sort_values()
    current = read_days(path, ["isin", "band"], start, end, extra)
    active = inp.eligible_members(current, cand_mod.study_settings())["isin"]
    # Earlier membership supplies the candidate build episode IDs spanning the left boundary.
    membership = read_days(path, ["isin", "band"], None, end, extra+[("isin", "in", list(active.unique()))])
    members = inp.eligible_members(membership, cand_mod.study_settings())
    jobs = [(isin, pd.DatetimeIndex(g.date)) for isin, g in members.groupby("isin")]
    parts = run_jobs(partial(candidate_job, sessions=sessions, start=start, end=end), jobs, workers)
    parts = [part for part in parts if part is not None and not part.empty]
    if not parts:
        return inp.study_rows(cand_mod.OUTPUT, BT_START, BT_START-pd.Timedelta(days=1)), sessions
    rows = pd.concat(parts, ignore_index=True)
    periods = pd.read_parquet(p.DATA / "features/size_groups.parquet",
                              filters=[("effective_from", "<=", end.date())])
    rows = cand_mod.size_groups(rows, periods)[[*rows.columns, "size_group"]]
    return rows.sort_values(KEY).reset_index(drop=True), sessions


def factor_reader(bound):
    original = bind(factor_mod.read, ML_STUDY_CUTOFF=bound.date())
    def read(path, columns, end=None, filters=()):
        limit = min(p.local_day(end), bound) if end is not None else bound
        return original(path, columns, limit.date(), filters)
    return read


def factor_job(job, *, sessions, root, end):
    read = factor_reader(end)
    load = bind(factor_mod.load_bars, read=read)
    stock = bind(factor_mod.stock_job, read=read, load_bars=load)
    pattern = bind(factor_mod.pattern_job, load_bars=load)
    study = cand_mod.study_settings()
    bind(factor_mod.stock_step, stock_job=stock)(job[1], 1, root / "stock")
    isin, group = job
    pattern((isin, pd.DatetimeIndex(group.date)), calendar=sessions, study=study, directory=root / "pattern")


def factors(rows, sessions, end, workers, parent):
    with TemporaryDirectory(dir=parent) as tmp:
        root = Path(tmp)
        for name in ("stock", "pattern", "market"):
            (root / name).mkdir()
        signals = rows[factor_mod.SIGNAL_INPUTS]
        jobs = list(signals.groupby("isin", sort=False))
        run_jobs(partial(factor_job, sessions=sessions, root=root, end=end), jobs, workers)
        market = bind(factor_mod.market_step, read=factor_reader(end))(signals, root / "market")
        fresh = factor_mod.join_exact(factor_mod.read_parts(root / "stock"), market)
        fresh = factor_mod.join_exact(fresh, factor_mod.read_parts(root / "pattern"))
    # Use the same published column ordering and nullable dtypes as the factor table.
    template = inp.study_rows(factor_mod.OUTPUT, BT_START, BT_START-pd.Timedelta(days=1))
    if set(fresh) != set(template):
        raise ValueError("Factor columns differ from frozen the factor table")
    types = template.dtypes.to_dict()
    # pandas reads a nullable Parquet bool as object when its selected rows
    # contain nulls. Casting those nulls to NumPy bool would turn them True.
    for name, dtype in types.items():
        if dtype == np.dtype(bool) and fresh[name].isna().any():
            types[name] = object
            fresh[name] = fresh[name].astype(object).where(fresh[name].notna(), None)
    return fresh[template.columns].astype(types).sort_values(KEY).reset_index(drop=True)


def levels(rows):
    stock = bind(p.get_stock, read_days=read_days)
    parts = []
    for isin, group in rows.groupby("isin"):
        dates = pd.DatetimeIndex(group.date)
        bars = stock(isin, dates, True, True)
        close = bars.close.to_numpy(float)
        names = p._initial_average(bars.reset_index(drop=True), group.rider_name.reset_index(drop=True), close)
        avg = np.full(len(bars), np.nan)
        for name in p.ORDER:
            use = names.eq(name).fillna(False).to_numpy(bool)
            avg[use] = bars.loc[use, name]
        risk = close - np.fmax(close*(1-.08), np.fmin(avg, close-bars.atr_14))
        target = np.where(bars.pivot_in_forecast_window.fillna(False), bars.ppf_m_R3, bars.pp_m_R3)
        valid = p.signal_plans(group, bars, "unused", p.FixedRules())
        part = group[KEY].copy()
        part[inp.RISK] = np.asarray(risk)/close
        part[inp.REWARD] = (target-close)/close
        part["valid"] = part.date.isin(valid.date)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def build(start, end, workers, folder, stocks=()):
    rows, sessions = candidates(start, end, workers, stocks)
    if rows.empty:
        features = inp.study_rows(factor_mod.OUTPUT, BT_START, BT_START-pd.Timedelta(days=1))
        planned = rows[KEY].assign(**{inp.RISK: np.nan, inp.REWARD: np.nan, "valid": False})
    else:
        features = factors(rows, sessions, end, workers, folder)
        planned = levels(rows)
    return rows, features, planned


def score(rows, features, planned, artifact):
    def predict(frame):
        # The frozen encoders return column-major float32 arrays. Small BLAS
        # matrix-vector kernels can differ from annual the final-model study scores by a few
        # ULPs. Duplicate an existing input to use the full-batch kernel.
        if len(frame) < 128:
            batch = frame.iloc[np.arange(128) % len(frame)]
            scores, probability = artifact["model"].predict(batch)
            return scores[:len(frame)], probability[:len(frame)]
        return artifact["model"].predict(frame)
    return score_candidates(rows, features, planned, {**artifact, "model": SimpleNamespace(predict=predict)})


def gate_prepare(sessions, scores, carried, threshold):
    if threshold not in hm.final_model.THRESHOLDS:
        raise ValueError("Unknown frozen breadth threshold")
    stock = bind(p.get_stock, read_days=read_days)
    prepare = bind(p.prepare, read_days=read_days, get_stock=stock,
                   THRESHOLDS=dict.fromkeys(sessions.year.unique(), threshold))
    return prepare(sessions, scores, carried, p.FixedRules())


def simulate(sessions, scores, threshold, capital, dividends=False, *, exposure=None, extra_slippage=0.0):
    book = p.Portfolio("breadth", slots=10, sector_cap=4, capital=capital, rules=p.FixedRules(),
                       dividends=dividends, exposure=exposure, extra_slippage=extra_slippage)
    for year in sessions.year.unique():
        chunk = sessions[sessions.year == year]
        carried = {pos.plan.isin for pos in book.positions} | {plan.isin for plan in book.queue}
        if scores is None:  # Original the portfolio-rules study OOS cohort and year-specific thresholds.
            bars, plans = p.prepare(chunk, p.predictions(chunk[0], chunk[-1]), carried)
        else:
            bars, plans = gate_prepare(chunk, scores.loc[scores.date.isin(chunk)], carried, threshold)
        if dividends:
            p.add_dividend_yields(bars, chunk, reader=read_days)
        for i, day in enumerate(chunk):
            book.day(day, i, bars, plans.get(day, ()))
    return book.frames()


def save_book(directory, daily, trades):
    daily.to_parquet(directory / "daily.parquet")
    trades.to_parquet(directory / "trades.parquet", index=False)


def comparison(capital, dividends=False, *, extra_slippage=0.0, cache_dir=None):
    directory = OUTPUT / "backtests" if cache_dir is None else Path(cache_dir)
    dest = directory / f"{BT_START.date()}_{STUDY_END.date()}_{capital}"
    if dividends:
        dest = dest.with_name(dest.name + "_dividends")
    if extra_slippage:
        dest = dest.with_name(f"{dest.name}_extra_{extra_slippage!r}")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "breadth"
            stage.mkdir()
            daily, trades = simulate(p.calendar(BT_START, STUDY_END), None, None, capital, dividends,
                                     extra_slippage=extra_slippage)
            save_book(stage, daily, trades)
            stage.rename(dest)
    return dest


def report_section(name, daily, trades, capital):
    report = bind(p.report_section, INITIAL_CASH=capital, read_days=read_days)
    lines = report(name, daily, trades)
    lines += p.table(["Period", "Average cash share %"], [
        [period, (100*part.cash/part.equity).mean()] for period, part, _ in p.partitions(daily, trades)])
    return lines


def backtest_section(title, path, capital):
    return report_section(title, pd.read_parquet(path / "daily.parquet"),
                          pd.read_parquet(path / "trades.parquet"), capital)


def run(start, end, model, capital, backtest_capital, workers, *, dividends=False, freeze=hm.FREEZE):
    start, end = p.local_day(start), p.local_day(end)
    if start > end or end > p.local_day(RESEARCH_CUTOFF):
        raise ValueError("Invalid dates or end exceeds research cutoff")
    if not np.isfinite(capital) or capital <= 0 or workers < 1:
        raise ValueError("Capital and workers must be positive")
    if backtest_capital is not None and (not np.isfinite(backtest_capital) or backtest_capital <= 0):
        raise ValueError("Backtest capital must be positive")
    holdout = end > STUDY_END
    if holdout:
        check_freeze(model, manifest=freeze, require_commit=freeze.resolve() == hm.FREEZE.resolve())
        if backtest_capital is None:
            backtest_capital = capital
    dest = OUTPUT / f"{start.date()}_{end.date()}"
    if dest.exists():
        raise FileExistsError(f"Result already exists: {dest}")
    artifact = joblib.load(model / "model.joblib")
    choices = artifact["choices"]
    if choices["pair"] != hm.PAIR:
        raise ValueError("Wrong stop/target pair")
    sessions = calendar(start, end)
    if sessions.empty:
        raise ValueError("No trading sessions in range")
    rerun = comparison(backtest_capital, dividends) if backtest_capital is not None else None
    began = perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        rows, features, planned = build(start, end, workers, stage)
        # Score only plans valid at their signal close. the label grid outcomes and the
        # eventual entry/exit are never used to decide the scoring population.
        valid = planned.loc[planned.valid]
        accepted = valid[KEY].merge(rows, validate="1:1")
        if accepted.empty:
            scores = accepted[[*KEY, "rider_name", "size_group"]].assign(
                score=np.nan, p=np.nan, planned_rr=np.nan, breadth_above_ema50_pct=np.nan)
        else:
            scores = score(accepted, valid[KEY].merge(features, validate="1:1"), valid, artifact)
        if not np.isfinite(scores.score).all():
            raise ValueError("Nonfinite model score on a valid plan")
        for name, frame in [("candidates", rows), ("factors", features), ("levels", planned), ("scores", scores)]:
            frame.to_parquet(stage / f"{name}.parquet", index=False)
        daily, trades = simulate(sessions, scores, choices["threshold"], capital, dividends)
        save_book(stage, daily, trades)
        seconds = perf_counter()-began
        meta = dict(start=str(start.date()), end=str(end.date()), capital=capital, model_sha256=hm.digest(
            model / "model.joblib"), threshold=choices["threshold"], workers=workers, candidates=len(rows),
                    scored=len(scores), sessions=len(sessions), trades=len(trades), seconds=seconds)
        title = "the holdout study" if holdout else "the holdout study pre-holdout smoke run"
        if dividends:
            meta["dividends_received"] = float(daily.dividends_received.sum())
        lines = [f"# {title}", "", f"{start.date()} through {end.date()}, ₹{capital:,.0f} starting capital, "
                 f"breadth threshold {choices['threshold']}%. All fixed rules are enabled. Open positions are "
                 "marked at the final available close.", "",
                 f"{len(rows):,} candidates, {len(scores):,} valid close plans, {len(sessions)} sessions. "
                 f"Build and replay took {seconds:.1f} seconds with {workers} workers.", ""]
        if not holdout:
            estimate = seconds * (p.local_day(RESEARCH_CUTOFF)-STUDY_END).days / ((end-start).days+1)
            meta["estimated_holdout_seconds"] = estimate
            lines += [f"Calendar-duration extrapolation for the full holdout is {estimate/60:.1f} minutes. "
                      "This estimate includes fixed setup work and assumes similar candidate density.", ""]
        lines += report_section(title, daily, trades, capital)
        baseline = p.DATA / f"ml/portfolio_rules/{BT_START.date()}_{STUDY_END.date()}/breadth"
        lines += backtest_section(f"the portfolio-rules study breadth · ₹{p.INITIAL_CASH:,.0f}", baseline, p.INITIAL_CASH)
        if rerun is not None:
            lines += backtest_section(f"the portfolio-rules study breadth rerun · ₹{backtest_capital:,.0f}", rerun, backtest_capital)
        report = "\n".join(lines) + "\n"
        (stage / "report.md").write_text(report)
        (stage / "run.json").write_text(json.dumps(meta, indent=2)+"\n")
        stage.rename(dest)
    path = p.RESULTS / "holdout.md"
    if holdout or not path.exists() or path.read_text().startswith("# the holdout study pre-holdout"):
        path.write_text(report)
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--model", type=Path, default=hm.MODEL)
    parser.add_argument("--freeze", type=Path, default=hm.FREEZE,
                        help="Model hash manifest (defaults to the committed the holdout study freeze)")
    parser.add_argument("--dividends", action="store_true", help="Credit ex-date dividends in both replays")
    parser.add_argument("--capital", type=float, default=1_000_000)
    parser.add_argument("--backtest-capital", type=float,
                        help="Rerun the original the portfolio-rules study breadth portfolio at this starting capital")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    print(json.dumps(run(args.start, args.end, args.model, args.capital, args.backtest_capital, args.workers,
                         dividends=args.dividends, freeze=args.freeze)))


if __name__ == "__main__":
    main()
