"""Frozen the price-only rerun dividend-strategy tearsheet. Returns are decimal internally."""
import argparse
import calendar
from contextlib import contextmanager
from itertools import combinations
import json
from pathlib import Path
import shutil
from statistics import NormalDist
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.backtest.costs import DEFAULT_COSTS, price_fills
from src.config import ML_STUDY_CUTOFF, RESEARCH_CUTOFF, research_only
from src.models.labels import _costs, _tariffs

ROOT = Path(__file__).resolve().parents[2]
SANDBOX = ROOT / "data/price_only/root"
ML = SANDBOX / "data/processed/ml"
CACHE = ML / "tearsheet"
BOOKS = ML / "holdout"
CAPITAL = 1_000_000.0
BENCHMARKS = ("NIFTY SMALLCAP 250", "NIFTY 50", "NIFTY 500")
QUANTILES = [.05, .1, .25, .5, .75, .9, .95]


def ratio(x, y):
    return x / y if y != 0 else np.nan


def annual_growth(equity, capital):
    days = (equity.index[-1] - equity.index[0]).days
    return (equity.iloc[-1] / capital) ** (365.25 / days) - 1 if days else np.nan


def daily_returns(equity, capital):
    return equity / equity.shift(fill_value=capital) - 1


def compound(returns, freq):
    return (1 + returns).resample(freq).prod(min_count=1) - 1


def calendar_stats(returns):
    monthly = compound(returns, "ME")
    grid = monthly.groupby([monthly.index.year, monthly.index.month]).first().unstack()
    grid = grid.reindex(columns=range(1, 13)).rename(columns=lambda m: calendar.month_abbr[m])
    grid["Year"] = (1 + monthly).groupby(monthly.index.year).prod() - 1
    rolling = {}
    for n in (12, 36):
        cumulative = (1 + monthly).rolling(n).apply(np.prod, raw=True) - 1
        rolling[n] = cumulative.agg(["min", "median", "max"])
    quarters = compound(returns, "QE")
    extremes = quarters.loc[[quarters.idxmin(), quarters.idxmax()]].copy()
    extremes.index = ["Worst " + str(extremes.index[0].date()), "Best " + str(extremes.index[1].date())]
    return grid, pd.DataFrame(rolling).T, extremes


def drawdowns(equity, capital):
    peak, start = capital, equity.index[0]
    depth = 0.
    rows, underwater = [], []
    for date, value in equity.items():
        dd = min(value / peak - 1, 0.)
        underwater.append(dd)
        if value >= peak:
            if depth < 0:
                rows.append((depth, start.date(), bottom.date(), date.date(), (date - start).days))
            peak, start, depth = value, date, 0.
        elif dd < depth:
            depth, bottom = dd, date
    if depth < 0:
        rows.append((depth, start.date(), bottom.date(), None, (date - start).days))
    episodes = pd.DataFrame(rows, columns=["depth", "start", "bottom", "recovery", "calendar days"])
    return episodes.sort_values("depth").head(5), np.sqrt(np.mean(np.square(underwater)))


def distribution(r):
    out = {"skew": r.skew(), "excess kurtosis": r.kurt()}
    for level in (95, 99):
        cutoff = r.quantile(1 - level / 100)
        out[f"VaR {level} (loss)"] = -cutoff
        out[f"CVaR {level} (loss)"] = -r[r <= cutoff].mean()
    return out


def sharpe_interval(returns, draws=5000, block=21, seed=50):
    """Circular stationary bootstrap. Geometric block lengths, truncated at n observations."""
    x = np.asarray(returns, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    doubled = np.tile(x, 2)
    cs = np.r_[0., doubled.cumsum()]
    ss = np.r_[0., (doubled ** 2).cumsum()]
    total, squares = np.zeros(draws), np.zeros(draws)
    left = np.full(draws, n)
    while (active := np.flatnonzero(left)).size:
        size = np.minimum(left[active], rng.geometric(1 / block, len(active)))
        start = rng.integers(n, size=len(active))
        total[active] += cs[start + size] - cs[start]
        squares[active] += ss[start + size] - ss[start]
        left[active] -= size
    variance = (squares - total ** 2 / n) / max(n - 1, 1)
    valid = variance > np.finfo(float).eps * squares
    sample = total[valid] / n / np.sqrt(variance[valid]) * np.sqrt(252)
    bounds = np.quantile(sample, [.025, .975]) if sample.size else [np.nan, np.nan]
    return ratio(x.mean(), x.std(ddof=1)) * np.sqrt(252), *bounds


def relative_stats(port, bench):
    pair = pd.concat([port.rename("portfolio"), bench.rename("index")], axis=1).dropna()
    active = pair.portfolio - pair["index"]
    te = active.std() * np.sqrt(12)
    out = {"months": len(pair), "tracking error (annual)": te,
           "information ratio": ratio(active.mean() * 12, te), "share months beating": (active > 0).mean()}
    alpha = tstat = beta = r2 = treynor = np.nan
    if len(pair) > 2 and pair["index"].nunique() > 1:
        fit = sm.OLS(pair.portfolio, sm.add_constant(pair["index"])).fit(
            cov_type="HAC", cov_kwds={"maxlags": 6})
        alpha, beta = fit.params
        tstat, r2 = fit.tvalues.iloc[0], fit.rsquared
        treynor = ratio(pair.portfolio.mean() * 12, beta)
    return dict(out, beta=beta, R2=r2, Treynor=treynor, monthly_alpha=alpha, NW_t=tstat)


def trade_stats(trades):
    r = trades.r
    ret = trades.pnl / trades.buy_debit
    gaps = r[r < -1]
    kelly = ratio(ret.mean(), ret.var())
    return {"trades": len(r), "expectancy (INR)": trades.pnl.mean(),
            "gap count": len(gaps), "gap mean R": gaps.mean(), "gap worst R": gaps.min(),
            "SQN": np.sqrt(len(r)) * ratio(r.mean(), r.std()),
            "SQN capped": np.sqrt(min(len(r), 100)) * ratio(r.mean(), r.std()),
            "Kelly": kelly, "half Kelly": kelly / 2, "Kelly / 10% position": kelly / .1}


def excursions(trade, bars):
    held = bars.loc[trade.entry:trade.exit, ["low", "high"]].copy()
    # For an opening exit the remainder of the exit session was never held.
    if trade.exit in held.index and "open" in trade.reason:
        held.loc[trade.exit] = trade.exit_price
    low = min(held.low.min(skipna=True), trade.entry_open) if held.low.notna().any() else trade.entry_open
    high = max(held.high.max(skipna=True), trade.entry_open) if held.high.notna().any() else trade.entry_open
    mae = min(low, trade.exit_price) / trade.entry_open - 1
    mfe = max(high, trade.exit_price) / trade.entry_open - 1
    exit_return = trade.exit_price / trade.entry_open - 1
    return {"MAE": mae, "MFE": mfe, "MAE R": mae / trade.risk_pct, "MFE R": mfe / trade.risk_pct,
            "winner giveback": ratio(mfe - exit_return, mfe) if trade.pnl > 0 else np.nan}


def participation(trade, native):
    prior = native.loc[native.index < trade.signal].tail(30)
    value = prior.close * prior.volume
    adv = value.mean() if len(value) == value.count() == 30 else np.nan
    return ratio(trade.entry_open * trade.qty, adv)


def equity_before(equity, entries, capital):
    """Account equity at the close before each entry (the sizing base), aligned to the trades."""
    position = equity.index.searchsorted(pd.DatetimeIndex(entries)) - 1
    values = equity.to_numpy()
    return pd.Series(np.where(position >= 0, values[np.maximum(position, 0)], capital), index=entries.index)


def capacity(part, equity_at_entry):
    """Participation at actual sizes; capacity from participation per rupee of account equity at each entry.

    Positions grow with the account, so the account size at which the p95 entry reaches X% of daily traded value is
    X / p95(participation / equity at entry).
    """
    p95 = part.quantile(.95)
    per_rupee = (part / equity_at_entry).quantile(.95)
    return {"valid entries": part.count(), "missing entries": part.isna().sum(), "median": part.median(),
            "p95": p95, "max": part.max(),
            **{f"account INR at {p}%": ratio(p / 100, per_rupee) for p in (1, 2, 5)}}


def annual_costs(trades, daily):
    legs = []
    for date, price, sign in [("entry", "entry_open", 1), ("exit", "exit_price", -1)]:
        fills = pd.DataFrame({"shares": sign * trades.qty, "open": trades[price],
                              "exchange": trades[date + "_tariff"]})
        legs.append(price_fills(fills, DEFAULT_COSTS).assign(year=trades[date].dt.year))
    columns = ["brokerage", "stt", "stamp", "exchange_fee", "sebi", "ipft", "gst", "dp", "slippage"]
    costs = pd.concat(legs).groupby("year")[columns].sum().reindex(daily.index.year.unique(), fill_value=0)
    equity = daily.equity.groupby(daily.index.year).mean()
    return costs, costs.div(equity, axis=0)


def after_tax(equity, trades, dividends):
    """Scale each later realised flow by equity retained after previous withdrawals."""
    gains = (trades.pnl - trades.dividends_received).groupby(trades.exit).sum()
    gains = gains.reindex(equity.index, fill_value=0) + dividends
    fy = equity.index.year + (equity.index.month >= 4)
    adjusted = equity.copy()
    scale, loss = 1., 0.
    rows = []
    for year, chunk in equity.groupby(fy):
        adjusted.loc[chunk.index] = chunk * scale
        net = gains.loc[chunk.index].sum() * scale
        date = chunk.index[-1]
        if date == equity.index[-1] and date.date() < pd.Timestamp(year, 3, 31).date():
            break
        taxable = net - loss
        tax = max(0., taxable) * .208
        loss = max(0., -taxable)
        adjusted.loc[date] -= tax
        scale = adjusted.loc[date] / chunk.iloc[-1]
        rows.append((year, net, tax, loss))
    return adjusted, pd.DataFrame(rows, columns=["FY ending March", "realised incl dividends", "tax INR", "loss carried"])


def read_stock(base, isin, end, cols):
    return pd.read_parquet(ROOT / f"data/processed/{base}/day/{isin}.parquet",
                           columns=["date", *cols], filters=[("date", "<=", end)]).set_index("date").sort_index()


def enrich(trades, folder, cache):
    if cache.exists():
        return pd.read_parquet(cache)
    source = folder / "scores.parquet" if (folder / "scores.parquet").exists() else ML / "candidates.parquet"
    keys = pd.read_parquet(source, columns=["isin", "date", "size_group"],
                           filters=[("date", ">=", trades.signal.min()), ("date", "<=", trades.signal.max())])
    trades = trades.merge(keys.rename(columns={"date": "signal"}), on=["isin", "signal"],
                          how="left", validate="m:1")
    if trades.size_group.isna().any():
        raise ValueError("Missing signal-date size group")
    details = {}
    for isin, group in trades.groupby("isin"):
        end = group.exit.max()
        bars = read_stock("adjusted_px", isin, end, ["low", "high", "bad_price", "exchange", "series"])
        bars.loc[bars.bad_price, ["low", "high"]] = np.nan
        venues = _tariffs(bars, _costs(5)).where(bars.low.notna()).dropna()
        native = read_stock("clean", isin, group.signal.max(), ["close", "volume"])
        for t in group.itertuples():
            details[t.Index] = dict(excursions(t, bars), participation=participation(t, native),
                                    entry_tariff=venues.loc[t.entry], exit_tariff=venues.asof(t.exit))
    enriched = trades.join(pd.DataFrame.from_dict(details, orient="index"))
    enriched.to_parquet(cache, index=False)
    return enriched


def turnover(daily):
    groups = daily.groupby(daily.index.year)
    return groups.gross_traded.sum() / groups.equity.mean()


def entry_mix(trades, key):
    return pd.crosstab(trades.entry.dt.year, trades[key], normalize="index")


def table(frame):
    if isinstance(frame, pd.Series):
        frame = frame.to_frame("value")
    def fmt(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{value:,.6g}"
        return str(value)
    rows = [[frame.index.name or "", *frame.columns], ["---"] * (1 + len(frame.columns))]
    rows.extend(frame.itertuples(name=None))
    return "\n".join("| " + " | ".join(map(fmt, row)) + " |" for row in rows)


def benchmark_returns(name, index):
    path, column = (("day/NSE_NIFTY 50", "close") if name == "NIFTY 50 price"
                    else (f"tri/{name}", "tri"))
    levels = pd.read_parquet(ROOT / f"data/raw/{path}.parquet", columns=["date", column],
                             filters=[("date", "<=", index[-1])]).set_index("date")[column].sort_index()
    prior = levels.loc[levels.index < index[0]].iloc[-1]
    series = levels.reindex(index, method="ffill")
    return daily_returns(series, prior)


def section(folder, capital, name, cache):
    daily = pd.read_parquet(folder / "daily.parquet").sort_index()
    trades = enrich(pd.read_parquet(folder / "trades.parquet"), folder, cache / "trades.parquet")
    equity = daily.equity
    returns = daily_returns(equity, capital)
    monthly = compound(returns, "ME")
    grid, rolling, quarters = calendar_stats(returns)
    dd, ulcer = drawdowns(equity, capital)
    sharpe, lo, hi = sharpe_interval(returns)
    taxed, fiscal = after_tax(equity, trades, daily.dividends_received)
    metrics = {"CAGR": annual_growth(equity, capital), "after-tax CAGR": annual_growth(taxed, capital),
               "max drawdown": dd.depth.min() if len(dd) else 0.,
               "daily Vol annualised": returns.std() * np.sqrt(252), "Ulcer index": ulcer,
               "Sortino annual": ratio(returns.mean(), np.sqrt(np.minimum(returns, 0).pow(2).mean())) * np.sqrt(252),
               "Omega daily": ratio(returns.clip(lower=0).sum(), -returns.clip(upper=0).sum()),
               "Sharpe annual": sharpe, "bootstrap 2.5%": lo, "bootstrap 97.5%": hi,
               f"worst day {returns.idxmin().date()}": returns.min(), "trade win rate": trades.pnl.gt(0).mean()}
    comparisons = {}
    years = {"Strategy": grid.Year}
    for label in (*BENCHMARKS, "NIFTY 50 price"):
        b = benchmark_returns(label, equity.index)
        comparisons[label] = relative_stats(monthly, compound(b, "ME"))
        name_label = label + " TRI" if label in BENCHMARKS else label
        metrics[f"{name_label} CAGR"] = annual_growth((1 + b).cumprod(), 1.)
        years[name_label] = (1 + b).groupby(b.index.year).prod() - 1
    costs, drag = annual_costs(trades, daily)
    risk = pd.DataFrame({"Daily": distribution(returns), "Monthly": distribution(monthly)})
    grouped = {f"R by {key}": trades.groupby(key).r.agg(["count", "mean", "median", "sum"])
               for key in ["reason", "size_group", "sector"]}
    ex = trades[["MAE", "MFE", "MAE R", "MFE R", "winner giveback"]]
    panels = {"Performance": pd.Series(metrics), "Monthly and yearly returns": grid,
              "Rolling cumulative returns (months)": rolling, "Calendar quarter extremes": quarters,
              "Deepest drawdowns": dd.set_index("start"), "Return distribution": risk,
              "Calendar years vs benchmarks": pd.DataFrame(years),
              "Monthly index comparisons": pd.DataFrame(comparisons).T,
              "Trade outcomes": pd.Series(trade_stats(trades)),
              "Trade percentiles": trades[["r", "sessions"]].quantile(QUANTILES),
              "Holding sessions": trades.sessions.value_counts().sort_index(),
              "Excursions (per-trade values in cache)": ex.agg(["count", "mean", "median", "min", "max"]),
              **grouped, "Gross turnover (buy + sell / mean equity)": turnover(daily),
              "Size share of entries": entry_mix(trades, "size_group"),
              "Sector share of entries": entry_mix(trades, "sector"),
              "Participation and capacity": pd.Series(capacity(trades.participation,
                                                               equity_before(daily.equity, trades.entry, capital))),
              "Closed-trade costs by fill year (INR)": costs, "Costs / mean annual equity": drag,
              "Financial year withdrawals (INR)": fiscal.set_index("FY ending March")}
    return "\n\n".join([f"## {name} ({equity.index[0].date()} to {equity.index[-1].date()})",
                         *(f"### {title}\n\n{table(frame)}" for title, frame in panels.items())])


@contextmanager
def staged_t44():
    # Modules derive data paths from __file__. Stage current source against frozen the price-only rerun inputs
    # so reruns cannot accidentally pick up the main project's scores or adjusted prices.
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("data", "config"):
            (root / name).symlink_to(SANDBOX / name)
        yield root


def sensitivity(cache, baseline):
    rows = []
    with staged_t44() as root:
        for extra in (0., .0025, .005, .01):
            folder = baseline
            if extra:
                code = ("from src.backtest.ml_holdout import comparison; import sys; "
                        "print(comparison(float(sys.argv[1]), True, extra_slippage=float(sys.argv[2]), "
                        "cache_dir=sys.argv[3]))")
                result = subprocess.run([sys.executable, "-c", code, str(CAPITAL), str(extra), str(cache)],
                                        cwd=root, capture_output=False, stdout=subprocess.PIPE, text=True, check=True)
                folder = Path(result.stdout.strip().splitlines()[-1])
            equity = pd.read_parquet(folder / "daily.parquet", columns=["equity"]).equity
            dd, _ = drawdowns(equity, CAPITAL)
            rows.append((extra, annual_growth(equity, CAPITAL), dd.depth.min() if len(dd) else 0.))
    return pd.DataFrame(rows, columns=["extra adverse per side", "CAGR", "max drawdown"])


def sharpe_probabilities(returns, trial_sharpes):
    """Bailey–López de Prado PSR and DSR, with all Sharpe ratios in daily units."""
    x = pd.Series(returns, dtype=float)
    trials = np.asarray(trial_sharpes, dtype=float)
    if len(x) < 4 or x.std() == 0 or not np.isfinite(x).all():
        raise ValueError("PSR needs four or more finite returns with positive variance")
    if not len(trials) or not np.isfinite(trials).all():
        raise ValueError("Missing trial Sharpe ratio")
    sr = x.mean() / x.std()
    skew, kurt = x.skew(), 3 + x.kurt()
    se = np.sqrt((1 - skew * sr + (kurt - 1) * sr**2 / 4) / (len(x) - 1))
    if not np.isfinite(se) or se <= 0:
        raise ValueError("Undefined Sharpe sampling error")
    n = len(trials)
    variance = trials.var(ddof=1) if n > 1 else 0.
    normal = NormalDist()
    benchmark = 0.
    if n > 1:
        benchmark = np.sqrt(variance) * (
            (1 - np.euler_gamma) * normal.inv_cdf(1 - 1 / n)
            + np.euler_gamma * normal.inv_cdf(1 - 1 / (n * np.e)))
    return pd.Series({"sessions": len(x), "trials": n, "daily SR": sr,
                      "trial SR variance (daily)": variance, "daily SR hurdle": benchmark,
                      "PSR vs zero": normal.cdf(sr / se), "DSR": normal.cdf((sr - benchmark) / se)})


def cscv(returns, blocks=16):
    """Evaluate every half-block selection and its complement on the same variants."""
    x = np.asarray(returns, dtype=float)
    if (x.ndim != 2 or x.shape[1] < 2 or blocks < 2 or blocks % 2
            or len(x) < max(4, blocks) or not np.isfinite(x).all()):
        raise ValueError("CSCV needs aligned finite returns and an even number of nonempty blocks")
    pieces = np.array_split(x, blocks)
    counts = np.array([len(piece) for piece in pieces])
    sums = np.array([piece.sum(axis=0) for piece in pieces])
    squares = np.array([(piece**2).sum(axis=0) for piece in pieces])
    halves = np.array(list(combinations(range(blocks), blocks // 2)))
    # The complement of row i is row -1-i in lexicographic combination order.
    n = counts[halves].sum(axis=1)[:, None]
    total = sums[halves].sum(axis=1)
    variance = (squares[halves].sum(axis=1) - total**2 / n) / (n - 1)
    if (variance <= 0).any():
        raise ValueError("A CSCV half has an undefined variant Sharpe")
    sr = total / n / np.sqrt(variance)
    winners = sr == sr.max(axis=1, keepdims=True)
    ranks = pd.DataFrame(sr[::-1]).rank(axis=1, method="average").to_numpy()
    # rank/(N+1) <= 0.5 is equivalent to a nonpositive relative-rank logit.
    below = ranks <= (x.shape[1] + 1) / 2
    pbo = ((below & winners).sum(axis=1) / winners.sum(axis=1)).mean()
    return {"blocks": blocks, "splits": len(halves), "PBO": pbo}


def calibration_deciles(held):
    # Midranks keep identical predictions together, including at a decile boundary.
    decile = 1 + np.floor((held.p.rank(method="average") - .5) * 10 / len(held)).astype(int)
    out = held.groupby(decile.rename("p decile")).agg(
        rows=("hit", "size"), mean_p=("p", "mean"), hit_rate=("hit", "mean")).reindex(range(1, 11))
    out["rows"] = out.rows.fillna(0).astype(int)
    return out


IIMA_FACTORS = ["MF", "SMB", "HML", "WML"]


def factor_regression(monthly, factors, lags=6):
    """Monthly decimal returns, with the IIMA MF column already in excess of RF."""
    panel = factors[[*IIMA_FACTORS, "RF"]].join(monthly.rename("portfolio"), how="inner").dropna()
    design = sm.add_constant(panel[IIMA_FACTORS], has_constant="add")
    if len(panel) <= max(lags, design.shape[1]) or np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Insufficient independent observations for IIMA regression")
    fit = sm.OLS(panel.portfolio - panel.RF, design).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return (pd.DataFrame({"coefficient": fit.params, "NW SE": fit.bse, "NW t": fit.tvalues})
            .rename(index={"const": "monthly alpha"}), len(panel), fit.rsquared)


def ranking_stats(frame, score, probability):
    from sklearn.metrics import roc_auc_score
    from src.models.multivariate import top_mean

    two_classes = frame.hit.nunique() == 2
    return {"rows": len(frame), "score AUC": roc_auc_score(frame.hit, score) if two_classes else np.nan,
            "p AUC": roc_auc_score(frame.hit, probability) if two_classes else np.nan,
            "top 20% mean R": top_mean(score, frame.r, .2)}


def monthly_decay(held):
    # A direct-R scorer and an expected-R scorer can put different scales on the same rank.
    rows = []
    for (_, month), group in held.groupby(["fold", held.date.dt.month - 1]):
        rows.append({"month": month, **ranking_stats(group, group.score, group.p)})
    return pd.DataFrame(rows).groupby("month").agg(
        folds=("rows", "size"), rows=("rows", "sum"), **{
            name: (name, "mean") for name in ("score AUC", "p AUC", "top 20% mean R")}
    ).rename_axis("months since January")


def train_refits(folds_dir, cache):
    """Invoked in the staged the price-only rerun working directory; persist only per-fold statistics."""
    from threadpoolctl import threadpool_limits
    from src.models import fixed_refit as refit

    choices = {p.parent.name: refit.fixed_choices(p) for p in Path(folds_dir).glob("*/fold.json")
               if not (Path(cache) / (p.parent.name + ".json")).exists()}
    if not choices:
        return
    study = refit.load_walk_forward(choices)
    for start, choice in sorted(choices.items()):
        _, frame, fold = refit.d.cohort(study, refit.WALK_FORWARD, pd.Timestamp(start))
        train = frame.iloc[fold.train]
        del frame
        with threadpool_limits(limits=1):
            model = refit.fit_fixed(train, study.types, choice)
            score, p = model.predict(train)
        stats = ranking_stats(train, score, p)
        del train, model, score, p
        dest = Path(cache) / (start + ".json")
        with TemporaryDirectory(dir=cache) as tmp:
            staged = Path(tmp) / dest.name
            staged.write_text(json.dumps(stats, allow_nan=False))
            staged.replace(dest)


def prediction_diagnostics(cache):
    folds = ML / "final_folds/walk_forward"
    paths = [folds / f"{year}-01-01" / "fold.json" for year in range(2017, ML_STUDY_CUTOFF.year + 1)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    if any(not (cache / (path.parent.name + ".json")).exists() for path in paths):
        code = ("from src.backtest.tearsheet import train_refits; import sys; "
                "train_refits(*sys.argv[1:])")
        with staged_t44() as root:
            subprocess.run([sys.executable, "-c", code, str(folds), str(cache)], cwd=root, check=True)
    years, predictions = [], []
    for path in paths:
        start = path.parent.name
        meta = json.loads(path.read_text())
        train = json.loads((cache / (start + ".json")).read_text())
        held = pd.read_parquet(path.with_name("predictions.parquet"),
                               columns=["fold", "date", "score", "p", "hit", "r"])
        held = research_only(held, cutoff=ML_STUDY_CUTOFF)
        year = pd.Timestamp(start).year
        if (train["rows"] != meta["training_rows"] or len(held) != meta["held_rows"]
                or not (held.fold.eq(start) & held.date.dt.year.eq(year)).all()):
            raise ValueError(f"the price-only rerun fold mismatch in {start}")
        test = ranking_stats(held, held.score, held.p)
        years.append({"year": year, "scorer": meta["scorer"],
                      **{f"train {k}": v for k, v in train.items()},
                      **{f"held {k}": v for k, v in test.items()}})
        predictions.append(held)
    held = pd.concat(predictions, ignore_index=True)
    return pd.DataFrame(years).set_index("year"), calibration_deciles(held), monthly_decay(held)


def study_returns(path, capital):
    equity = pd.read_parquet(path, columns=["equity"]).reset_index()
    equity = research_only(equity, cutoff=ML_STUDY_CUTOFF).set_index("date").equity.sort_index()
    if equity.empty or not equity.index.is_unique or not np.isfinite(equity).all() or (equity <= 0).any():
        raise ValueError(f"Invalid equity history in {path}")
    return daily_returns(equity, capital)


def variant_returns(period):
    main = ROOT / "data/processed/ml"
    series = {}
    # configurations.md counts four full-period portfolio-rules study and five corrected variants.
    for rule in ("none", "breadth", "ad", "ad_sector"):
        path = main / "portfolio_rules" / period / rule / "daily.parquet"
        series[f"the portfolio-rules study {rule}"] = study_returns(path, 10_000_000.)
    for variant in "abcde":
        path = main / "rule_variants" / variant / "all-stocks/portfolios" / (period + "_valid-labels")
        series[f"the portfolio-rules study variant {variant}"] = study_returns(path / "daily.parquet", 10_000_000.)
    for gate in ("30", "40", "50", "55", "60", "65", "70", "R1", "R2"):
        series[f"the breadth-variant study {gate}"] = study_returns(ML / "variants" / gate / "daily.parquet", CAPITAL)
    return pd.concat(series, axis=1, join="inner").sort_index()


def open_r_observations(trades, close, sessions):
    marks = []
    for trade in trades.itertuples():
        held = sessions[(sessions >= trade.entry) & (sessions < trade.exit)]
        r = (close.reindex(held) / trade.entry_open - 1) / trade.risk_pct
        marks.append(pd.Series(r.to_numpy(), index=pd.RangeIndex(1, len(r) + 1, name="day held")))
    return pd.concat(marks).dropna().rename("open R")


def open_r_curve(baseline, sessions, cache):
    path = cache / "open_r.parquet"
    if not path.exists():
        trades = pd.read_parquet(baseline / "trades.parquet",
                                 columns=["isin", "entry", "exit", "entry_open", "risk_pct"])
        trades = research_only(trades, "exit", ML_STUDY_CUTOFF)
        marks = []
        for isin, group in trades.groupby("isin"):
            bars = read_stock("adjusted_px", isin, group.exit.max(), ["close", "bad_price"])
            marks.append(open_r_observations(group, bars.close.mask(bars.bad_price), sessions))
        curve = pd.concat(marks).groupby(level=0).agg(["count", "mean"])
        with TemporaryDirectory(dir=cache) as tmp:
            staged = Path(tmp) / path.name
            curve.to_parquet(staged)
            staged.replace(path)
    return pd.read_parquet(path)


def section_b(baseline):
    period = f"2017-01-01_{ML_STUDY_CUTOFF}"
    cache = CACHE / "section-b" / period
    cache.mkdir(parents=True, exist_ok=True)
    years, calibration, decay = prediction_diagnostics(cache)
    variants = variant_returns(period)
    frozen = study_returns(baseline / "daily.parquet", CAPITAL)
    common = variants.index
    if not common.isin(frozen.index).all():
        raise ValueError("Frozen portfolio is missing common variant sessions")
    trial_sr = variants.mean() / variants.std()
    probabilities = sharpe_probabilities(frozen.loc[common], trial_sr)
    curve = open_r_curve(baseline, frozen.index, cache)
    peak = curve["mean"].idxmax()
    half = curve.loc[curve.index > peak, "mean"].le(curve.loc[peak, "mean"] / 2)
    crossing = (f"first half-peak crossing on day {half.idxmax()} ({half.idxmax() - peak} sessions after peak)"
                if curve.loc[peak, "mean"] > 0 and half.any() else "no observed half-peak crossing")
    parts = ["# the tearsheet · Part B", f"Walk-forward research period through {ML_STUDY_CUTOFF}.",
             "## Training and held-out performance",
             "Each refit uses its saved final-model study choices and purged price-only rerun training cohort. "
             "All valid candidates enter the comparison. Score AUC uses the ranking score and p AUC uses "
             "the hit probability. Top-quintile returns include score ties at the boundary.",
             table(years), "## Held-out calibration", "Pooled probability deciles use tied midranks.",
             table(calibration), "## Held-out performance by time since retraining",
             "January is month zero. Metrics are computed within each fold-month, then averaged "
             "equally across years with an estimate. This preserves each model's score scale.", table(decay),
             "## Portfolio trials and backtest overfitting",
             f"{len(variants.columns)} trials on {len(common)} common sessions from {common.min().date()} "
             f"through {common.max().date()}. The the portfolio-rules study ledger counts four market rules and five corrected "
             "rule variants on the ₹1 crore price-return basis. the breadth-variant study contributes nine ₹10 lakh "
             "dividend-crediting variants. Trial Sharpes use daily returns and zero risk-free rate.",
             table(trial_sr.rename_axis("variant").to_frame("daily Sharpe")),
             "CSCV selects the highest Sharpe in each half of 16 contiguous blocks. PBO measures how often "
             "its complementary-half rank falls at or below the median. Tied winners share weight.",
             table(pd.Series(cscv(variants))),
             "## Frozen portfolio Sharpe probabilities",
             "PSR tests a daily Sharpe of zero. DSR uses the expected maximum under the null, the nominal "
             "trial count and the sample variance of trial Sharpes. Correlation among variants limits "
             "the independent-trials interpretation.", table(probabilities),
             "## Open R by trading day held",
             "Each mark uses the adjusted close relative to entry, divided by initial risk. Day 1 is the "
             "entry session. Only positions still open after the session contribute. Missing or bad closes "
             "leave a gap. Later days describe the trades that survived to that age.",
             f"Mean open R peaks on day {peak}, with {crossing}.", table(curve),
             "## Indian four-factor regression",
             "Monthly portfolio return less IIMA RF is regressed on market excess return (MF), size (SMB), "
             "value (HML) and momentum (WML). Both IIMA Agarwalla–Jacob–Varma files are in percent and "
             "are converted to decimals. Only complete calendar months enter. Newey–West uses six lags."]
    monthly = compound(frozen, "ME")
    monthly = monthly.loc[monthly.index.date <= ML_STUDY_CUTOFF]
    monthly.index = monthly.index.tz_localize(None).to_period("M")
    for suffix in ("", "_SurvivorshipBiasAdjusted"):
        path = ROOT / f"data/raw/iima/2025-12_FourFactors_and_Market_Returns_Monthly{suffix}.csv"
        factors = pd.read_csv(path).set_index("Date")
        factors.index = pd.PeriodIndex(factors.index, freq="M")
        coefs, n, r2 = factor_regression(monthly, factors.loc[:monthly.index[-1]] / 100)
        parts.extend([f"### {'Survivorship-bias adjusted' if suffix else 'Standard'} factors",
                      f"{n} months, R² {r2:.4f}.", table(coefs)])
    (ROOT / "results/ml/tearsheet_b.md").write_text("\n\n".join(parts) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["section-a", "section-b"])
    args = parser.parse_args(argv)
    study_end = pd.Timestamp(ML_STUDY_CUTOFF)
    baseline = BOOKS / "backtests" / f"2017-01-01_{study_end.date()}_{CAPITAL}_dividends"
    if args.command == "section-b":
        section_b(baseline)
        return
    holdout = BOOKS / f"{(study_end + pd.Timedelta(days=1)).date()}_{RESEARCH_CUTOFF}_dividends"
    notes = ("Returns, drawdowns, allocations and participation are fractions. Risk-free rate is zero. "
             "Period returns include available sessions in boundary months, quarters and years. "
             "Rolling returns are cumulative. Monthly regressions use six Newey-West lags. "
             "Sharpe bounds use 5,000 stationary bootstrap samples, mean block 21 sessions (seed 50). "
             "Excursions use adjusted daily extremes. Intraday touch exits include the exit bar, whose "
             "intraday ordering is unknown. Winner giveback uses the price move to exit. "
             "Capacity scales the starting account and every historical order proportionally. "
             "Tax withdrawals occur only at completed March year ends. Kelly uses sample variance; "
             "a Kelly / 10% ratio above one implies a larger single-position allocation than the frozen sizing.")
    parts = ["# the tearsheet · Part A", notes]
    for folder, title, capital in [(baseline, "Walk-forward backtest", CAPITAL),
                                   (holdout, "Frozen holdout", json.loads((holdout / "run.json").read_text())["capital"])]:
        cache = CACHE / folder.name
        cache.mkdir(exist_ok=True, parents=True)
        parts.append(section(folder, capital, title, cache))
        if folder == baseline:
            parts.extend(["### Backtest slippage sensitivity (additional to configured fill costs)",
                          table(sensitivity(CACHE, baseline).set_index("extra adverse per side"))])
    output = ROOT / "results/ml/tearsheet_a.md"
    output.write_text("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
