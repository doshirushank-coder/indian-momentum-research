"""The channel tuning: tune the channel fit finder to hand-drawn reference channels.

    python -m src.features.channel_tuning            # tune on ~2/3 of the charts, score on the rest, write the report
    python -m src.features.channel_tuning --overlays # also draw overlay charts for the held-out charts

Labels: `data/labels/channel_labels_2026-11-29.csv`. They lie mostly in 2026, inside the ML study's holdout:
they are used ONLY for channel geometry and scale choice, never to evaluate or tune returns.

A drawn line is the straight line (in its scale: log or linear price against bar number) through its two endpoints.
Endpoints are TradingView line ends, not touches: past dates snap to the nearest session of our adjusted prices bars, future
dates extend by weekdays. The reviewed channel at the evaluation date t (last session, 2026-11-23; earlier for an "old"
channel that was later replaced) is compared with the channel fit using bars up to t only:
- growth per bar (log: slope of ln price; linear: slope / lower-line level at t), averaged over the two lines;
- width = ln(upper / lower) at t;
- level = ln(our lower / reference lower) at t;
- start = our start pivot vs the reviewed first touch of the lower line (low within `TOUCH` in log terms).
A chart **matches** when growth is within 15% and width within 20% (docs/methodology.md the channel tuning). Scale: the channel fit scale rule on both
fits vs the reviewed scale (SAMBHV: both acceptable). "none" charts should give no valid channel. Midlines, weekly and
monthly lines are recorded but not scored.
"""
from __future__ import annotations

import argparse
import itertools
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import research_only
from src.features.channel import choose_scale, fit_channel, settings

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "data/labels/channel_labels_2026-11-29.csv"
REPORT = ROOT / "results/ml/channel_tuning.md"
OVERLAYS = ROOT / "results/ml/channel_overlays"
CONFIG = ROOT / "config/channels.toml"
SEED = 20261129
TOUCH = 0.02
EVAL_OVERRIDE = {("GCSL", "old"): "2026-08-14", ("SPORTKING", "old"): "2026-10-30"}   # before the replacement channel
BOTH_SCALES = {"SAMBHV", "SANSERA"}                                                   # "fits both scales"
SCORED_LINES = {"lower", "upper", "daily_lower", "daily_upper", "old_lower", "old_upper", "new_lower", "new_upper"}


@dataclass
class Case:
    case: str
    symbol: str
    isin: str
    scale: str                      # reviewed scale, or "none"
    eval_date: pd.Timestamp | None
    lines: dict = field(default_factory=dict)   # "lower"/"upper" -> label row
    confidence: str = ""


def load_labels(path: Path = LABELS) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def build_cases(labels: pd.DataFrame, sym2isin: dict, last_date: pd.Timestamp) -> list[Case]:
    cases: dict[str, Case] = {}
    for r in labels.itertuples():
        if r.scale == "none":
            cases[r.symbol] = Case(r.symbol, r.symbol, sym2isin[r.symbol], "none", last_date, confidence=r.confidence)
            continue
        if r.line not in SCORED_LINES:
            continue
        if r.symbol == "UNIMECH" and r.scale == "linear":
            continue                                       # log scale preferred; the linear drawing is not parallel
        prefix, _, side = r.line.rpartition("_")
        prefix = "" if prefix == "daily" else prefix
        key = f"{r.symbol}_{prefix}" if prefix else r.symbol
        when = pd.Timestamp(EVAL_OVERRIDE.get((r.symbol, prefix), last_date.date().isoformat()))
        c = cases.setdefault(key, Case(key, r.symbol, sym2isin[r.symbol], r.scale, when, confidence=r.confidence))
        c.lines[side] = r
    return [c for c in cases.values() if c.scale == "none" or {"lower", "upper"} <= set(c.lines)]


def bar_index(sessions: pd.DatetimeIndex, day: str | pd.Timestamp) -> float:
    """Session number of a date: nearest session for past dates, weekdays beyond the last session for future ones."""
    day = pd.Timestamp(day)
    if day <= sessions[-1]:
        return float(np.abs((sessions - day).days).argmin())
    return float(len(sessions) - 1 + np.busday_count(sessions[-1].date(), day.date()))


def line_at(row, sessions: pd.DatetimeIndex, x: np.ndarray, log: bool) -> np.ndarray:
    x1, x2 = bar_index(sessions, row.start_date), bar_index(sessions, row.end_date)
    p1, p2 = float(row.start_price), float(row.end_price)
    if log:
        return np.exp(np.log(p1) + (np.log(p2) - np.log(p1)) * (x - x1) / (x2 - x1))
    return p1 + (p2 - p1) * (x - x1) / (x2 - x1)


def as_of(bars: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Bars up to and including `day` only: drawings, fits and the session calendar never see later dates."""
    return bars[bars.day <= day].reset_index(drop=True)


def user_geometry(case: Case, bars: pd.DataFrame) -> dict:
    """The reviewed channel at the evaluation date, in our bar numbers (calendar as of that date)."""
    bars = as_of(bars, case.eval_date)
    sessions = pd.DatetimeIndex(bars.day)
    t = int(bar_index(sessions, case.eval_date))
    x = np.arange(len(sessions), dtype=float)
    log = case.scale == "log"
    lower, upper = (line_at(case.lines[s], sessions, x, log) for s in ("lower", "upper"))
    def growth(line):
        return (np.log(line[t]) - np.log(line[t - 1])) if log else (line[t] - line[t - 1]) / lower[t]
    start = int(bar_index(sessions, case.lines["lower"].start_date))
    low, line = bars.low.to_numpy()[: t + 1], lower[: t + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        near = np.flatnonzero((line > 0) & (np.abs(np.log(low / line)) <= TOUCH))
    near = near[near >= start - 5]
    anchor = int(near[0]) if len(near) else start
    return dict(t=t, lower=lower[t], upper=upper[t], growth=(growth(lower) + growth(upper)) / 2,
                width=np.log(upper[t] / lower[t]), anchor=anchor, lower_line=lower, upper_line=upper)


def our_geometry(bars: pd.DataFrame, t: int, cfg: dict, log: bool) -> dict | None:
    hi, lo, cl, atr = (bars[c].to_numpy(dtype=float) for c in ("high", "low", "close", "atr_14"))
    f = fit_channel(hi[: t + 1], lo[: t + 1], cl[t], atr[t], cfg, log)
    if f is None:
        return None
    growth = f["slope"] if log else f["slope"] / f["lower"]
    return dict(f, growth=growth, width=np.log(f["upper"] / f["lower"]), start=t - f["start_bars_ago"])


def score_case(case: Case, bars: pd.DataFrame, cfg: dict) -> dict:
    """Per-chart comparison for one setting (all inputs cut at the case's evaluation date)."""
    bars = as_of(bars, case.eval_date)
    if case.scale == "none":
        t = int(bar_index(pd.DatetimeIndex(bars.day), case.eval_date))
        fits = {k: g for k, g in ((k, our_geometry(bars, t, cfg, k == "log")) for k in ("linear", "log")) if g and g["valid"]}
        return dict(case=case.case, kind="none", no_channel_ok=not fits)
    u = user_geometry(case, bars)
    ours = our_geometry(bars, u["t"], cfg, case.scale == "log")
    fits = {k: g for k, g in ((k, our_geometry(bars, u["t"], cfg, k == "log")) for k in ("linear", "log")) if g and g["valid"]}
    chosen = choose_scale(fits, cfg)
    ok_scales = {"log", "linear"} if case.symbol in BOTH_SCALES else {case.scale}
    row = dict(case=case.case, kind="channel", confidence=case.confidence, user_scale=case.scale, chosen_scale=chosen,
               scale_ok=chosen in ok_scales, user_growth=u["growth"], user_width=u["width"])
    if ours is None:
        return dict(row, found=False, valid=False, match=False)
    g_err, w_err = abs(ours["growth"] / u["growth"] - 1), abs(ours["width"] / u["width"] - 1)
    return dict(row, found=True, valid=ours["valid"], growth=ours["growth"], width=ours["width"], growth_err=g_err,
                width_err=w_err, level_err=abs(np.log(ours["lower"] / u["lower"])), start_err=abs(ours["start"] - u["anchor"]),
                touches=ours["touches"], match=bool(g_err <= 0.15 and w_err <= 0.20))


def summarise(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    ch, none = df[df.kind == "channel"], df[df.kind == "none"]
    out = dict(charts=len(ch), match=ch.match.mean(), valid=ch.valid.mean(), scale_ok=ch.scale_ok.mean(),
               start_within_5=(ch.start_err <= 5).mean() if "start_err" in ch else np.nan,
               growth_err_median=ch.growth_err.median() if "growth_err" in ch else np.nan,
               width_err_median=ch.width_err.median() if "width_err" in ch else np.nan,
               level_err_median=ch.level_err.median() if "level_err" in ch else np.nan)
    if len(none):
        out["none_ok"] = none.no_channel_ok.mean()
    return out


GEOMETRY_GRID = dict(lookback=[250, 400], min_age=[20, 40], pivot_bars=[3, 5], ignore_last_lows=[0, 3],
                     start_rule=["travel", "touches", "tightest", "latest"], start_min_travel=[1.0, 1.4, 1.8],
                     break_share=[0.0, 0.02, 0.05])
VALIDITY_GRID = dict(min_travel=[1.0, 1.4, 1.8], max_width_atr=[9.0, 12.0, 15.0], min_touches=[0, 3])
SCALE_GRID = [dict(scale_rule="travel")] + [dict(scale_rule="log_bias", log_bias=b) for b in (1.25, 1.5, 2.0, 3.0)]


def grid(spec: dict):
    keys = list(spec)
    for values in itertools.product(*(spec[k] for k in keys)):
        yield dict(zip(keys, values))


def split(cases: list[Case], seed: int = SEED) -> tuple[list[Case], list[Case]]:
    """By stock (old/new channels of one stock stay together): about 2/3 tune, 1/3 score."""
    symbols = sorted({c.symbol for c in cases})
    rng = np.random.default_rng(seed)
    test = set(rng.choice(symbols, size=round(len(symbols) / 3), replace=False))
    return [c for c in cases if c.symbol not in test], [c for c in cases if c.symbol in test]


def load_bars(isin: str) -> pd.DataFrame:
    a = pd.read_parquet(ROOT / f"data/processed/adjusted/day/{isin}.parquet", columns=["date", "high", "low", "close"])
    c = pd.read_parquet(ROOT / f"data/processed/features/core/day/{isin}.parquet", columns=["date", "atr_14"])
    d = research_only(a).merge(research_only(c), on="date", how="left")
    d["day"] = d.date.dt.tz_localize(None).dt.normalize()
    return d.dropna(subset=["high", "low", "close"]).reset_index(drop=True)


def evaluate(cases, bars, cfg) -> list[dict]:
    return [score_case(c, bars[c.isin], cfg) for c in cases]


def tune(train, bars, base: dict) -> tuple[dict, pd.DataFrame]:
    """Geometry (match, then median errors) -> validity (valid rate on channels + none correct) -> scale rule."""
    log = []
    best_g, key_g = None, None
    for g in grid(GEOMETRY_GRID):
        s = summarise(evaluate(train, bars, {**base, **g}))
        key = (s["match"], -(s["growth_err_median"] + s["width_err_median"]))
        log.append(dict(step="geometry", **g, **s))
        if key_g is None or key > key_g:
            best_g, key_g = g, key
    cfg = {**base, **best_g}
    best_v, key_v = None, None
    for v in grid(VALIDITY_GRID):
        s = summarise(evaluate(train, bars, {**cfg, **v}))
        key = (s["valid"] + s.get("none_ok", 0), s["match"], -v["max_width_atr"], v["min_travel"])  # prefer stricter
        log.append(dict(step="validity", **v, **s))
        if key_v is None or key > key_v:
            best_v, key_v = v, key
    cfg = {**cfg, **best_v}
    best_s, key_s = None, None
    for sc in SCALE_GRID:
        s = summarise(evaluate(train, bars, {**cfg, **sc}))
        log.append(dict(step="scale", **sc, **s))
        key = (s["scale_ok"], -sc.get("log_bias", 1.0))                 # the mildest bias that works
        if key_s is None or key > key_s:
            best_s, key_s = sc, key
    return {**cfg, **best_s}, pd.DataFrame(log)


def overlay(case: Case, bars: pd.DataFrame, cfg: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bars = as_of(bars, case.eval_date)
    u = user_geometry(case, bars)
    t = u["t"]
    log = case.scale == "log"
    ours = our_geometry(bars, t, cfg, log)
    lo_i = max(0, (ours["start"] if ours else u["anchor"]) - 40)
    lo_i = min(lo_i, u["anchor"] - 20) if u["anchor"] > 20 else 0
    sl = slice(max(lo_i, 0), t + 1)
    x = np.arange(len(bars))[sl]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.vlines(x, bars.low.to_numpy()[sl], bars.high.to_numpy()[sl], color="0.55", lw=0.8)
    ax.plot(x, bars.close.to_numpy()[sl], color="0.15", lw=0.9, label="close")
    ax.plot(x, u["lower_line"][sl], "g--", lw=1.4, label="your lower")
    ax.plot(x, u["upper_line"][sl], "r--", lw=1.4, label="your upper")
    if ours:
        xs = np.arange(ours["start"], t + 1)
        b = ours["slope"]
        if log:
            lower = np.exp(np.log(ours["lower"]) + b * (xs - t)); upper = lower * ours["upper"] / ours["lower"]
        else:
            lower = ours["lower"] + b * (xs - t); upper = lower + (ours["upper"] - ours["lower"])
        ax.plot(xs, lower, color="tab:blue", lw=1.6, label=f"our lower ({'valid' if ours['valid'] else 'invalid'})")
        ax.plot(xs, upper, color="tab:purple", lw=1.6, label="our upper")
        ax.axvline(ours["start"], color="tab:blue", lw=0.6, ls=":")
    ax.axvline(u["anchor"], color="g", lw=0.6, ls=":")
    if log:
        ax.set_yscale("log")
    ticks = np.linspace(x[0], x[-1], 8).astype(int)
    ax.set_xticks(ticks, [bars.day.iloc[i].strftime("%Y-%m-%d") for i in ticks], rotation=30, fontsize=8)
    r = score_case(case, bars, cfg)
    ax.set_title(f"{case.case} ({case.scale}) at {bars.day.iloc[t].date()} — growth err {r.get('growth_err', np.nan):.0%}, "
                 f"width err {r.get('width_err', np.nan):.0%}, start diff {r.get('start_err', np.nan):.0f} bars, "
                 f"scale chosen {r['chosen_scale']}", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _table(df: pd.DataFrame) -> list[str]:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return out


def draw_saved_overlays(n: int = 10) -> list[Path]:
    """Overlay charts for the held-out charts with the saved [channel_tuned] settings (no re-tuning)."""
    labels = load_labels()
    m = pd.read_parquet(ROOT / "data/processed/securities.parquet")
    sym2isin = {**dict(zip(m["bse_symbol"], m["isin"])), **dict(zip(m["nse_symbol"], m["isin"]))}
    bars = {isin: load_bars(isin) for isin in {sym2isin[s] for s in labels.symbol.unique()}}
    last = min(b.day.iloc[-1] for b in bars.values())
    _, test = split(build_cases(labels, sym2isin, last))
    cfg = settings(CONFIG, "channel_tuned")
    paths = []
    for c in [c for c in test if c.scale != "none"][:n]:
        path = OVERLAYS / f"{c.case}.png"
        overlay(c, bars[c.isin], cfg, path)
        paths.append(path)
    return paths


def main(overlays: bool = False) -> dict:
    labels = load_labels()
    m = pd.read_parquet(ROOT / "data/processed/securities.parquet")
    sym2isin = {**dict(zip(m["bse_symbol"], m["isin"])), **dict(zip(m["nse_symbol"], m["isin"]))}
    bars = {isin: load_bars(isin) for isin in {sym2isin[s] for s in labels.symbol.unique()}}
    last = min(b.day.iloc[-1] for b in bars.values())
    cases = build_cases(labels, sym2isin, last)
    train, test = split(cases)
    base = settings()
    tuned, log = tune(train, bars, base)
    rows = []
    for name, cfg in (("the channel fit as built", base), ("tuned", tuned)):
        for part, cs in (("tune (2/3)", train), ("held out (1/3)", test)):
            rows.append(dict(settings=name, part=part, **summarise(evaluate(cs, bars, cfg))))
    summary = pd.DataFrame(rows)
    per_chart = pd.DataFrame(evaluate(test, bars, tuned))
    changed = {k: v for k, v in tuned.items() if base.get(k) != v}
    lines = ["# the channel tuning — channel finder tuned to the reviewed drawings", "",
             f"Labels: `{LABELS.relative_to(ROOT)}` — {labels.symbol.nunique()} charts, {len(labels)} lines. **Used only for "
             "channel geometry and scale choice** (they lie in the ML study's holdout).",
             f"Scored cases: {sum(c.scale != 'none' for c in cases)} channels + {sum(c.scale == 'none' for c in cases)} 'no channel' "
             f"charts; evaluation date {last.date()} (GCSL/SPORTKING old channels earlier). Split by stock, seed {SEED}: "
             f"{len(train)} cases to tune, {len(test)} held out ({', '.join(sorted({c.symbol for c in test}))}).",
             "Match = growth per bar within 15% and width within 20% of the reviewed channel (on the reviewed scale). Not scored: "
             "midlines, TFCILTD weekly/monthly lines, UNIMECH's linear drawing.", "",
             "## Before vs after", "", *_table(summary), "",
             "## Tuned settings (changes from the channel fit as built)", "", *[f"- `{k}`: {base.get(k)} → **{v}**" for k, v in changed.items()],
             "" if changed else "- none", "",
             "## Held-out charts (tuned settings)", "",
             *_table(per_chart.drop(columns=["kind", "user_growth", "user_width", "growth", "width"], errors="ignore")), "",
             "Grid searched: geometry " + ", ".join(f"{k} {v}" for k, v in GEOMETRY_GRID.items()) + "; validity " +
             ", ".join(f"{k} {v}" for k, v in VALIDITY_GRID.items()) + "; scale rule travel / log bias 1.25–3.", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    log.to_csv(REPORT.with_name("channel_grid_log.csv"), index=False)
    if overlays:
        chosen = [c for c in test if c.scale != "none"][:10]
        for c in chosen:
            overlay(c, bars[c.isin], tuned, OVERLAYS / f"{c.case}.png")
    print("\n".join(lines))
    return dict(tuned=tuned, changed=changed, summary=summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--overlays", action="store_true", help="tune, then draw overlays with the tuned settings")
    p.add_argument("--overlays-only", action="store_true", help="draw overlays with the saved [channel_tuned] settings")
    a = p.parse_args()
    if a.overlays_only:
        print("\n".join(str(x) for x in draw_saved_overlays()))
    else:
        main(a.overlays)
