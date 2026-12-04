from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.features import channel_tuning as ct

SESSIONS = pd.bdate_range("2026-01-01", periods=100)


def row(**kw):
    base = dict(symbol="X", scale="log", line="lower", start_date="2026-01-01", start_price=100.0,
                end_date="2026-03-01", end_price=200.0, verdict="", confidence="confident", notes="")
    return SimpleNamespace(**{**base, **kw})


def test_bar_index_snaps_past_dates_and_extends_future_ones_by_weekdays():
    assert ct.bar_index(SESSIONS, "2026-01-03") in (1.0, 2.0)          # Saturday -> nearest session
    last = SESSIONS[-1]
    assert ct.bar_index(SESSIONS, last + pd.Timedelta(days=7)) == len(SESSIONS) - 1 + 5


def test_line_passes_through_both_endpoints_in_its_scale():
    x = np.arange(len(SESSIONS), dtype=float)
    r = row(start_date=str(SESSIONS[10].date()), end_date=str(SESSIONS[60].date()))
    log_line = ct.line_at(r, SESSIONS, x, log=True)
    assert log_line[10] == pytest.approx(100) and log_line[60] == pytest.approx(200)
    assert log_line[35] == pytest.approx(100 * np.sqrt(2))              # geometric midpoint on a log line
    lin = ct.line_at(r, SESSIONS, x, log=False)
    assert lin[35] == pytest.approx(150)


def test_cases_group_lines_and_skip_unscored_ones():
    labels = pd.DataFrame([
        vars(row(symbol="A", line="lower")), vars(row(symbol="A", line="upper")), vars(row(symbol="A", line="mid")),
        vars(row(symbol="B", line="old_lower")), vars(row(symbol="B", line="old_upper")),
        vars(row(symbol="B", line="new_lower")), vars(row(symbol="B", line="new_upper")),
        vars(row(symbol="T", line="daily_lower")), vars(row(symbol="T", line="daily_upper")),
        vars(row(symbol="T", line="weekly_lower")), vars(row(symbol="T", line="weekly_upper")),
        vars(row(symbol="UNIMECH", scale="linear", line="lower")), vars(row(symbol="UNIMECH", scale="linear", line="upper")),
        vars(row(symbol="UNIMECH", line="lower")), vars(row(symbol="UNIMECH", line="upper")),
        vars(row(symbol="N", scale="none", line="", start_date="", end_date="", confidence="none")),
    ])
    s2i = {s: s for s in labels.symbol}
    cases = {c.case: c for c in ct.build_cases(labels, s2i, pd.Timestamp("2026-11-23"))}
    assert set(cases) == {"A", "B_old", "B_new", "T", "UNIMECH", "N"}
    assert cases["UNIMECH"].scale == "log"                              # log scale preferred for this reference channel
    assert cases["N"].scale == "none"


def test_split_is_by_stock_and_fixed():
    cases = [ct.Case(f"{s}{k}", s, s, "log", None) for s in "ABCDEFGHIJKL" for k in ("", "_old")]
    tr, te = ct.split(cases); tr2, te2 = ct.split(cases)
    assert [c.case for c in te] == [c.case for c in te2]
    assert not ({c.symbol for c in tr} & {c.symbol for c in te})
    assert len({c.symbol for c in te}) == 4


def test_a_planted_channel_is_recovered():
    n = 220
    x = np.arange(n)
    mid = np.log(100) + 0.004 * x + 0.03 * np.sin(2 * np.pi * x / 25)
    bars = pd.DataFrame({"day": pd.bdate_range("2025-06-02", periods=n), "high": np.exp(mid + 0.01),
                         "low": np.exp(mid - 0.01), "close": np.exp(mid), "atr_14": 3.0})
    lower = np.exp(np.log(100) + 0.004 * x - 0.04); upper = np.exp(np.log(100) + 0.004 * x + 0.04)
    d = bars.day
    case = ct.Case("P", "P", "P", "log", d.iloc[-1], lines={
        "lower": row(start_date=str(d.iloc[20].date()), start_price=lower[20], end_date=str(d.iloc[200].date()), end_price=lower[200]),
        "upper": row(line="upper", start_date=str(d.iloc[20].date()), start_price=upper[20], end_date=str(d.iloc[200].date()), end_price=upper[200])})
    r = ct.score_case(case, bars, {**ct.settings(), "max_width_atr": 50.0})
    assert r["match"] and r["growth_err"] < 0.05 and r["width_err"] < 0.2
