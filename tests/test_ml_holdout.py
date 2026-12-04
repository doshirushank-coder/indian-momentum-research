import subprocess

import joblib
import numpy as np
import pandas as pd
import pytest

from src.backtest import ml_holdout as h


def test_fresh_inputs_and_scores_match_2024(tmp_path):
    # These stocks have signals during the interval and observable next opens
    # within it. No stored outcomes or precomputed factors enter the builder.
    start, end = map(h.p.local_day, ["2024-02-01", "2024-02-06"])
    stocks = ["INE007A01025", "INE009A01021", "INE00F201020"]
    rows, factors, levels = h.build(start, end, 1, tmp_path, stocks)
    for fresh, path, columns in [
        (rows, h.cand_mod.OUTPUT, None), (factors, h.factor_mod.OUTPUT, None),
        (levels.drop(columns="valid"), h.inp.label_mod.OUTPUT, [*h.KEY, h.inp.RISK, h.inp.REWARD])
    ]:
        original = h.inp.study_rows(path, start, end, stocks, columns)
        pd.testing.assert_frame_equal(fresh.sort_values(h.KEY).reset_index(drop=True),
                                      original.sort_values(h.KEY).reset_index(drop=True), check_exact=True)
    artifact = joblib.load(h.p.DATA / "ml/wf_models/2024/model.joblib")
    fresh = h.score(rows, factors, levels, artifact)
    reference = h.p.predictions(start, end)
    reference = reference.loc[reference["isin"].isin(stocks)]
    joined = reference.merge(fresh, on=h.KEY, validate="1:1", suffixes=("_t35", ""))
    assert len(joined) == len(reference) > 0
    np.testing.assert_allclose(joined.score, joined.score_t35, rtol=0, atol=1e-9)


def test_last_close_has_signal_before_next_open():
    date = h.p.local_day("2024-02-02")
    isin = "INE003A01024"
    rows, _ = h.candidates(date, date, 1, [isin])
    assert list(rows["isin"]) == [isin]
    assert rows.entry_open.isna().all() and rows.entry_date.isna().all()
    cols = [c for c in rows if c not in ("entry_date", "entry_open")]
    historical = h.inp.study_rows(h.cand_mod.OUTPUT, date, date, [isin], cols)
    pd.testing.assert_frame_equal(rows[cols], historical, check_exact=True)


def test_single_gate_replaces_yearly_thresholds():
    start, end = map(h.p.local_day, ["2024-02-01", "2024-02-02"])
    dates = h.calendar(start, end)
    scores = h.p.predictions(start, end)
    scores = scores.loc[scores["isin"].eq("INE003A01024")].copy()
    scores[h.hm.final_model.BREADTH] = [39., 40.]
    # Market votes are ancillary to this gate. Restrict the vote population
    # to the observed signal stock while exercising the real prepare and Plan.
    original = h.read_days
    def limited(path, columns, first, last, extra=()):
        if path.name == "universe.parquet":
            extra = [*extra, ("isin", "==", "INE003A01024")]
        return original(path, columns, first, last, extra)
    from unittest.mock import patch
    with patch.object(h, "read_days", limited):
        _, plans = h.gate_prepare(dates, scores, set(), 40)
    assert [plans[d][0].allows("breadth") for d in dates] == [False, True]


def test_uncommitted_freeze_fails_before_loading_model(tmp_path, monkeypatch):
    freeze = tmp_path / "frozen_holdout.md"
    with pytest.raises(ValueError, match="committed"):
        h.check_freeze(tmp_path, tmp_path, freeze)
    freeze.write_text("draft")
    # Simulate an indexed-only file missing from HEAD, then a modified file.
    for failure in ("cat-file", "diff"):
        def status(args, **kwargs):
            return subprocess.CompletedProcess(args, int(args[1] == failure))
        monkeypatch.setattr(h.subprocess, "run", status)
        with pytest.raises(ValueError, match="committed"):
            h.check_freeze(tmp_path, tmp_path, freeze)
    monkeypatch.setattr(h.subprocess, "run", lambda args, **kwargs: subprocess.CompletedProcess(args, 0))
    (tmp_path / "model.joblib").write_bytes(b"different model")
    with pytest.raises(ValueError, match="hash mismatch"):
        h.check_freeze(tmp_path, tmp_path, freeze)
