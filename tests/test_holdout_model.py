import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from src.models import dropone as d, final_model
from src.models.holdout_model import PAIR, fit, training_indices


def sample():
    # Multiple stocks per session exceed the single-factor study real 2,000-row minimum.
    sessions = pd.bdate_range("2011-11-01", "2018-12-31")
    dates = sessions[:-65].repeat(3)
    rng = np.random.default_rng(43)
    features = pd.DataFrame({final_model.BREADTH: np.repeat(rng.integers(15, 90, len(dates)//3), 3)})
    hit = rng.integers(0, 2, len(dates))
    rows = pd.DataFrame(dict(date=dates, label_end=sessions[60:-5].repeat(3),
                             isin=np.tile(["A", "B", "C"], len(dates)//3), episode_first=True))
    labels = pd.DataFrame({PAIR+"__hit": hit, PAIR+"__r": hit * 3. - 1,
                           "other__R3__hit": hit, "other__R3__r": hit * 3. - 3,
                           "next_avg__risk_pct": .02, "R3__reward_pct": .06})
    types = ((final_model.BREADTH,), (), ())
    start = pd.Timestamp("2018-01-01")
    choices, _ = d.sf.choose_pairs(rows, sessions, labels)
    return d.Study(rows, sessions, features, types, labels, choices), start


def test_training_matches_evaluate(tmp_path, monkeypatch):
    study, start = sample()
    # The trend/RS diagnostic and permutation report do not choose the model.
    monkeypatch.setattr(final_model, "permutation_importance", lambda *args: [])
    monkeypatch.setattr(d, "fit_subset", lambda frame, fold, *args: {
        "p": np.zeros(len(fold.test)), "score": np.zeros(len(fold.test)), "counts": {}})
    outer = next(f for f in d.validation.study_folds(study.rows, study.sessions, "walk_forward")
                 if f.start == start)
    np.testing.assert_array_equal(training_indices(study.rows, study.sessions, start), outer.train)
    with threadpool_limits(limits=1):
        final_model.evaluate(study, "walk_forward", str(start.date()), tmp_path)
        artifact = fit(study, start)
    saved = json.loads((tmp_path / "fold.json").read_text())
    for name in ("pair", "scorer", "parameter", "logistic_c", "threshold", "training_rows"):
        assert artifact["choices"][name] == saved[name]
    held = study.factors.iloc[outer.test].assign(planned_rr=3.)
    scores, probability = artifact["model"].predict(held)
    reference = pd.read_parquet(tmp_path / "predictions.parquet")
    np.testing.assert_allclose(scores, reference.score, rtol=0, atol=1e-9)
    np.testing.assert_allclose(probability, reference.p, rtol=0, atol=1e-9)


def test_changed_pair_aborts_before_fit():
    study, start = sample()
    study.labels["other__R3__r"] = 10.
    with pytest.raises(ValueError, match="the single-factor study selected other"):
        fit(study, start)


def test_loader_matches_frozen_study_on_real_stocks(monkeypatch, tmp_path):
    from src.models import holdout_model as hm

    stocks = ["INE003A01024", "INE007A01025", "INE009A01021"]
    path = tmp_path / "study_calendar.parquet"
    calendar = hm.study_calendar(path)
    original = pd.read_parquet
    files = {hm.ML / (name+".parquet") for name in ("candidates", "labels", "factors")}
    def read(path, **kwargs):
        if Path(path).resolve() in files:
            kwargs["filters"] = [*kwargs.get("filters", []), ("isin", "in", stocks)]
        return original(path, **kwargs)
    monkeypatch.setattr(pd, "read_parquet", read)
    monkeypatch.setattr(hm, "study_calendar", lambda: calendar)
    study = hm.load_training()
    rows, sessions, features, labels, _, types = d.mv.load_study()
    pd.testing.assert_index_equal(study.sessions, sessions, check_names=False)
    for name in ("date", "episode_first", "label_end"):
        pd.testing.assert_series_equal(study.rows[name], rows[name])
    assert len(rows) > 2000 and types == study.types
    pd.testing.assert_frame_equal(study.factors, features, check_exact=True)
    pd.testing.assert_frame_equal(study.labels[labels.columns], labels, check_exact=True)


def test_sample_publication_includes_model_and_input_hashes(monkeypatch):
    from tempfile import TemporaryDirectory

    from src.models import holdout_model as hm

    study, start = sample()
    with TemporaryDirectory(dir=hm.ROOT) as temp:
        root = Path(temp)
        monkeypatch.setattr(hm, "MODEL", root / "model")
        monkeypatch.setattr(hm, "FREEZE", root / "sample.md")
        monkeypatch.setattr(hm, "load_training", lambda: study)
        monkeypatch.setattr(hm, "fit", lambda study: fit(study, start))
        # Exercise publication with a bounded calendar even on fresh checkouts.
        path = root / "sessions.parquet"
        pd.DataFrame({"date": study.sessions}).to_parquet(path)
        monkeypatch.setattr(hm, "CALENDAR", path)
        hm.main()
        choices = json.loads((hm.MODEL / "choices.json").read_text())
        manifest = hm.FREEZE.read_text()
        hashes = dict(hm.HASH_ROW.findall(manifest))
        for path in (hm.MODEL / "model.joblib", hm.MODEL / "choices.json", hm.CALENDAR,
                     hm.ROOT / "src/models/holdout_model.py", hm.ROOT / "src/backtest/ml_holdout.py"):
            assert hashes[str(path.relative_to(hm.ROOT))] == hm.digest(path)
        assert all(f"`{col}`" in manifest for col in choices["factors"])
