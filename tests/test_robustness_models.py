"""Small, deterministic the robustness study studies. No production data or full model fits."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models import robustness_models as t


PAIR = "next_avg__R3"
CHOICE = dict(pair=PAIR, scorer="direct_R", parameter=1000., logistic_c=.01, threshold=70)


@pytest.fixture
def study():
    calendar = pd.bdate_range(t.BLOCKS[0], t.ML_STUDY_CUTOFF)
    signal = np.arange(0, len(calendar) - 60, 9)
    end = signal + 60
    # Suspensions can extend a label window past the ordinary embargo.
    for boundary in [*t.BLOCKS[1:], pd.Timestamp(2017, 1, 1), pd.Timestamp(2020, 1, 1)]:
        cut = calendar.searchsorted(boundary)
        end[np.searchsorted(signal, cut - 70) - 1] = cut + 2
        end[np.searchsorted(signal, cut) - 1] = cut + 83
    rng = np.random.default_rng(45)
    n = len(signal)
    strength = rng.normal(size=n)
    size = rng.choice(["small", "mid", "large"], n)
    features = pd.DataFrame({"extension_atr": strength, "size_group": size,
                             "rider_name": "ema_50", t.BREADTH: np.tile([30., 60.], n)[:n]})
    types = t.d.mv.factor_types(features)
    rows = pd.DataFrame(dict(isin="stock", date=calendar[signal], label_end=calendar[end],
                             episode_first=True))
    hit = strength + 0.4 * (size == "small") > 0
    labels = pd.DataFrame({PAIR + "__hit": hit, PAIR + "__r": features[t.BREADTH] / 30 + hit,
                           "next_avg__risk_pct": 2., "R3__reward_pct": 5.})
    choices = {t.period(run): (PAIR, None, None) for run in t.RUNS}
    return t.d.Study(rows, calendar, t.d.mv.prepare_values(features, types), types, labels, choices)


@pytest.mark.parametrize("run", t.FITS)
def test_purged_periods(study, run):
    train, test = t.split(study, run)
    if run.startswith("block"):
        idx = int(run[5:]) - 1
        start = t.BLOCKS[idx]
        stop = (list(t.BLOCKS[1:]) + [pd.Timestamp(t.ML_STUDY_CUTOFF) + pd.Timedelta(days=1)])[idx]
    elif run == t.ONCE[0]:
        start, stop = pd.Timestamp("2017-01-01"), pd.Timestamp(t.ML_STUDY_CUTOFF) + pd.Timedelta(days=1)
    else:
        start, stop = t.BLOCKS[0], pd.Timestamp("2020-01-01")
    rows, calendar = study.rows, study.sessions
    left, right = calendar.searchsorted([start, stop])
    signal = calendar.get_indexer(rows.date)
    ends = calendar.get_indexer(rows.label_end)
    inside = (signal >= left) & (signal < right)
    before = (left - signal > 60) & (ends < left)
    after = (signal - right >= 60) & (signal > ends[inside].max())
    assert set(test.index) == set(rows.index[inside])
    assert set(train.index) == set(rows.index[before | after])
    assert train.label_end.max() <= pd.Timestamp(t.ML_STUDY_CUTOFF)


def test_direction_uses_standardized_training_effect_and_names():
    rng = np.random.default_rng(7)
    n = 900
    positive, negative, latent = rng.normal(size=(3, n))
    missing = latent > .25
    category = rng.choice(["large", "small"], n)
    train = pd.DataFrame({"extension_atr": positive * 100, "support_distance_atr": negative / 10,
                          "atr_pct": np.where(missing, np.nan, rng.normal(size=n)),
                          "size_group": category})
    train["hit"] = (2 * positive - negative + missing + (category == "small") + rng.normal(size=n)) > 0
    train["r"] = train.hit.astype(float)
    types = (("extension_atr", "support_distance_atr", "atr_pct"), (), ("size_group",))
    model = t.fixed_refit.fit_fixed(train, types, CHOICE)
    ranked = t.directions(model, train).set_index("factor")
    assert ranked.at["extension_atr", "direction"] == "higher = better"
    assert ranked.at["support_distance_atr", "direction"] == "higher = worse"
    assert ranked.at["atr_pct", "direction"] == "missing = better"
    assert ranked.at["size_group", "direction"] == "small = better vs reference"
    assert ranked.at["atr_pct", "component"] == "atr_pct__missing"
    x = model.logistic["encode"].transform(train)
    standardized = model.logistic["model"].coef_[0] * x.std(axis=0, dtype=np.float64)
    for row in ranked.itertuples():
        i = model.logistic["encode"].names_.index(row.component)
        assert row.coefficient == pytest.approx(standardized[i])
    assert ranked.coefficient.abs().is_monotonic_decreasing


def test_best_range_disjoint_inclusive_and_flat():
    assert t.best_range([0, 1, 2, 3, 4], [0, 2, 3, 1, 2], "numeric", "ATR") == "1–2 ATR, 4 ATR"
    assert t.best_range([1, 2, 3], [.4, .4, .4], "numeric", "%") == "1–3%"
    assert t.best_range([0, 1], [.1, .8], "binary", "") == "yes"
    assert t.best_range(["large", "mid", "small"], [.8, .1, .7], "category", "") == "large, small"


def test_cli_artifacts_and_training_only_threshold(study, monkeypatch, tmp_path):
    monkeypatch.setattr(t, "ROOT", tmp_path)
    monkeypatch.setattr(t.fixed_refit, "load_walk_forward", lambda choices: study)
    groups = {"trend": ["extension_atr"], "market": [t.BREADTH], "stock": ["size_group", "rider_name"]}
    monkeypatch.setattr(t.d, "GROUPS", groups)
    ml = tmp_path / "data/processed/ml"
    frozen = ml / "holdout_model/choices.json"
    frozen.parent.mkdir(parents=True)
    frozen.write_text(json.dumps(CHOICE))
    year = ml / "final_folds/walk_forward/2017-01-01"
    year.mkdir(parents=True)
    year.joinpath("fold.json").write_text(json.dumps(dict(CHOICE, scorer="hit_probability", parameter=.1)))
    run = t.ONCE[0]
    train, held = t.split(study, run)
    original = t.final_model.choose_threshold
    calls = []

    def threshold(rows):
        pd.testing.assert_index_equal(rows.index, train.index)
        calls.append(original(rows))
        return calls[-1]

    monkeypatch.setattr(t.final_model, "choose_threshold", threshold)
    monkeypatch.chdir(tmp_path.parent)
    t.main(["fit", "--run", run])
    output = ml / "robustness" / run
    meta = json.loads((output / "fold.json").read_text())
    preds = pd.read_parquet(output / "predictions.parquet")
    assert calls == [40] and meta["threshold"] == 40
    for key in ("pair", "scorer", "parameter", "logistic_c"):
        assert meta[key] == CHOICE[key]
    assert meta["training_rows"] == len(train) and meta["held_rows"] == len(held)
    assert meta["train_dates"] == [t.date_span(train)] and meta["test_dates"] == t.date_span(held)
    assert preds.columns.tolist() == t.PRED_COLUMNS and preds.date.dt.tz is None
    assert preds.fold.unique().tolist() == ["2017-01-01"]
    pd.testing.assert_frame_equal(preds[["isin", "date"]], held[["isin", "date"]].reset_index(drop=True))
    scores, probability = joblib.load(output / "model.joblib").predict(held)
    np.testing.assert_allclose(preds.score, scores)
    np.testing.assert_allclose(preds.p, probability)
    fitted = []
    original_fit = t.fixed_refit.fit_fixed

    def refit(rows, types, choice):
        fitted.append(choice)
        return original_fit(rows, types, choice)

    monkeypatch.setattr(t.fixed_refit, "fit_fixed", refit)
    for name in (run, "wf2017"):
        t.main(["factors", "--run", name])
        folder = ml / "robustness/factors" / name
        for artifact in ("importance", "direction", "best_range"):
            frame = pd.read_parquet(folder / f"{artifact}.parquet")
            records = json.loads((folder / f"{artifact}.json").read_text())
            assert len(records) == len(frame) > 0 and set(records[0]) == set(frame)
        importance = pd.read_parquet(folder / "importance.parquet")
        assert importance.columns.tolist() == ["group", "top20_mean_R_drop", "hit_auc_drop"]
        assert set(importance.group) == set(groups)
        curves = pd.read_parquet(folder / "best_range.parquet")
        assert set(curves.kind) == {"numeric", "category"}
        assert (curves.num_leaves == 7).all()
        assert curves.best_range.str.len().gt(0).all()
        assert curves.training_sample.eq(len(train)).all()
    assert len(fitted) == 1 and fitted[0]["scorer"] == "hit_probability"
    assert calls == [40]
    monkeypatch.setattr(t, "RUNS", (run, "wf2017"))
    t.main(["summary"])
    report = (tmp_path / "results/ml/robustness_factors.md").read_text()
    assert report.splitlines()[2] == f"| Factor | {run} | wf2017 |"
    assert "Extension above the 50-day simple moving average" in report
    assert "## Drop in top-quintile mean R" in report and "## Drop in hit AUC" in report
