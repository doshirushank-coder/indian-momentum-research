import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.models import multivariate as multi
from src.models import validation


def test_tree_learns_interaction_and_noise_has_negligible_importance():
    rng = np.random.default_rng(330)
    x = pd.DataFrame(rng.normal(size=(20000, 3)), columns=["a", "b", "noise"])
    y = ((x.a > 0) ^ (x.b > .5)).astype(int)
    y ^= (rng.random(len(x)) < .05).astype(int)
    x["industry"] = np.where(x.a > .8, "one", np.where(x.a < -.8, "two", "three"))
    pipe, _, _, _ = multi.specification("lightgbm", multi.factor_types(x))
    tr, te = slice(None, 14000), slice(14000, None)
    pipe.fit(x.iloc[tr], y.iloc[tr])
    assert roc_auc_score(y.iloc[te], pipe.predict_proba(x.iloc[te])[:, 1]) > .90
    importance = pd.DataFrame(multi.permutation_drops(
        pipe, x.iloc[te], y.iloc[te].to_numpy(), 2*y.iloc[te].to_numpy()-1)).set_index("factor")
    assert importance.loc["a", "auc_drop"] > .1
    assert importance.loc["b", "auc_drop"] > .2
    assert abs(importance.loc["noise", "auc_drop"]) < .015


@pytest.mark.parametrize("method", ["blocked", "walk_forward"])
def test_nested_fits_never_see_outer_test_rows(method, monkeypatch, tmp_path):
    sessions = pd.bdate_range("2012-01-02", "2025-10-01")
    loc = np.arange(0, len(sessions)-60, 3)
    rng = np.random.default_rng(12)
    data = pd.DataFrame(dict(date=sessions[loc], label_end=sessions[loc+60],
                             x=rng.normal(size=len(loc)), hit=rng.integers(0, 2, len(loc)),
                             r=rng.normal(size=len(loc))), index=loc+9000)
    actual = []
    original_fit = multi.FactorEncoder.fit

    def observe(self, X, y=None):
        actual.append(X.index.copy())
        return original_fit(self, X, y)

    monkeypatch.setattr(multi.FactorEncoder, "fit", observe)
    # Force the sampling branch on synthetic data. Record the actual input
    # to every inner encoder, sampled refit and final all-training-row refit.
    monkeypatch.setattr(multi, "TUNING_LIMIT", 300)
    fold = next(iter(validation.study_folds(data, sessions, method)))
    trace = []
    oos, audit = multi.nested_fit(data, sessions, method, "logistic", (("x",), (), ()),
                                  "hit", fold, trace)
    assert len(actual) == len(trace) == sum(audit["counts"].values())
    sampled = data.index[np.sort(np.random.default_rng(multi.SEED).choice(
        fold.train, multi.TUNING_LIMIT, replace=False))]
    for (kind, ids), fitted_ids in zip(trace, actual):
        assert ids.equals(fitted_ids)
        assert ids.isin(data.index[fold.train]).all()
        assert not ids.isin(data.index[fold.test]).any()
        if kind == "inner":
            assert ids.isin(sampled).all() and len(ids) < len(sampled)
    assert any(kind == "inner" for kind, _ in trace)
    outer = [ids for kind, ids in trace if kind == "outer"]
    assert outer[0].equals(sampled) and outer[1].equals(data.index[fold.train])
    assert set(oos.row) == set(fold.test)


def test_encoder_learns_training_medians_and_rare_levels():
    train = pd.DataFrame({"value": [1., 0., 2., np.nan], "flag": [True, False, True, False],
                          "industry": ["A", "A", "B", "C"]})
    enc = multi.FactorEncoder(multi.factor_types(train), min_frequency=2).fit(train)
    assert enc.medians_["value"] == 1.
    test = train.iloc[[0, 1]].copy()
    test["value"] = [np.nan, 1000.]
    test["industry"] = ["B", "C"]
    a = enc.transform(test)
    assert a[0, enc.groups_["value"]].tolist() == [0., 1.]
    np.testing.assert_array_equal(a[:, enc.groups_["flag"]].ravel(), [1., 0.])
    np.testing.assert_array_equal(a[0, enc.groups_["industry"]], a[1, enc.groups_["industry"]])


def test_vif_and_regression_reference_means():
    rng = np.random.default_rng(20)
    x, z = rng.normal(size=(2, 200))
    vif = multi.vif_from_gram(multi.numeric_gram(np.column_stack([x, x, z, np.ones_like(z)])))
    assert np.isinf(vif[:2]).all() and 1 <= vif[2] < 1.1 and np.isnan(vif[3])
    dates = pd.date_range("2015-01-01", periods=50)
    oos = pd.DataFrame(dict(method="blocked", row=np.arange(50), date=dates, fold=dates[0], actual=x[:50]+1,
                            prediction=x[:50]+.8, train_mean=-1., episode_first=True))
    oos = oos.astype({"actual": "float32", "prediction": "float32"})
    rows = multi.regression_tables(oos, pd.DataFrame(dict(fold=[dates[0]], n_predictors=[1])))
    np.testing.assert_allclose(rows.adjusted_r2,
                               1 - (np.sum((oos.actual.astype(float)-oos.prediction)**2) /
                                    np.sum((oos.actual.astype(float)-oos.actual.astype(float).mean())**2))*49/48,
                               rtol=1e-12)
    assert (rows.adjusted_r2_train_mean > rows.adjusted_r2).all()
    np.testing.assert_allclose(rows.adjusted_r2_train_mean,
                               1 - (50*.2**2/np.sum((x[:50]+2)**2))*49/48)


def test_resume_and_report_only_use_completed_checkpoints(tmp_path, monkeypatch):
    from argparse import Namespace
    import json

    rng = np.random.default_rng(33)
    sessions = pd.bdate_range("2012-01-02", "2025-10-01")
    loc = np.arange(0, len(sessions)-60, 2)
    rows = pd.DataFrame(dict(date=sessions[loc], label_end=sessions[loc+60],
                             episode_first=loc % 6 == 0, hit=rng.integers(0, 2, len(loc)),
                             r=rng.normal(size=len(loc))))
    factors = pd.DataFrame(dict(x=rng.normal(size=len(loc))))
    fold = next(iter(validation.study_folds(rows, sessions, "blocked")))
    cohorts = {("blocked", name, fold.start): (rows.assign(forward_20=rows.r, forward_60=rows.r),
                                               fold, name) for name in multi.MODELS}
    study = multi.Study(sessions, factors, rows, multi.factor_types(factors), cohorts, fold.start)
    monkeypatch.setattr(multi, "prepare_study", lambda sample: study)
    monkeypatch.setattr(multi, "DATA", tmp_path)
    for name in ("factors", "labels", "candidates"):
        (tmp_path / (name + ".parquet")).touch()
    root = tmp_path / "multivariate_smoke"
    monkeypatch.setattr(multi, "REPORTS", tmp_path / "results")
    args = Namespace(method="blocked", folds=1, sample=.1, workers=1, report_only=False,
                     output_dir=root)
    multi.ensure_manifest(root, args.sample)
    multi.finish_fold(study, root, ("blocked", "logistic", fold.start))
    original = multi.nested_fit
    refitted = []

    def count(*args, **kwargs):
        refitted.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(multi, "nested_fit", count)
    multi.run(args)
    assert refitted == ["lightgbm", "forward_20", "forward_60"]
    refitted.clear()
    multi.run(args)
    assert not refitted
    fit_files = list(root.glob("*/*/*/fit.json"))
    assert len(fit_files) == 4
    assert all(json.loads(p.read_text())["refits"] == 1 for p in fit_files)
    output = root / "multivariate_models.md"
    before = output.read_text()
    output.unlink()
    args.report_only = True
    monkeypatch.setattr(multi, "prepare_study", lambda _: pytest.fail("report-only loaded inputs"))
    multi.run(args)
    assert output.read_text() == before
    registry = (multi.REPORTS / "configurations.md").read_text()
    assert registry.count("## the multivariate study models · smoke run") == 1
    total = sum(json.loads(p.read_text())[key] for p in fit_files
                for key in ("inner_fits", "refits", "interpretation_fits"))
    assert f"**{total} fits**" in registry


def test_clustered_logit_drops_collinear_numeric_and_uses_episode_groups():
    import statsmodels.api as sm

    rng = np.random.default_rng(15)
    x = rng.normal(size=1500)
    train = pd.DataFrame(dict(x=x, duplicate=x, z=rng.normal(size=len(x))))
    episodes = np.repeat(np.arange(300), 5)
    y = rng.binomial(1, 1 / (1 + np.exp(-x - rng.normal(size=300)[episodes])))
    enc = multi.FactorEncoder(multi.factor_types(train)).fit(train)
    vifs, coef = multi.interpret(enc, train.assign(hit=y), pd.Series(episodes))
    assert np.isinf(vifs.set_index("factor").loc[["x", "duplicate"], "vif"]).all()
    assert vifs.removed_for_vif.sum() == 1
    used = coef.dropna(subset="coefficient")
    values = pd.DataFrame(enc.transform(train), columns=enc.names_).assign(intercept=1.)
    expected = sm.Logit(y, values[used.factor]).fit(disp=False, cov_type="cluster",
                                                    cov_kwds={"groups": episodes})
    np.testing.assert_allclose(used.cluster_se, expected.bse, rtol=1e-5)
    assert used.clusters.eq(300).all()
