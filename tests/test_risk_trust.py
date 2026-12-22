"""Synthetic-fixture tests for app/risk/trust.py (no raw or processed data required)."""
import json
import re

import numpy as np
import pytest

import app.risk.trust as trust
from app.risk.trust import (
    FeatureSupportDetector,
    InsufficientDataError,
    PlattCalibrator,
    SplitConformalInterval,
    SplitConformalSets,
    TrustLayer,
    _train_rate_full,
    build_report,
    calibration_report,
    default_report_path,
    fit_platt,
    fit_split_conformal_interval,
    fit_split_conformal_sets,
    make_synthetic_fixture,
    prior_shift,
    reliability_bins,
    split_validation_days,
    synthetic_selftest,
)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def test_prior_shift_matches_evaluate_formula():
    p = np.array([0.0001, 0.001, 0.01, 0.5, 0.9])
    rate = 0.0003
    odds = p / (1.0 - p) * 30 * rate / (1.0 - rate)
    expected = odds / (1.0 + odds)
    got = prior_shift(p, rate)
    np.testing.assert_allclose(got, expected)
    assert np.all((got > 0) & (got < 1))
    # Rare-event 1:30 sampled probabilities must shrink toward the true base rate.
    assert np.all(got < p)
    with pytest.raises(ValueError):
        prior_shift(p, 0.0)
    with pytest.raises(ValueError):
        prior_shift(p, 1.0)


def test_platt_calibration_improves_miscalibrated_scores():
    rng = np.random.default_rng(3)
    x = rng.normal(size=8000)
    true_logit = -1.0 + 1.2 * x
    y = rng.binomial(1, _sigmoid(true_logit))
    raw_p = _sigmoid(0.55 * true_logit + 0.9)

    cal = fit_platt(raw_p[:4000], y[:4000])
    assert isinstance(cal, PlattCalibrator)
    assert cal.n_fit == 4000
    assert cal.n_fit_positives == int(y[:4000].sum())
    assert cal.slope > 0

    p_test = cal.predict(raw_p[4000:])
    before = calibration_report(y[4000:], raw_p[4000:], n_bins=8, baseline_rate=0.5)
    after = calibration_report(y[4000:], p_test, n_bins=8, baseline_rate=0.5)
    assert after["brier"] < before["brier"]
    assert after["ece"] < before["ece"]
    assert after["brier_skill"] > 0
    np.testing.assert_allclose(
        after["no_skill_brier"], float(np.mean((0.5 - y[4000:]) ** 2))
    )
    assert sum(b["n"] for b in after["bins"]) == len(y[4000:])
    assert sum(b["positives"] for b in after["bins"]) == int(y[4000:].sum())
    # to_dict is JSON-serialisable
    json.dumps(cal.to_dict())


def test_platt_requires_both_classes_and_matching_lengths():
    with pytest.raises(InsufficientDataError):
        fit_platt([0.1, 0.2, 0.3], [0, 0, 0])
    with pytest.raises(InsufficientDataError):
        fit_platt([0.1, 0.2, 0.3], [1, 1, 1])
    with pytest.raises(ValueError):
        fit_platt([0.1, 0.2], [0, 1, 1])


def test_reliability_bins_handles_ties_and_counts():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.1, 0.1, 0.1, 0.9, 0.9])
    rows = reliability_bins(y, p, n_bins=2)
    assert len(rows) == 2
    assert sum(r["n"] for r in rows) == 6
    assert sum(r["positives"] for r in rows) == 3
    assert rows[0]["predicted"] <= rows[1]["predicted"]
    rep = calibration_report(y, p, n_bins=2)
    assert 0 <= rep["ece"] <= 1
    assert rep["brier"] >= 0
    assert rep["no_skill_brier_test_rate"] == pytest.approx(float(np.mean((y.mean() - y) ** 2)))
    with pytest.raises(ValueError):
        calibration_report(y, p - 0.2)


def test_split_conformal_sets_coverage_and_shortfall():
    rng = np.random.default_rng(11)
    n_cal, n_test = 3000, 6000
    p_true = _sigmoid(rng.normal(-1.5, 1.0, size=n_cal + n_test))
    p_hat = np.clip(p_true + rng.normal(0, 0.08, size=p_true.size), 0.001, 0.999)
    y = rng.binomial(1, p_true)
    p_cal, y_cal = p_hat[:n_cal], y[:n_cal]
    p_test, y_test = p_hat[n_cal:], y[n_cal:]

    sets = fit_split_conformal_sets(p_cal, y_cal, alpha=0.1)
    assert isinstance(sets, SplitConformalSets)
    assert sets.target_coverage == pytest.approx(0.9)
    assert 0 <= sets.qhat <= 1
    rep = sets.evaluate(y_test, p_test)
    assert rep["target_coverage"] == pytest.approx(0.9)
    assert rep["n"] == n_test
    assert rep["coverage"] >= 0.85
    assert rep["coverage"] <= 1.0
    assert rep["coverage_shortfall"] == pytest.approx(max(0.0, 0.9 - rep["coverage"]))
    assert rep["meets_target"] == (rep["coverage"] >= 0.9 - 1e-12)
    assert rep["mean_set_size"] > 0
    for key in ("fire_class_inclusion", "nonfire_class_inclusion", "empty_rate", "both_classes_rate"):
        assert key in rep
    json.dumps(sets.to_dict())

    # Deliberately shifted test set: all positives scored mid-range, qhat small -> honest shortfall.
    cal_shift = fit_split_conformal_sets(
        np.array([0.01] * 99 + [0.9]), np.array([0] * 99 + [1]), alpha=0.1
    )
    bad = cal_shift.evaluate(np.ones(20, dtype=int), np.full(20, 0.5))
    assert bad["coverage"] == 0.0
    assert bad["coverage_shortfall"] == pytest.approx(0.9)
    assert bad["meets_target"] is False
    assert bad["fire_class_inclusion"] == 0.0


def test_split_conformal_interval_bounds_and_shortfall():
    rng = np.random.default_rng(17)
    n_cal, n_test = 2500, 5000
    p_true = _sigmoid(rng.normal(-1.0, 1.0, size=n_cal + n_test))
    p_hat = np.clip(p_true + rng.normal(0, 0.1, size=p_true.size), 0.001, 0.999)
    y = rng.binomial(1, p_true)
    interval = fit_split_conformal_interval(p_hat[:n_cal], y[:n_cal], alpha=0.1)
    assert isinstance(interval, SplitConformalInterval)
    low, high = interval.predict(p_hat[n_cal:])
    assert np.all((low >= 0) & (high <= 1) & (low <= high))
    rep = interval.evaluate(y[n_cal:], p_hat[n_cal:])
    assert rep["coverage"] >= 0.85
    assert rep["mean_width"] > 0
    assert rep["target_coverage"] == pytest.approx(0.9)

    short = fit_split_conformal_interval(np.full(100, 0.01), np.zeros(100, dtype=int), alpha=0.1)
    bad = short.evaluate(np.array([1]), np.array([0.5]))
    assert bad["coverage"] == 0.0
    assert bad["coverage_shortfall"] == pytest.approx(0.9)
    json.dumps(interval.to_dict())


def test_feature_support_detector_flags_far_points():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(600, 3))
    det = FeatureSupportDetector.fit(X, quantile=0.99)
    dist = det.distance(X)
    assert dist.shape == (600,)
    assert np.isfinite(dist).all()
    assert det.is_ood(X).mean() <= 0.02
    far = np.array([[10.0, 10.0, 10.0], [0.0, 0.0, 0.0]])
    flags = det.is_ood(far)
    assert bool(flags[0]) is True
    assert bool(flags[1]) is False
    # NaN features are filled with the reference centre, never propagated as NaN distance.
    with_nan = np.array([[np.nan, np.nan, np.nan]])
    assert np.isfinite(det.distance(with_nan)).all()
    d = det.to_dict()
    assert d["n_features"] == 3 and len(d["centre"]) == 3 and len(d["scale"]) == 3
    json.dumps(d)
    with pytest.raises(ValueError):
        det.distance(np.zeros((2, 5)))
    with pytest.raises(InsufficientDataError):
        FeatureSupportDetector.fit(np.empty((0, 3)))


def test_split_validation_days_disjoint_and_deterministic():
    dates = np.repeat(np.arange(12), 4)
    m1 = split_validation_days(dates, seed=7)
    m2 = split_validation_days(dates, seed=7)
    np.testing.assert_array_equal(m1, m2)
    assert m1.any() and (~m1).any()
    assert set(dates[m1]).isdisjoint(set(dates[~m1]))
    with pytest.raises(InsufficientDataError):
        split_validation_days(np.array(["2021-01-01"] * 5))


def test_trust_layer_end_to_end_synthetic():
    fx = make_synthetic_fixture(
        seed=5, n_train=2000, n_val_fit=2000, n_val_conf=2000, n_test=2500, nominal_rate=0.05
    )
    layer = TrustLayer(
        train_rate=fx["train_rate"],
        min_positives=20,
        target_coverages=(0.9, 0.95),
    ).fit(
        fx["val_fit"]["p_raw"],
        fx["val_fit"]["y"],
        fx["val_conf"]["p_raw"],
        fx["val_conf"]["y"],
        features_fit=fx["train"]["X"],
    )
    test = fx["test"]
    pred = layer.predict(test["p_raw"], features=test["X"])
    n = len(test["y"])
    assert set(pred["probabilities"]) == {"prior_shift", "platt"}
    for arr in pred["probabilities"].values():
        assert arr.shape == (n,)
        assert np.all((arr > 0) & (arr < 1))
    assert pred["probability"].shape == (n,)
    for method in ("prior_shift", "platt"):
        for cov in ("0.9", "0.95"):
            sets = pred["prediction_sets"][method][cov]
            assert sets["includes_fire"].shape == (n,)
            assert sets["set_size"].min() >= 0 and sets["set_size"].max() <= 2
            inter = pred["intervals"][method][cov]
            assert inter["low"].shape == (n,) and inter["high"].shape == (n,)
            assert np.all((inter["low"] >= 0) & (inter["high"] <= 1))
            assert np.all(inter["low"] <= inter["high"])
    assert pred["support"]["distance"].shape == (n,)
    for key in ("ood", "low_support", "untrusted"):
        assert pred["flags"][key].shape == (n,)
        assert pred["flags"][key].dtype == bool
    assert not pred["support_metadata"]["low_support_calibration"]
    assert pred["support_metadata"]["feature_support_available"]

    ev = layer.evaluate(test["y"], test["p_raw"], features=test["X"])
    assert set(ev["calibration"]) == {"prior_shift", "platt"}
    for name in ("prior_shift", "platt"):
        cal = ev["calibration"][name]
        assert cal["n"] == n
        assert np.isfinite(cal["ece"]) and np.isfinite(cal["brier"])
        assert cal["brier_skill"] is not None
        for cov in ("0.9", "0.95"):
            c_rep = ev["conformal_sets"][name][cov]
            assert c_rep["target_coverage"] == pytest.approx(float(cov))
            assert c_rep["coverage_shortfall"] >= 0
            i_rep = ev["conformal_intervals"][name][cov]
            assert i_rep["coverage_shortfall"] >= 0
    assert set(ev["coverage_by_trust"]) == {"0.9", "0.95"}
    for cov in ("0.9", "0.95"):
        by_trust = ev["coverage_by_trust"][cov]
        assert "trusted" in by_trust and "untrusted" in by_trust
        assert "prior_shift" in by_trust and "platt" in by_trust
        for method in ("prior_shift", "platt"):
            assert set(by_trust[method]) == {"trusted", "untrusted"}
            for stratum in ("trusted", "untrusted"):
                sub = by_trust[method][stratum]
                assert set(sub) == {"n", "coverage", "fire_class_inclusion"}
                assert sub["n"] >= 0
            assert (
                by_trust[method]["trusted"]["n"] + by_trust[method]["untrusted"]["n"] == n
            )
        # Existing top-level keys remain Platt aliases for backward compatibility.
        assert by_trust["trusted"] == by_trust["platt"]["trusted"]
        assert by_trust["untrusted"] == by_trust["platt"]["untrusted"]
    assert ev["trust"]["n"] == n
    assert 0.0 <= ev["trust"]["untrusted_rate"] <= 1.0
    json.dumps(ev, default=lambda o: float(o) if isinstance(o, np.floating) else int(o))


def test_coverage_by_trust_both_methods_and_empty_subsets():
    fx = make_synthetic_fixture(
        seed=5, n_train=1500, n_val_fit=1500, n_val_conf=1500, n_test=1800, nominal_rate=0.05
    )
    layer = TrustLayer(
        train_rate=fx["train_rate"], min_positives=20, target_coverages=(0.9, 0.95)
    ).fit(
        fx["val_fit"]["p_raw"],
        fx["val_fit"]["y"],
        fx["val_conf"]["p_raw"],
        fx["val_conf"]["y"],
        features_fit=fx["train"]["X"],
    )
    test = fx["test"]
    y = test["y"]
    n = len(y)
    p_platt = layer.platt.predict(test["p_raw"])
    p_prior = prior_shift(test["p_raw"], fx["train_rate"])

    # No features + enough positives -> every row is trusted; untrusted subsets are empty.
    all_trusted = layer.evaluate(y, test["p_raw"], features=None, group_support=True)
    full_platt = layer.sets[("platt", 0.9)].evaluate(y, p_platt)
    full_prior = layer.sets[("prior_shift", 0.9)].evaluate(y, p_prior)
    for cov in ("0.9", "0.95"):
        by_trust = all_trusted["coverage_by_trust"][cov]
        for method in ("prior_shift", "platt"):
            assert by_trust[method]["trusted"]["n"] == n
            assert by_trust[method]["untrusted"] == {
                "n": 0,
                "coverage": None,
                "fire_class_inclusion": None,
            }
        assert by_trust["trusted"] == by_trust["platt"]["trusted"]
        assert by_trust["untrusted"] == by_trust["platt"]["untrusted"]
    assert all_trusted["coverage_by_trust"]["0.9"]["platt"]["trusted"]["coverage"] == pytest.approx(
        full_platt["coverage"]
    )
    assert all_trusted["coverage_by_trust"]["0.9"]["prior_shift"]["trusted"][
        "coverage"
    ] == pytest.approx(full_prior["coverage"])

    # group_support=False -> every row is untrusted; trusted subsets are empty.
    all_untrusted = layer.evaluate(y, test["p_raw"], features=None, group_support=False)
    for cov in ("0.9", "0.95"):
        by_trust = all_untrusted["coverage_by_trust"][cov]
        for method in ("prior_shift", "platt"):
            assert by_trust[method]["trusted"] == {
                "n": 0,
                "coverage": None,
                "fire_class_inclusion": None,
            }
            assert by_trust[method]["untrusted"]["n"] == n
        assert by_trust["trusted"] == by_trust["platt"]["trusted"]
        assert by_trust["untrusted"] == by_trust["platt"]["untrusted"]
    assert all_untrusted["coverage_by_trust"]["0.9"]["platt"]["untrusted"][
        "coverage"
    ] == pytest.approx(full_platt["coverage"])
    assert all_untrusted["coverage_by_trust"]["0.9"]["prior_shift"]["untrusted"][
        "coverage"
    ] == pytest.approx(full_prior["coverage"])
    json.dumps(all_trusted, default=lambda o: float(o) if isinstance(o, np.floating) else int(o))
    json.dumps(all_untrusted, default=lambda o: float(o) if isinstance(o, np.floating) else int(o))


def test_trust_layer_low_support_and_group_flags():
    rng = np.random.default_rng(2)
    # Fit rows: plenty of positives; conformal rows: only 2 positives (< min_positives=30).
    p_fit = np.clip(rng.beta(2, 6, 1000), 0.001, 0.999)
    y_fit = (rng.random(1000) < p_fit).astype(int)
    y_fit[:40] = 1
    p_conf = np.clip(rng.beta(2, 6, 1000), 0.001, 0.999)
    y_conf = np.zeros(1000, dtype=int)
    y_conf[:2] = 1
    X_train = rng.normal(size=(500, 3))
    X_test = rng.normal(size=(50, 3))
    p_test = np.clip(rng.beta(2, 6, 50), 0.001, 0.999)
    layer = TrustLayer(train_rate=0.05, min_positives=30).fit(
        p_fit, y_fit, p_conf, y_conf, features_fit=X_train
    )
    assert layer.low_support_calibration is True
    pred = layer.predict(p_test, features=X_test)
    assert pred["support_metadata"]["low_support_calibration"] is True
    assert pred["flags"]["low_support"].all()
    assert pred["flags"]["untrusted"].all()

    # Enough calibration positives: group_support=False still marks every row untrusted.
    y_conf_ok = y_conf.copy()
    y_conf_ok[:60] = 1
    layer_ok = TrustLayer(train_rate=0.05, min_positives=30).fit(
        p_fit, y_fit, p_conf, y_conf_ok, features_fit=X_train
    )
    assert layer_ok.low_support_calibration is False
    normal = layer_ok.predict(p_test, features=X_test, group_support=True)
    assert not normal["flags"]["low_support"].any()
    np.testing.assert_array_equal(normal["flags"]["untrusted"], normal["flags"]["ood"])
    blocked = layer_ok.predict(p_test, features=X_test, group_support=False)
    assert blocked["flags"]["low_support"].all()
    assert blocked["flags"]["untrusted"].all()
    assert blocked["support_metadata"]["group_support_all"] is False
    with pytest.raises(ValueError):
        layer_ok.predict(p_test, features=X_test, group_support=np.ones(3, dtype=bool))


def test_synthetic_selftest_is_labelled_and_complete():
    out = synthetic_selftest(seed=3)
    assert out["evidence"] == "synthetic_fixture_not_real_data"
    assert "SYNTHETIC FIXTURE ONLY" in out["warning"]
    ev = out["evaluation"]
    assert set(ev["calibration"]) == {"prior_shift", "platt"}
    assert set(ev["conformal_sets"]["platt"]) == {"0.9", "0.95"}
    assert set(ev["conformal_intervals"]["platt"]) == {"0.9", "0.95"}
    assert out["ood_probe"]["flagged_ood"] is True
    assert out["ood_probe"]["flagged_untrusted"] is True
    json.dumps(out, default=lambda o: float(o) if isinstance(o, np.floating) else int(o))


def test_train_rate_full_honours_custom_processed_root(tmp_path):
    with pytest.raises(InsufficientDataError, match=re.escape(str(tmp_path / "nilgiris"))):
        _train_rate_full("nilgiris", tmp_path)


def test_default_report_path_names_single_vs_multi(tmp_path):
    assert default_report_path(["nilgiris"], results_dir=tmp_path) == tmp_path / "trust_nilgiris.json"
    assert default_report_path(["nilgiris", "kutai"], results_dir=tmp_path) == (
        tmp_path / "trust_report.json"
    )
    assert default_report_path(None, results_dir=tmp_path) == tmp_path / "trust_report.json"


def test_cli_default_output_paths_do_not_touch_real_results(tmp_path, monkeypatch):
    fake_report = {
        "status": "not_run_insufficient_data",
        "real_data_measured": False,
        "per_patch": {"nilgiris": {"status": "insufficient_data"}},
        "insufficient_data": [{"patch": "nilgiris", "reason": "test"}],
    }
    calls = []

    def fake_build_report(**kwargs):
        calls.append(kwargs)
        return fake_report

    monkeypatch.setattr(trust, "RESULTS", tmp_path)
    monkeypatch.setattr(trust, "build_report", fake_build_report)

    assert trust.main(["nilgiris"]) == 0
    assert (tmp_path / "trust_nilgiris.json").exists()
    assert not (tmp_path / "trust_report.json").exists()

    assert trust.main(["nilgiris", "kutai"]) == 0
    assert (tmp_path / "trust_report.json").exists()

    (tmp_path / "trust_report.json").unlink()
    assert trust.main([]) == 0
    assert (tmp_path / "trust_report.json").exists()
    assert json.loads((tmp_path / "trust_nilgiris.json").read_text()) == fake_report
    assert calls[-1]["patches"] is None

    custom = tmp_path / "custom_name.json"
    assert trust.main(["nilgiris", "kutai", "--out", str(custom)]) == 0
    assert custom.exists()
    assert json.loads(custom.read_text()) == fake_report
    assert json.loads((tmp_path / "trust_report.json").read_text()) == fake_report


def test_build_report_missing_data_is_explicit(tmp_path):
    missing = tmp_path / "no_processed_patches"
    rep = build_report(
        patches=["nilgiris", "kutai"],
        processed_root=missing,
        include_selftest=False,
    )
    assert rep["status"] == "not_run_insufficient_data"
    assert rep["real_data_measured"] is False
    assert rep["processed_root_exists"] is False
    assert "calibration" not in rep
    assert "conformal_sets" not in rep
    assert set(rep["per_patch"]) == {"nilgiris", "kutai"}
    for entry in rep["per_patch"].values():
        assert entry["status"] == "insufficient_data"
        assert "reason" in entry
        assert "evaluation" not in entry
    assert len(rep["insufficient_data"]) == 2
    assert "synthetic_fixture_selftest" not in rep
    prereq = rep["build_prerequisites"]
    assert prereq["expected_processed_root"] == str(missing)
    assert set(prereq["raw_patch_inputs"]) == {"nilgiris", "kutai"}
    firms = prereq["firms"]
    assert set(firms["countries"]) == {"India", "Indonesia"}
    assert firms["expected_files_count"] == len(firms["expected_years"]) * 2
    assert firms["missing_files_count"] == len(firms["missing_files"])
    assert firms["missing_files_count"] <= firms["expected_files_count"]
    assert all(path.startswith(str(firms["expected_dir"])) for path in firms["missing_files"])
    json.dumps(rep)

    with_selftest = build_report(
        patches=["nilgiris"],
        processed_root=missing,
        include_selftest=True,
    )
    assert with_selftest["synthetic_fixture_selftest"]["evidence"] == (
        "synthetic_fixture_not_real_data"
    )
    json.dumps(with_selftest, default=lambda o: float(o) if isinstance(o, np.floating) else int(o))
