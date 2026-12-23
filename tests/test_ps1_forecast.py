"""Saved models and output constraints. Issue #14. Small made-up data only."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ps1_fixtures import make_tables

pytest.importorskip("torch")
pytest.importorskip("lightgbm")
import features  # noqa: E402
import forecast  # noqa: E402
import forecast_eval  # noqa: E402
import models  # noqa: E402
import synthetic  # noqa: E402
import train  # noqa: E402
import wind  # noqa: E402
from clean import build_snapshot  # noqa: E402
from prior import evidence  # noqa: E402

N = 64


def make_truth(tables, cutoffs=(6, 12)):
    ter = tables["terrain"]
    i = np.arange(N * N)
    d = np.hypot(i // N - 31, i % N - 31)
    rows = []
    for c in cutoffs:
        r = 1 + c / 2
        t = pd.DataFrame({"scenario_id": "TEST_A", "cell_id": ter.cell_id, "cutoff_step": c,
                          "burnable": (ter.land_cover != "rock").astype(int),
                          "burning_now": (abs(d - r) < 1).astype(int), "affected_now": (d < r + 1).astype(int),
                          "new_affected_3": ((d >= r + 1) & (d < r + 3)).astype(int),
                          "new_affected_6": ((d >= r + 1) & (d < r + 5)).astype(int)})
        t.loc[t.burnable == 0, forecast.OUT_COLS] = 0
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def world():
    tables = make_tables()
    return tables, train.fit(tables, make_truth(tables), ["TEST_A"], size=models.QUICK)


def test_saved_models_reproduce_predictions(world, tmp_path):
    tables, bundle = world
    snap = build_snapshot(tables, "TEST_A", 12)
    before = forecast.predict_snapshot(snap, bundle)
    train.save(bundle, tmp_path)
    after = forecast.predict_snapshot(snap, train.load(tmp_path))
    np.testing.assert_allclose(before[forecast.OUT_COLS], after[forecast.OUT_COLS], atol=1e-4)


def test_version_mismatch_is_reported(world, tmp_path):
    train.save(world[1], tmp_path)
    assert train.load(tmp_path)["warnings"] == []
    path = tmp_path / train.MANIFEST
    m = json.loads(path.read_text())
    m["versions"]["scikit-learn"] = "0.0.1"
    path.write_text(json.dumps(m))
    with pytest.warns(UserWarning, match="scikit-learn 0.0.1"):
        assert len(train.load(tmp_path)["warnings"]) == 1
    (tmp_path / "tabular.joblib").write_bytes(b"broken")
    with pytest.warns(UserWarning), pytest.raises(RuntimeError, match="scikit-learn 0.0.1"):
        train.load(tmp_path)


def test_bundle_without_manifest_loads_with_a_note(world, tmp_path):
    train.save(world[1], tmp_path)
    (tmp_path / train.MANIFEST).unlink()
    with pytest.warns(UserWarning, match="no data hash"):
        bundle = train.load(tmp_path)
    assert "no data hash" in bundle["warnings"][0]


def test_default_output_is_unchanged_with_switches_off(world):
    """A bundle from before the switches existed must give exactly the same numbers."""
    tables, bundle = world
    snap = build_snapshot(tables, "TEST_A", 12)
    old = {k: v for k, v in bundle.items() if k not in ("use", "calibrate", "now_cal")}
    pd.testing.assert_frame_equal(forecast.predict_snapshot(snap, bundle), forecast.predict_snapshot(snap, old))


def test_damaged_sensor_scoring():
    tables = make_tables(cutoffs=(6, 9, 12))  # leaving one out must leave two
    r = forecast_eval.evaluate_damaged_cal01(tables, make_truth(tables, (6, 9, 12)), size=models.QUICK)
    assert set(r["pr_auc"]) == {"real_packets", *forecast_eval.DAMAGE}
    assert all(0 <= x <= 1 for lv in r["brier"].values() for m in lv.values() for x in m.values())


def test_manifest_records_training_data(world, tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.csv").write_bytes(b"x\n1\n")
    train.save(world[1], tmp_path / "w", tmp_path / "data")
    m = json.loads((tmp_path / "w" / train.MANIFEST).read_text())
    assert m["data_sha256"] == {"a.csv": hashlib.sha256(b"x\n1\n").hexdigest()}
    assert set(m["versions"]) == set(train.PACKAGES)


def test_calibration_is_off_by_default_and_keeps_order(world):
    tables, bundle = world
    snap = build_snapshot(tables, "TEST_A", 12)
    assert bundle["calibrate"] is False
    p = np.linspace(0.01, 0.99, 50)
    for m in bundle["now_cal"].values():
        assert (np.diff(forecast.platt(m, p)) >= 0).all()
    out = forecast.predict_snapshot(snap, {**bundle, "calibrate": True})
    assert (out.affected_now >= out.burning_now).all() and out[forecast.OUT_COLS].max().max() <= 1


def test_feature_switches(world):
    tables, bundle = world
    snap = build_snapshot(tables, "TEST_A", 12)
    F, P = features.build(snap, bundle["ignition"])
    G, Q = features.build(snap, bundle["ignition"], features.SWITCHES)
    assert set(G) - set(F) == {"trust_heat6", "trust_weight6", "local_u", "local_v"}
    assert np.isfinite(G[["trust_heat6", "trust_weight6", "local_u", "local_v"]]).all().all()
    assert G.trust_weight6.max() > 0 and np.shape(P) == np.shape(Q)
    with pytest.raises(ValueError, match="unknown feature switch"):
        features.build(snap, bundle["ignition"], ("typo",))


def test_output_is_complete_and_valid(world):
    tables, bundle = world
    p = forecast.predict_snapshot(build_snapshot(tables, "TEST_A", 12), bundle)
    v = p[forecast.OUT_COLS].to_numpy()
    assert len(p) == p.cell_id.nunique() == N * N
    assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1


def test_deleting_thermal_changes_output(world):
    tables, bundle = world
    full = forecast.predict_snapshot(build_snapshot(tables, "TEST_A", 12), bundle)
    cut = {**tables, "thermal_packets": tables["thermal_packets"].query("event_step < 3")}
    less = forecast.predict_snapshot(build_snapshot(cut, "TEST_A", 12), bundle)
    assert not np.allclose(full[forecast.OUT_COLS], less[forecast.OUT_COLS])


def test_renamed_scenario_uses_full_model(world):
    tables, bundle = world
    a = forecast.predict_snapshot(build_snapshot(tables, "TEST_A", 12), bundle)
    b = forecast.predict_snapshot(build_snapshot(make_tables("NEVER_SEEN"), "NEVER_SEEN", 12), bundle)
    np.testing.assert_allclose(a[forecast.OUT_COLS], b[forecast.OUT_COLS])


def test_impossible_values_removed():
    ter = make_tables()["terrain"]
    pred = pd.DataFrame({"cell_id": ter.cell_id, "cutoff_step": 6, "burning_now": 0.9, "affected_now": 0.2,
                         "new_affected_3": 0.8, "new_affected_6": 0.1})
    out = forecast.apply_constraints(pred, ter)
    rock = (ter.land_cover == "rock").to_numpy()
    assert (out.loc[rock, forecast.OUT_COLS] == 0).all().all()
    assert (out.new_affected_6 >= out.new_affected_3).all() and (out.affected_now >= out.burning_now).all()
    assert (pred.affected_now == 0.2).all()  # the input is not changed


def test_fire_does_not_wrap_around_edges():
    th = make_tables()["thermal_packets"].iloc[:0]
    hot = pd.DataFrame([dict(scenario_id="TEST_A", packet_id=f"H{s}", source_id="DRONE_A", cell_id=f"C{10 * N + 63:04d}",
                             event_step=s, available_step=s, thermal_value=0.95, thermal_unit="fraction",
                             quality_hint=0.9) for s in range(7)])
    tables = make_tables()
    tables["thermal_packets"] = pd.concat([th, hot], ignore_index=True)
    snap = build_snapshot(tables, "TEST_A", 6)
    E = evidence(snap["thermal"], "TEST_A", 6)[6]
    assert E[10, 63] > 0
    assert E[8:13, 0].max() <= E[40, 30]


def test_synthetic_train_and_test_do_not_overlap():
    with pytest.raises(ValueError, match="separate"):
        forecast_eval.evaluate_held_out_fires([1, 2], [2, 3])


def test_held_out_fire_scores_beside_baseline():
    r = forecast_eval.evaluate_held_out_fires([0], [1], tables=make_tables(), size=models.QUICK, cutoffs=(6, 12))
    assert r["train"] == ["SYN000"] and list(r["fires"]) == ["SYN001"]
    assert set(r["mean_pr_auc"]) == {"trained_blend", "physics_baseline"}


def test_simulated_fire_is_consistent():
    tables, rows = make_tables(), []
    rule = synthetic.fit_spread_rule(tables["historical_transitions"],
                                     sorted(tables["historical_transitions"].scenario_id.unique())[:1])
    synthetic.add_fire(tables, rows, rule, "SYN", 3, (6, 12))
    t = rows[0]
    assert len(t) == 2 * N * N
    assert (t.affected_now >= t.burning_now).all() and (t.new_affected_6 >= t.new_affected_3).all()
    assert not t.loc[t.burnable == 0, "affected_now"].any()
    assert not (t.affected_now & t.new_affected_6).any()
    th = tables["thermal_packets"].query("scenario_id == 'SYN'")
    assert (th.available_step >= th.event_step).all() and th.thermal_value.isna().any()
    assert th.packet_id.duplicated().any()


def test_score_and_reliability():
    truth = pd.DataFrame({"cutoff_step": 6, "cell_id": list("abcd"), "burnable": [1, 1, 1, 0],
                          "burning_now": [1, 0, 0, 1], "affected_now": [1, 0, 0, 1],
                          "new_affected_3": [0, 1, 0, 0], "new_affected_6": [0, 1, 0, 0]})
    s = forecast_eval.score(truth.drop(columns="burnable").astype({"burning_now": float}), truth)
    assert s["burning_now"]["rows"] == 3 and s["new_affected_3"]["rows"] == 3
    assert s["new_affected_3"]["pr_auc"] == 1 and s["new_affected_3"]["brier"] == 0
    assert s["new_affected_3"]["baseline_pr_auc"] == pytest.approx(1 / 3)
    assert forecast_eval.reliability_table(truth.drop(columns="burnable"), truth).groupby("target")["count"].sum()[
        "new_affected_6"] == 3
    with pytest.raises(ValueError, match="covers"):
        forecast_eval.score(truth.drop(columns="burnable").iloc[:2], truth)


def test_local_wind_averages_vectors_not_angles():
    wx = pd.DataFrame({"station_id": ["a", "b"], "x_m": [0.0, 1000.0], "y_m": 0.0, "wind_speed": 10.0,
                       "wind_from_deg": [359.0, 1.0]})
    u, v = wind.local_wind(wx, pd.DataFrame({"x_m": [500.0, 0.0], "y_m": 0.0}))
    assert abs(u[0]) < 1e-6 and v[0] < -9.9 and u[1] > 0.1
    u, v = wind.local_wind(wx.iloc[:1], pd.DataFrame({"x_m": [500.0, 0.0], "y_m": 0.0}))
    assert u[0] == u[1]
