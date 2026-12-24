"""End-to-end replay on made-up data: moved checkpoints, lost readings, no weights, no network."""
import json
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ps1_fixtures
from ps1_fixtures import make_tables
import models
import forecast
import replay
import train
from test_ps1_forecast import make_truth

APP = Path(replay.__file__).resolve().parent
sys.path.insert(0, str(APP.parents[1]))
import run_demo


def write(tables, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(folder / f"{name}.csv", index=False)
    return folder


@pytest.fixture(autouse=True)
def saved_model_path(monkeypatch):
    """The tiny fixture fire looks unfamiliar; these tests are about the saved model."""
    monkeypatch.setattr(forecast, "MIN_AGREEMENT", 0.0)


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    tables = ps1_fixtures.make_tables()
    where = tmp_path_factory.mktemp("weights")
    train.save(train.fit(tables, make_truth(tables), ["TEST_A"], size=models.QUICK), where)
    return where


def replayed(tables, tmp_path, weights_dir):
    replay.run(write(tables, tmp_path / "in"), tmp_path / "out", weights_dir)
    return pd.read_csv(tmp_path / "out/forecasts.csv"), json.loads((tmp_path / "out/run_info.json").read_text())


def test_requested_checkpoints_are_used(tmp_path, weights):
    f, _ = replayed(ps1_fixtures.make_tables("RENAMED", cutoffs=(7, 11)), tmp_path, weights)
    assert set(zip(f.scenario_id, f.cutoff_step)) == {("RENAMED", 7), ("RENAMED", 11)}


def test_every_checkpoint_has_4096_cells(tmp_path, weights):
    f, info = replayed(ps1_fixtures.make_tables(), tmp_path, weights)
    assert (f.groupby("cutoff_step").cell_id.nunique() == 4096).all() and not f.isna().any().any()
    assert {i["model"] for i in info} == {replay.TRAINED}


def test_probabilities_are_between_0_and_1(tmp_path, weights):
    for name, folder in (("trained", weights), ("fallback", tmp_path / "no_weights")):
        (tmp_path / name).mkdir()
        f, _ = replayed(ps1_fixtures.make_tables(), tmp_path / name, folder)
        p = f[["burning_now", "affected_now", "new_affected_3", "new_affected_6"]]
        assert ((p >= 0) & (p <= 1)).all().all(), name


def test_crew_plan_respects_unit_limits(tmp_path, weights):
    tables = ps1_fixtures.make_tables()
    replayed(tables, tmp_path, weights)
    plan = pd.read_csv(tmp_path / "out" / "crew_plan.csv")
    assert len(plan), "no crew was assigned, so nothing was checked"
    plan = plan.merge(tables["resources"], on="unit_id", validate="many_to_one")
    assert plan.start_cell.notna().all()

    assert (plan.treated_cells.str.split().str.len() <= plan.capacity_cells).all()

    xy = tables["terrain"].drop_duplicates("cell_id").set_index("cell_id")[["x_m", "y_m"]]
    metres = np.hypot(*(xy.loc[plan.from_cell].to_numpy() - xy.loc[plan.target_cell].to_numpy()).T)
    assert (plan.arrive_min - plan.depart_min >= metres / plan.speed_m_per_min - 1e-6).all()

    for _, unit in plan.sort_values("cutoff_step").groupby(["scenario_id", "unit_id"]):
        assert unit.from_cell.iloc[0] == unit.start_cell.iloc[0]
        assert (unit.from_cell.iloc[1:].to_numpy() == unit.target_cell.iloc[:-1].to_numpy()).all()
        rest = unit.depart_min.iloc[1:].to_numpy() - unit.arrive_min.iloc[:-1].to_numpy()
        assert (rest >= unit.cooldown_min.iloc[1:].to_numpy() - 1e-6).all()


def test_missing_manifest_is_a_note_not_an_error(tmp_path, weights):
    old = tmp_path / "weights"
    shutil.copytree(weights, old)
    (old / train.MANIFEST).unlink()
    with pytest.warns(UserWarning, match="no data hash"):
        _, info = replayed(ps1_fixtures.make_tables(), tmp_path, old)
    assert {i["model"] for i in info} == {replay.TRAINED}
    assert warned(info, "no data hash")


def test_fallback_is_visible(tmp_path):
    f, info = replayed(ps1_fixtures.make_tables(), tmp_path, tmp_path / "no_weights")
    assert set(f.model) == {replay.FALLBACK} and all(i["fallback_reason"] for i in info)
    assert f.new_affected_6.max() > 0


def test_runs_with_no_thermal_readings(tmp_path, weights):
    tables = ps1_fixtures.make_tables()
    tables["thermal_packets"] = tables["thermal_packets"].iloc[:0]
    f, info = replayed(tables, tmp_path, weights)
    assert len(f) == 2 * 4096 and not f.isna().any().any()
    assert {i["model"] for i in info} == {replay.TRAINED}


def test_runs_without_network(tmp_path, weights, monkeypatch):
    def blocked(*a, **k):
        raise OSError("network blocked by test")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    replayed(ps1_fixtures.make_tables(), tmp_path, weights)


def small(tables, side=20, name="R{r}K{c}"):
    """The fixture fire cut to a side x side block around the ignition, with its own cell names."""
    r0, c0 = 2015 // 64 - side // 2, 2015 % 64 - side // 2
    names = {f"C{(r0 + r) * 64 + c0 + c:04d}": name.format(r=r, c=c) for r in range(side) for c in range(side)}
    t = {k: v.copy() for k, v in tables.items()}
    for table, col in (("terrain", "cell_id"), ("thermal_packets", "cell_id")):
        t[table] = t[table][t[table][col].isin(names)].assign(**{col: lambda d, c=col: d[c].map(names)})
    t["terrain"]["x_m"] += 500_000
    t["resources"]["start_cell"] = name.format(r=5, c=5)
    t["scenario_catalog"]["initial_ignition_cell"] = names["C2015"]
    return t, set(names.values())


def warned(info, text):
    return any(text in w for i in info for w in i["warnings"])


def test_standard_data_gives_no_input_warnings(weights, tmp_path):
    f, info = replayed(make_tables(), tmp_path, weights)
    assert not any(i["warnings"] for i in info)


def test_smaller_grid_keeps_its_own_cell_names(weights, tmp_path):
    t, cells = small(make_tables())
    f, info = replayed(t, tmp_path, weights)
    assert {i["model"] for i in info} == {"trained_blend"}
    assert all(set(g.cell_id) == cells and len(g) == 400 for _, g in f.groupby("cutoff_step"))
    assert warned(info, "400 cells placed")


def test_renamed_columns_units_and_sources_give_the_same_forecast(weights, tmp_path):
    base, _ = replayed(make_tables(), tmp_path / "a", weights)
    t = make_tables()
    th = t["thermal_packets"]
    pct = th.thermal_unit == "pct"
    t["thermal_packets"] = th.assign(thermal_unit=pct.map({True: "Percent", False: "ratio"})).rename(
        columns={"thermal_value": "Temperature", "cell_id": "Cell"})
    f, info = replayed(t, tmp_path / "b", weights)
    pd.testing.assert_frame_equal(base, f)
    assert warned(info, "'temperature' read as 'thermal_value'")


def test_new_source_names_are_used_not_ignored(weights, tmp_path):
    base, _ = replayed(make_tables(), tmp_path / "a", weights)
    t = make_tables()
    for name in ("thermal_packets", "sensor_sources"):
        t[name]["source_id"] = t[name]["source_id"].replace({"DRONE_A": "UAV_7", "SAT_A": "SATELLITE_X"})
    f, info = replayed(t, tmp_path / "b", weights)
    pd.testing.assert_frame_equal(base, f)
    assert warned(info, "source 'UAV_7' is new")


@pytest.mark.parametrize("gone", ["weather_packets", "thermal_packets", "resources", "historical_transitions",
                                  "sensor_sources"])
def test_missing_optional_table_still_forecasts(weights, tmp_path, gone):
    t = make_tables()
    del t[gone]
    f, info = replayed(t, tmp_path, weights)
    assert len(f) and warned(info, f"{gone}: not supplied")


def test_unknown_unit_is_reported_to_the_user(weights, tmp_path):
    t = make_tables()
    t["thermal_packets"]["thermal_unit"] = "celsius"
    _, info = replayed(t, tmp_path, weights)
    assert warned(info, "unknown unit 'celsius'")


def test_version_mismatch_reaches_the_run_record(tmp_path, weights):
    w = tmp_path / "weights"
    shutil.copytree(weights, w)
    m = json.loads((w / train.MANIFEST).read_text())
    m["versions"]["scikit-learn"] = "0.0.1"
    (w / train.MANIFEST).write_text(json.dumps(m))
    with pytest.warns(UserWarning, match="scikit-learn 0.0.1"):
        _, info = replayed(make_tables(), tmp_path, w)
    assert warned(info, "scikit-learn 0.0.1")


@pytest.mark.parametrize("flag, code", [([], 0), (["--require-trained"], 2)])
def test_require_trained_sets_the_exit_code(tmp_path, flag, code):
    folder = write(make_tables(cutoffs=(6,)), tmp_path / "in")
    # An empty WEIGHTS_DIR forces the physics fallback.
    start = ("import runpy, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import train; "
             "train.WEIGHTS_DIR = Path(sys.argv[2]); sys.argv = sys.argv[3:]; "
             "runpy.run_path(sys.argv[0], run_name='__main__')")
    done = subprocess.run([sys.executable, "-c", start, str(APP), str(tmp_path / "none"), str(APP / "replay.py"),
                           "--data", str(folder), "--out", str(tmp_path / "out"), *flag])
    assert done.returncode == code
    assert (tmp_path / "out/forecasts.csv").exists()


def test_failed_replay_shows_only_a_labelled_earlier_map(tmp_path):
    assert run_demo.earlier_map(tmp_path) is None
    page = (APP.parent / "ui/map.html").read_text(encoding="utf-8")
    (tmp_path / "map.html").write_text(page, encoding="utf-8")
    old = run_demo.earlier_map(tmp_path)
    assert run_demo.EARLIER in old.read_text(encoding="utf-8")


def test_demo_names_the_model_and_flags_the_fallback(tmp_path):
    (tmp_path / "run_info.json").write_text(json.dumps([{"model": replay.TRAINED}, {"model": replay.FALLBACK}]))
    line = run_demo.models_used(tmp_path)
    assert "trained_blend (1" in line and "WARNING: physics fallback" in line


def test_old_predict_needs_an_explicit_mode():
    done = subprocess.run([sys.executable, str(APP / "predict.py")], capture_output=True, text=True)
    assert done.returncode == 2 and "--mode" in done.stderr


def test_strict_demo_propagates_fallback_and_does_not_build_map(tmp_path, monkeypatch):
    from types import SimpleNamespace

    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=2)

    monkeypatch.setattr(run_demo.subprocess, "run", run)
    assert run_demo.main(["--data", str(tmp_path), "--out", str(tmp_path), "--require-trained"]) == 2
    assert len(commands) == 1
    assert commands[0][-1] == "--require-trained"


def test_demo_never_reuses_a_port_that_an_older_server_holds():
    import socket

    with socket.socket() as old:
        old.bind(("127.0.0.1", 0))
        old.listen()
        taken = old.getsockname()[1]
        assert run_demo.free_port(taken) > taken


def test_browser_opens_only_after_the_server_answers(monkeypatch):
    opened, answers = [], [OSError("not yet"), None]

    def ask(link, timeout):
        answer = answers.pop(0)
        if answer:
            raise answer
        from io import BytesIO
        return BytesIO()

    monkeypatch.setattr(run_demo.urllib.request, "urlopen", ask)
    monkeypatch.setattr(run_demo.time, "sleep", lambda s: None)
    monkeypatch.setattr(run_demo.webbrowser, "open", opened.append)
    assert run_demo.open_when_ready("http://127.0.0.1:1/") and opened == ["http://127.0.0.1:1/"]


def top_risk(tmp_path):
    t = pd.read_csv(tmp_path / "out/top_risk.csv",
                    dtype={"scenario_id": str, "cell_id": str, "assigned_unit": str, "model": str})
    t["assigned_unit"] = t["assigned_unit"].fillna("")
    return t


def test_top_risk_has_20_sorted_rows_per_checkpoint(weights, tmp_path):
    replayed(make_tables(), tmp_path, weights)
    f = pd.read_csv(tmp_path / "out/forecasts.csv")
    t = top_risk(tmp_path)
    assert list(t.columns) == replay.TOP_RISK_COLS
    for (s, c), g in t.groupby(["scenario_id", "cutoff_step"]):
        assert len(g) == 20
        assert list(g["rank"]) == list(range(1, 21))
        expected = f[(f.scenario_id == s) & (f.cutoff_step == c)].sort_values(
            ["new_affected_6", "cell_id"], ascending=[False, True], kind="mergesort").head(20)
        assert list(g.cell_id) == list(expected.cell_id)
        vals = list(g.new_affected_6)
        assert vals == sorted(vals, reverse=True)
        assert set(g.model) == {replay.TRAINED}
        nums = g.cell_id.str[1:].astype(int)
        assert list(g["row"]) == list(nums // 64) and list(g["col"]) == list(nums % 64)
        # deterministic tie-break: equal probabilities appear in ascending cell_id order
        for _, pair in g.groupby("new_affected_6", sort=False):
            assert list(pair.cell_id) == sorted(pair.cell_id)


def test_top_risk_assigned_unit_matches_crew_plan(weights, tmp_path):
    tables = make_tables()
    tables["resources"].loc[tables["resources"].unit_id == "U1", "start_cell"] = "C2015"
    replayed(tables, tmp_path, weights)
    t = top_risk(tmp_path)
    plan = pd.read_csv(tmp_path / "out/crew_plan.csv", dtype={"scenario_id": str, "unit_id": str,
                                                              "treated_cells": str}).fillna("")
    filled = 0
    for r in t.itertuples():
        p = plan[(plan.scenario_id == r.scenario_id) & (plan.cutoff_step == r.cutoff_step)]
        units = [d.unit_id for d in p.itertuples() if r.cell_id in str(d.treated_cells).split()]
        assert r.assigned_unit == (units[0] if units else "")
        filled += bool(r.assigned_unit)
    assert filled > 0


def test_top_risk_fallback_labels_and_remapped_cells(tmp_path):
    replayed(make_tables(), tmp_path, tmp_path / "no_weights")
    t = top_risk(tmp_path)
    assert set(t.model) == {replay.FALLBACK}

    t2, cells = small(make_tables())
    replayed(t2, tmp_path / "small", tmp_path / "no_weights")
    top = top_risk(tmp_path / "small")
    mapping = pd.read_csv(tmp_path / "small/out/cells.csv", dtype=str)
    grid = dict(zip(mapping.cell_id, mapping.grid_id))
    assert all(g.cell_id.isin(cells).all() and len(g) == 20 for _, g in top.groupby("cutoff_step"))
    for r in top.itertuples():
        n = int(grid[r.cell_id][1:])
        assert r.row == n // 64 and r.col == n % 64


def test_trace_explains_the_forecast_without_changing_it(tmp_path, weights):
    """trace.json holds each agent's part of the answer. The votes must add up and the forecast must stay the same."""
    import base64
    import clean
    import forecast
    tables = ps1_fixtures.make_tables()
    f, _ = replayed(tables, tmp_path, weights)
    saved = json.loads((tmp_path / "out" / "trace.json").read_text(encoding="utf-8"))
    assert [c["cutoff_step"] for c in saved["checkpoints"]] == [6, 12]
    one, names = saved["checkpoints"][0], {"physics", "lightgbm", "neural_net", "extra_trees"}
    assert set(one["layers"]) == {"burning_now", "affected_now", "new_affected_3", "new_affected_6"}
    assert set(one["layers"]["burning_now"]) == names
    assert set(one["layers"]["affected_now"]) == {"lightgbm", "neural_net", "extra_trees"}
    assert set(one["layers"]["new_affected_3"]) == names | {"calibrated", "cnn", "reranked"}
    assert set(one["layers"]["new_affected_6"]) == names | {"calibrated", "cnn", "reranked"}
    assert all(len(base64.b64decode(x)) == 4096 for layer in one["layers"].values() for x in layer.values())
    assert one["tracker"]["used"] is False
    assert {c["unit"] for c in one["crew"]} == {"U1", "U2"} and one["guard"]["rock_cells"] == 2
    summary = json.loads((tmp_path / "out" / "analysis.json").read_text(encoding="utf-8"))
    assert any(f["file"] == "thermal_packets.csv" and f["role"] == "Thermal readings" for f in summary["files"])
    assert summary["dataset"] and summary["routing"]["rows"][0]["model"] == "Physics spread model"
    assert "LightGBM" in summary["routing"]["used"] and "U-Net re-ranker" in summary["routing"]["used"]

    bundle, snap, trace = train.load(weights), clean.build_snapshot(clean.read_tables(tmp_path / "in"), "TEST_A", 6), {}
    plain, traced = forecast.predict_snapshot(snap, bundle), forecast.predict_snapshot(snap, bundle, trace=trace)
    np.testing.assert_allclose(plain[forecast.OUT_COLS], traced[forecast.OUT_COLS], atol=1e-9)
    b = trace["burning_now"]
    rock = snap["terrain"].land_cover.eq("rock").to_numpy()
    np.testing.assert_allclose((.5 * b["lightgbm"] + .3 * b["neural_net"] + .2 * b["extra_trees"])[~rock],
                               plain.burning_now.to_numpy()[~rock], atol=1e-6)
    six = trace["new_affected_6"]
    assert six["reranked"].sum() == pytest.approx(six["calibrated"].sum()) and six["reranked"].max() <= six["calibrated"].max() + 1e-9


def test_unfamiliar_fire_is_answered_by_the_tracker_and_labelled(tmp_path, weights, monkeypatch):
    monkeypatch.setattr(forecast, "MIN_AGREEMENT", 1.01)
    f, info = replayed(ps1_fixtures.make_tables(), tmp_path, weights)
    assert {i["model"] for i in info} == {replay.TRACKER} and set(f.model) == {replay.TRACKER}
    assert f[forecast.OUT_COLS].apply(lambda c: c.between(0, 1).all()).all()



def test_huge_checkpoints_are_refused():
    import clean
    with pytest.raises(ValueError, match="outside"):
        clean.build_snapshot(ps1_fixtures.make_tables(), "TEST_A", 10**9)
