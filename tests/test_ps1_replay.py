"""End-to-end replay on made-up data: moved checkpoints, lost readings, no weights, no network."""
import json
import socket

import pandas as pd
import pytest

import ps1_fixtures
import models
import replay
import train
from test_ps1_forecast import make_truth


def write(tables, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(folder / f"{name}.csv", index=False)
    return folder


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
