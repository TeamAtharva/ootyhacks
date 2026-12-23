"""The weights in the repository must load with the installed libraries, with no fallback to physics."""
from pathlib import Path

import pytest

import ps1_fixtures
import replay
import train

DATA = Path(__file__).resolve().parents[1] / "data/ps1"


def assert_trained(folder, tmp_path):
    info = replay.run(folder, tmp_path / "out")
    assert [(i["model"], i["fallback_reason"]) for i in info] == [(replay.TRAINED, None)] * len(info) and info


def test_shipped_weights_match_the_installed_libraries():
    assert train.load()["warnings"] == []


def test_shipped_weights_predict_made_up_data(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    for name, t in ps1_fixtures.make_tables(cutoffs=(6,)).items():
        t.to_csv(folder / f"{name}.csv", index=False)
    assert_trained(folder, tmp_path)


@pytest.mark.skipif(not (DATA / "checkpoints.csv").exists(), reason="organizer data is not in data/ps1")
def test_shipped_weights_predict_one_cal01_checkpoint(tmp_path, monkeypatch):
    first = [r for r in replay.read_requests(DATA) if r[0] == "CAL01"][:1]
    assert first, "CAL01 has no checkpoint in data/ps1"
    monkeypatch.setattr(replay, "read_requests", lambda *a: first)
    assert_trained(DATA, tmp_path)
