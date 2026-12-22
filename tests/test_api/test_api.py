"""Contract, error and no-dispatch tests for the read-only API. Made-up replay output only. Issue #22."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("fastapi")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fastapi.testclient import TestClient  # noqa: E402

from app.api.main import SCHEMA_VERSION, create_app  # noqa: E402


@pytest.fixture
def run_dir(tmp_path):
    pd.DataFrame([dict(scenario_id="T1", cutoff_step=6, cell_id=f"C{i:04d}", burning_now=0.1, affected_now=0.2,
                       new_affected_3=0.3, new_affected_6=0.4, model="physics_fallback") for i in range(4)]
                 ).to_csv(tmp_path / "forecasts.csv", index=False)
    pd.DataFrame([dict(scenario_id="T1", cutoff_step=6, unit_id="U1", from_cell="C0000", target_cell="C0002",
                       depart_min=60.0, arrive_min=65.0, expected_cells=0.8, treated_cells="C0002 C0003",
                       model="physics_fallback")]).to_csv(tmp_path / "crew_plan.csv", index=False)
    (tmp_path / "run_info.json").write_text(json.dumps(
        [dict(scenario_id="T1", cutoff_step=6, model="physics_fallback", units_sent=1,
              fallback_reason="FileNotFoundError: C:/Users/someone/weights")]))
    return tmp_path


@pytest.fixture
def client(run_dir):
    return TestClient(create_app(run_dir))


def test_every_answer_says_which_model_ran(client):
    for stage in ("state", "forecast", "crew-plan"):
        p = client.get(f"/v1/{stage}/T1/6").json()["provenance"]
        assert p == dict(schema_version=SCHEMA_VERSION, scenario_id="T1", cutoff_step=6, model="physics_fallback",
                         fallback_reason="FileNotFoundError")  # no local path leaks out


def test_values_come_from_the_run(client):
    assert client.get("/v1/state/T1/6").json()["cells"][0] == dict(cell_id="C0000", burning_now=0.1, affected_now=0.2)
    assert client.get("/v1/forecast/T1/6").json()["cells"][3]["new_affected_6"] == 0.4
    plan = client.get("/v1/crew-plan/T1/6").json()
    assert plan["dispatches"][0]["treated_cells"] == ["C0002", "C0003"]
    assert plan["advisory_only"] and plan["needs_human_confirmation"]


def test_unknown_ids_are_explained(client):
    assert client.get("/v1/state/NOPE/6").status_code == 404
    r = client.get("/v1/forecast/T1/7")
    assert r.status_code == 404 and "[6]" in r.json()["detail"]
    assert client.get("/v1/forecast/T1/six").status_code == 422


def test_missing_and_broken_runs_are_errors_not_empty_answers(run_dir):
    empty = TestClient(create_app(run_dir / "nothing"))
    assert empty.get("/v1/checkpoints").status_code == 503
    assert not any(s["available"] for s in empty.get("/v1/stages").json())
    (run_dir / "run_info.json").write_text("{broken")
    assert TestClient(create_app(run_dir)).get("/v1/checkpoints").status_code == 500


def test_nothing_can_be_changed_or_dispatched(client):
    for path, methods in client.get("/openapi.json").json()["paths"].items():
        assert set(methods) == {"get"}, path


def test_unbuilt_trust_stage_is_reported(client):
    assert {s["name"]: s["available"] for s in client.get("/v1/stages").json()} == {
        "state": True, "forecast": True, "crew-plan": True, "trust": False}
