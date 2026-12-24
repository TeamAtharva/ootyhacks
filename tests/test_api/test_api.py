"""Contract, error and no-dispatch tests for the read-only API. Made-up replay output only. Issue #22."""
import json
import re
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
    pd.DataFrame([
        dict(scenario_id="T1", cutoff_step=6, rank=2, cell_id="C0000", row=0, col=0, burning_now=0.0,
             affected_now=0.0, new_affected_3=0.0, new_affected_6=0.1, model="physics_fallback", assigned_unit=""),
        dict(scenario_id="T1", cutoff_step=6, rank=1, cell_id="C0002", row=0, col=2, burning_now=0.1,
             affected_now=0.2, new_affected_3=0.3, new_affected_6=0.4, model="physics_fallback",
             assigned_unit="U1"),
    ]).to_csv(tmp_path / "top_risk.csv", index=False)
    return tmp_path


@pytest.fixture
def client(run_dir):
    return TestClient(create_app(run_dir))


def test_every_answer_says_which_model_ran(client):
    for stage in ("state", "forecast", "crew-plan", "top-risk"):
        p = client.get(f"/v1/{stage}/T1/6").json()["provenance"]
        assert p == dict(schema_version=SCHEMA_VERSION, scenario_id="T1", cutoff_step=6, model="physics_fallback",
                         fallback_reason="FileNotFoundError")  # no local path leaks out


def test_values_come_from_the_run(client):
    assert client.get("/v1/state/T1/6").json()["cells"][0] == dict(cell_id="C0000", burning_now=0.1, affected_now=0.2)
    assert client.get("/v1/forecast/T1/6").json()["cells"][3]["new_affected_6"] == 0.4
    plan = client.get("/v1/crew-plan/T1/6").json()
    assert plan["dispatches"][0]["treated_cells"] == ["C0002", "C0003"]
    assert plan["advisory_only"] and plan["needs_human_confirmation"]


def test_top_risk_values_come_from_run(client, run_dir):
    r = client.get("/v1/top-risk/T1/6")
    assert r.status_code == 200
    body = r.json()
    assert body["provenance"]["model"] == "physics_fallback"
    assert body["advisory_only"] and body["needs_human_confirmation"]
    assert body["cells"] == [
        dict(rank=1, cell_id="C0002", row=0, col=2, burning_now=0.1, affected_now=0.2,
             new_affected_3=0.3, new_affected_6=0.4, assigned_unit="U1"),
        dict(rank=2, cell_id="C0000", row=0, col=0, burning_now=0.0, affected_now=0.0,
             new_affected_3=0.0, new_affected_6=0.1, assigned_unit=""),
    ]
    csv_rows = pd.read_csv(run_dir / "top_risk.csv").fillna("").sort_values("rank")
    assert [c["cell_id"] for c in body["cells"]] == list(csv_rows.cell_id)


def test_unknown_ids_are_explained(client):
    assert client.get("/v1/state/NOPE/6").status_code == 404
    r = client.get("/v1/forecast/T1/7")
    assert r.status_code == 404 and "[6]" in r.json()["detail"]
    assert client.get("/v1/forecast/T1/six").status_code == 422
    assert client.get("/v1/top-risk/NOPE/6").status_code == 404
    r = client.get("/v1/top-risk/T1/7")
    assert r.status_code == 404 and "[6]" in r.json()["detail"]


def test_missing_top_risk_explains_rerun(run_dir):
    (run_dir / "top_risk.csv").unlink()
    c = TestClient(create_app(run_dir))
    r = c.get("/v1/top-risk/T1/6")
    assert r.status_code == 503
    assert "replay.py" in r.json()["detail"] and "re-run" in r.json()["detail"].lower()
    assert c.get("/v1/state/T1/6").status_code == 200
    stages = {s["name"]: s["available"] for s in c.get("/v1/stages").json()}
    assert stages["top-risk"] is False and stages["state"] is True and stages["trust"] is False


def test_broken_top_risk_is_an_error(run_dir):
    (run_dir / "top_risk.csv").write_text("not,a,valid\ntop,risk,row\n")
    assert TestClient(create_app(run_dir)).get("/v1/top-risk/T1/6").status_code == 500


def test_missing_and_broken_runs_are_errors_not_empty_answers(run_dir):
    empty = TestClient(create_app(run_dir / "nothing"))
    assert empty.get("/v1/checkpoints").status_code == 503
    assert not any(s["available"] for s in empty.get("/v1/stages").json())
    (run_dir / "run_info.json").write_text("{broken")
    assert TestClient(create_app(run_dir)).get("/v1/checkpoints").status_code == 500


def test_nothing_can_be_changed_or_dispatched(client):
    paths = client.get("/openapi.json").json()["paths"]
    for path, methods in paths.items():
        lowered = path.lower()
        assert "dispatch" not in lowered and "confirm" not in lowered, path
        if path in ("/v1/runs", "/v1/satellite", "/v1/thermal", "/v1/photo"):  # each only takes a file
            assert set(methods) == {"post"}, path
        else:
            assert set(methods) == {"get"}, path
    assert "/v1/runs" in paths
    for path in ("/v1/runs/{run_id}", "/v1/runs/{run_id}/results", "/v1/runs/{run_id}/map"):
        assert set(paths[path]) == {"get"}, path


def test_unbuilt_trust_stage_is_reported(client):
    assert {s["name"]: s["available"] for s in client.get("/v1/stages").json()} == {
        "state": True, "forecast": True, "crew-plan": True, "top-risk": True, "trust": False}


def test_one_link_shows_the_default_fire_and_older_links_lead_to_it(run_dir):
    client = TestClient(create_app(run_dir))
    assert "/*DATA*/null" in client.get("/").text  # no page built yet: upload and explanation
    (run_dir / "map.html").write_text("<!doctype html>a page from before the screens were joined", encoding="utf-8")
    assert "/*DATA*/null" in client.get("/").text
    (run_dir / "map.html").write_text('<!doctype html><div id="screens">old page', encoding="utf-8")
    assert "/*DATA*/null" in client.get("/").text
    (run_dir / "map.html").write_text('<!doctype html><div id="runanalysis">my fire', encoding="utf-8")
    r = client.get("/")
    assert "my fire" in r.text and r.headers["cache-control"] == "no-store"
    for old, new in (("/mission", "/"), ("/satellite", "/#satellite"), ("/?run=unknown", "/")):
        r = client.get(old, follow_redirects=False)
        assert r.status_code == 307 and r.headers["location"] == new, old


def test_one_page_holds_dashboard_and_reference(client):
    page = client.get("/").text
    for link in ("#fire", "#how", "#run"):
        assert f'href="{link}"' in page
    for box in ('id="mapmain"', 'id="how"', 'id="uploadpanel"', 'id="satellite"', 'id="satform"'):
        assert box in page
    assert "Not used in the PS1 forecast or the crew plan" in page
    assert "Practice tool" not in page and not re.search(r"\b(Approve|Reject)\b", page)
    assert "Fixed weighting" in page and "/*ROUTING*/null" not in page


def test_home_page_carries_the_measured_evidence(client):
    page = client.get("/").text
    assert "/*EVIDENCE*/null" not in page and "/*DATA*/null" in page and '"journey":[["Naive guess"' in page
