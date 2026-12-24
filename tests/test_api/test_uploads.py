"""Upload -> background run -> status -> results, validation, limits and cleanup. Made-up data only."""
import base64
import json
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("fastapi")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app" / "ui"))
from fastapi.testclient import TestClient  # noqa: E402

import build_map  # noqa: E402
from app.api.main import create_app  # noqa: E402
from app.api.runs import MAX_FILE_BYTES, MAX_FILES, RunFailed  # noqa: E402


def write_outputs(data_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(scenario_id="T1", cutoff_step=6, cell_id=f"C{i:04d}", burning_now=0.1,
                       affected_now=0.2, new_affected_3=0.3, new_affected_6=0.4, model="physics_fallback")
                  for i in range(4096)]).to_csv(out_dir / "forecasts.csv", index=False)
    pd.DataFrame([dict(scenario_id="T1", cutoff_step=6, unit_id="U1", from_cell="C0000", target_cell="C0002",
                       depart_min=60.0, arrive_min=65.0, expected_cells=0.8, treated_cells="C0002 C0003",
                       model="physics_fallback")]).to_csv(out_dir / "crew_plan.csv", index=False)
    (out_dir / "run_info.json").write_text(json.dumps(
        [dict(scenario_id="T1", cutoff_step=6, model="physics_fallback", units_sent=1,
              fallback_reason="FileNotFoundError: C:/Users/someone/weights", elapsed_seconds=4.257,
              warnings=["test warning from run_info"])]), encoding="utf-8")
    pd.DataFrame([dict(scenario_id="T1", cutoff_step=6, rank=1, cell_id="C0002", row=0, col=2,
                       burning_now=0.1, affected_now=0.2, new_affected_3=0.3, new_affected_6=0.4,
                       model="physics_fallback", assigned_unit="U1")]).to_csv(out_dir / "top_risk.csv", index=False)
    (out_dir / "analysis.json").write_text(json.dumps({
        "files": [{"file": "checkpoints.csv", "role": "Forecast times", "method": "File name", "reason": ""}],
        "dataset": [{"label": "Checkpoints", "value": "1"}],
        "routing": {"selection": "Fixed weighting", "rows": [], "fallback": "Physics",
                    "used": "Physics spread model (fallback)"},
    }), encoding="utf-8")


def fake_runner(data_dir, out_dir, progress):
    progress(1)
    write_outputs(data_dir, out_dir)


def fake_builder(data_dir, out_dir, map_path):
    build_map.build(out_dir, map_path)


def make_client(tmp_path, runner=fake_runner, builder=fake_builder, **kwargs):
    return TestClient(create_app(tmp_path / "default_run", runs_dir=tmp_path / "runs",
                                 runner=runner, builder=builder, **kwargs))


def upload(client, filename="checkpoints.csv", content=b"scenario_id,cutoff_step\nT1,6\n"):
    return client.post("/v1/runs", files=[("files", (filename, content, "text/csv"))])


def wait_status(client, run_id, states=("succeeded", "failed"), timeout=10):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        r = client.get(f"/v1/runs/{run_id}")
        assert r.status_code == 200, r.text
        last = r.json()
        if last["state"] in states:
            return last
        time.sleep(0.02)
    raise AssertionError(f"run did not reach {states}: {last}")


def test_good_upload_runs_in_background_and_reports_status_and_results(tmp_path):
    client = make_client(tmp_path)
    r = upload(client)
    assert r.status_code == 202
    started = r.json()
    run_id = started["run_id"]
    assert run_id and started["state"] in ("queued", "running", "succeeded")
    assert started["status_url"] == f"/v1/runs/{run_id}"

    final = wait_status(client, run_id)
    assert final["state"] == "succeeded"
    assert final["progress"] == {"done": 1, "total": 1}
    assert final["warnings"] == ["test warning from run_info"]
    assert final["error"] is None
    assert final["advisory_only"] is True and final["needs_human_confirmation"] is True
    assert final["map_url"] == f"/v1/runs/{run_id}/map"
    assert Path(final["outputs"]["map"]).is_file()
    assert Path(final["outputs"]["run_info"]).is_file()
    assert Path(final["outputs"]["input_dir"], "checkpoints.csv").read_text() == "scenario_id,cutoff_step\nT1,6\n"

    results = client.get(f"/v1/runs/{run_id}/results")
    assert results.status_code == 200
    body = results.json()
    assert body["advisory_only"] is True and body["needs_human_confirmation"] is True
    assert body["model"] == "physics_fallback" and body["models"] == ["physics_fallback"]
    assert body["fallback_used"] is True
    assert body["warnings"] == ["test warning from run_info"]
    assert body["top_risk"] == [dict(
        scenario_id="T1", cutoff_step=6, rank=1, cell_id="C0002", row=0, col=2, burning_now=0.1,
        affected_now=0.2, new_affected_3=0.3, new_affected_6=0.4, model="physics_fallback", assigned_unit="U1")]
    assert body["crew_plan"][0]["unit_id"] == "U1"
    assert body["crew_plan"][0]["treated_cells"] == ["C0002", "C0003"]
    assert body["checkpoints"][0]["fallback_reason"] == "FileNotFoundError"
    assert body["checkpoints"][0]["elapsed_seconds"] == 4.26 and body["checkpoints"][0]["units_sent"] == 1
    assert body["analysis"]["files"][0]["role"] == "Forecast times"
    assert body["analysis"]["routing"]["selection"] == "Fixed weighting"

    page = client.get(f"/v1/runs/{run_id}/map")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "Fireline" in page.text and 'id="runanalysis"' in page.text
    assert 'id="movecount"' not in page.text and "decisionButtons" not in page.text
    assert "http://" not in page.text and "https://" not in page.text


def test_json_base64_upload_is_accepted(tmp_path):
    client = make_client(tmp_path)
    payload = {"files": [{"name": "checkpoints.csv",
                          "content_b64": base64.b64encode(b"scenario_id,cutoff_step\nT1,6\n").decode()}]}
    r = client.post("/v1/runs", json=payload)
    assert r.status_code == 202
    assert wait_status(client, r.json()["run_id"])["state"] == "succeeded"


def test_bad_file_extension_is_rejected_with_clear_message(tmp_path):
    client = make_client(tmp_path)
    r = upload(client, "notes.exe", b"not a table")
    assert r.status_code == 415
    assert ".csv" in r.json()["detail"] and ".parquet" in r.json()["detail"]
    assert not any((tmp_path / "runs").iterdir()) if (tmp_path / "runs").exists() else True


def test_oversized_file_is_rejected(tmp_path):
    client = make_client(tmp_path)
    r = upload(client, "huge.csv", b"a" * (MAX_FILE_BYTES + 1))
    assert r.status_code == 413
    assert "10 MB" in r.json()["detail"] or str(MAX_FILE_BYTES) in r.json()["detail"]


def test_missing_files_and_bad_body_are_rejected(tmp_path):
    client = make_client(tmp_path)
    assert client.post("/v1/runs", json={"files": []}).status_code == 400
    assert client.post("/v1/runs", json={"files": [{"name": "a.csv",
                                                    "content_b64": "!!!not base64!!!"}]}).status_code == 400
    assert client.post("/v1/runs", content=b"x", headers={"content-type": "text/plain"}).status_code == 415
    r = client.post("/v1/runs", files={"unrelated": (None, "value")})
    assert r.status_code == 400
    assert "No files" in r.json()["detail"]


@pytest.mark.parametrize("name", ["../evil.csv", "sub/evil.csv", "sub\\evil.csv", "C:\\evil.csv",
                                  "/etc/evil.csv", "..\\evil.csv", "a..b.csv", "evil\x00.csv"])
def test_path_traversal_filenames_are_rejected(tmp_path, name):
    client = make_client(tmp_path)
    payload = {"files": [{"name": name, "content_b64": base64.b64encode(b"a,b\n1,2\n").decode()}]}
    r = client.post("/v1/runs", json=payload)
    assert r.status_code == 400
    assert "basename" in r.json()["detail"] or "Filename" in r.json()["detail"]
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def test_too_many_files_are_rejected(tmp_path):
    client = make_client(tmp_path)
    files = [("files", (f"t{i}.csv", b"a,b\n1,2\n", "text/csv")) for i in range(MAX_FILES + 1)]
    r = client.post("/v1/runs", files=files)
    assert r.status_code == 400 and "Too many files" in r.json()["detail"]


def test_unknown_run_id_is_404(tmp_path):
    client = make_client(tmp_path)
    assert client.get("/v1/runs/nope").status_code == 404
    assert client.get("/v1/runs/nope/results").status_code == 404
    assert client.get("/v1/runs/nope/map").status_code == 404


def test_concurrency_cap_and_unfinished_run_are_explicit(tmp_path):
    gate, started = threading.Event(), threading.Event()

    def slow_runner(data_dir, out_dir, progress):
        started.set()
        gate.wait(10)
        write_outputs(data_dir, out_dir)

    client = make_client(tmp_path, runner=slow_runner, max_concurrent=1)
    try:
        first = upload(client)
        assert first.status_code == 202
        assert started.wait(5)
        second = upload(client)
        assert second.status_code == 429
        assert "Too many runs" in second.json()["detail"]

        run_id = first.json()["run_id"]
        status = client.get(f"/v1/runs/{run_id}").json()
        assert status["state"] in ("queued", "running")
        assert status["outputs"] == {} and status["map_url"] is None
        assert client.get(f"/v1/runs/{run_id}/results").status_code == 409
        assert client.get(f"/v1/runs/{run_id}/map").status_code == 409
    finally:
        gate.set()
    assert wait_status(client, run_id)["state"] == "succeeded"


def test_failed_run_keeps_error_tail_and_cleans_up(tmp_path):
    def bad_runner(data_dir, out_dir, progress):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "forecasts.csv").write_text("partial", encoding="utf-8")
        raise RunFailed("ValueError: boom", "Traceback\nValueError: boom")

    client = make_client(tmp_path, runner=bad_runner)
    r = upload(client)
    assert r.status_code == 202
    run_id = r.json()["run_id"]
    final = wait_status(client, run_id)
    assert final["state"] == "failed"
    assert "ValueError: boom" in final["error"]
    assert final["outputs"] == {} and final["map_url"] is None and final["results_url"] is None
    assert not (tmp_path / "runs" / run_id).exists()  # cleaned up on failure
    assert client.get(f"/v1/runs/{run_id}/results").status_code == 409
    assert client.get(f"/v1/runs/{run_id}/map").status_code == 409


def test_missing_output_files_are_503(tmp_path):
    client = make_client(tmp_path)
    run_id = upload(client).json()["run_id"]
    assert wait_status(client, run_id)["state"] == "succeeded"
    out_dir = Path(client.get(f"/v1/runs/{run_id}").json()["outputs"]["run_dir"]) / "out"
    (out_dir / "top_risk.csv").unlink()
    r = client.get(f"/v1/runs/{run_id}/results")
    assert r.status_code == 503 and "top_risk.csv" in r.json()["detail"]
    (out_dir / "map.html").unlink()
    assert client.get(f"/v1/runs/{run_id}/map").status_code == 503


def test_broken_outputs_are_500_with_exception_class(tmp_path):
    client = make_client(tmp_path)
    run_id = upload(client).json()["run_id"]
    assert wait_status(client, run_id)["state"] == "succeeded"
    out_dir = Path(client.get(f"/v1/runs/{run_id}").json()["outputs"]["run_dir"]) / "out"
    (out_dir / "run_info.json").write_text("{broken", encoding="utf-8")
    r = client.get(f"/v1/runs/{run_id}/results")
    assert r.status_code == 500
    assert "JSONDecodeError" in r.json()["detail"]


def test_upload_page_is_served_locally(tmp_path):
    client = make_client(tmp_path)
    r = client.get("/")
    assert r.status_code == 200
    assert 'id="uploadform"' in r.text and 'id="runstate"' in r.text and 'id="runanalysis"' in r.text
    assert "No fire loaded." in r.text and "How it works" in r.text
    assert "Practice tool" not in r.text
    assert "http://" not in r.text and "https://" not in r.text


UI_STATUS_FIELDS = {"run_id", "state", "phase", "progress", "created_at", "started_at", "finished_at",
                    "elapsed_seconds", "warnings", "error", "map_url", "results_url", "status_url",
                    "advisory_only", "needs_human_confirmation"}


def test_status_has_every_field_the_page_uses(tmp_path):
    client = make_client(tmp_path)
    started = upload(client).json()
    assert UI_STATUS_FIELDS <= set(started)
    final = wait_status(client, started["run_id"])
    assert UI_STATUS_FIELDS <= set(final)
    assert final["phase"] == "done" and final["state"] == "succeeded"
    assert final["finished_at"] >= final["started_at"] >= final["created_at"]
    assert final["elapsed_seconds"] == round(final["finished_at"] - final["created_at"], 1) >= 0
    later = client.get(f"/v1/runs/{started['run_id']}").json()
    assert later["elapsed_seconds"] == final["elapsed_seconds"]  # the clock stops when the run finishes


def test_phase_moves_from_replay_to_map_while_running(tmp_path):
    in_replay, release_replay = threading.Event(), threading.Event()
    in_map, release_map = threading.Event(), threading.Event()

    def runner(data_dir, out_dir, progress):
        progress(1)
        in_replay.set()
        release_replay.wait(10)
        write_outputs(data_dir, out_dir)

    def builder(data_dir, out_dir, map_path):
        in_map.set()
        release_map.wait(10)
        fake_builder(data_dir, out_dir, map_path)

    client = make_client(tmp_path, runner=runner, builder=builder)
    run_id = upload(client).json()["run_id"]
    try:
        assert in_replay.wait(5)
        s = client.get(f"/v1/runs/{run_id}").json()
        assert (s["state"], s["phase"], s["progress"]["done"]) == ("running", "replay", 1)
        assert s["finished_at"] is None and s["error"] is None and s["map_url"] is None
        release_replay.set()
        assert in_map.wait(5)
        s = client.get(f"/v1/runs/{run_id}").json()
        assert (s["state"], s["phase"]) == ("running", "map")
        assert client.get(f"/v1/runs/{run_id}/results").status_code == 409
    finally:
        release_replay.set()
        release_map.set()
    assert wait_status(client, run_id)["phase"] == "done"


def test_failed_status_is_explicit_for_the_page(tmp_path):
    def bad_runner(data_dir, out_dir, progress):
        raise RunFailed("ValueError: boom", "Traceback\nValueError: boom")

    client = make_client(tmp_path, runner=bad_runner)
    final = wait_status(client, upload(client).json()["run_id"])
    assert (final["state"], final["phase"]) == ("failed", "failed")
    assert "ValueError: boom" in final["error"] and final["finished_at"] is not None
    assert final["results_url"] is None and final["map_url"] is None and final["warnings"] == []


def test_page_status_results_and_map_are_never_cached(tmp_path):
    client = make_client(tmp_path)
    assert client.get("/").headers["cache-control"] == "no-store"
    r = upload(client)
    assert r.headers["cache-control"] == "no-store"
    run_id = r.json()["run_id"]
    wait_status(client, run_id)
    for path in (f"/v1/runs/{run_id}", f"/v1/runs/{run_id}/results", f"/v1/runs/{run_id}/map"):
        assert client.get(path).headers["cache-control"] == "no-store", path


def test_served_page_and_run_map_stay_offline_with_the_new_ui(tmp_path):
    client = make_client(tmp_path)
    home = client.get("/").text
    for marker in ("Fireline", 'id="modelstatus"', 'id="filelist"', 'id="runbar"', 'id="runanalysis"',
                   "Fixed weighting", "How the forecast is made"):
        assert marker in home, marker
    assert "Practice tool" not in home
    run_id = upload(client).json()["run_id"]
    wait_status(client, run_id)
    page = client.get(f"/v1/runs/{run_id}/map").text
    assert 'id="celldetail"' in page and 'id="relaylist"' in page and "let D = {" in page
    for text in (home, page):
        assert "http://" not in text and "https://" not in text and "<link" not in text


def test_failed_replay_shows_the_reason_without_the_code_dump(tmp_path):
    from app.api.runs import replay_runner
    with pytest.raises(RunFailed) as failure:
        replay_runner(tmp_path, tmp_path / "out", lambda done: None)  # empty folder: replay fails
    shown = failure.value.tail
    assert shown.startswith("ValueError: No usable data")
    assert "Traceback" not in shown and str(ROOT) not in shown
