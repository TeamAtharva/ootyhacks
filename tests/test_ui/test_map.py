"""The offline map shows only what the replay produced. Made-up data. Issue #17."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app" / "ui"))
import build_map  # noqa: E402


@pytest.fixture
def run_dir(tmp_path):
    cells = [f"C{i:04d}" for i in range(4096)]
    pd.DataFrame(dict(scenario_id="</script>T1", cutoff_step=6, cell_id=cells, burning_now=0.1, affected_now=0.2,
                      new_affected_3=0.3, new_affected_6=0.4)).to_csv(tmp_path / "forecasts.csv", index=False)
    pd.DataFrame([dict(scenario_id="</script>T1", cutoff_step=6, unit_id="U1", from_cell="C0000", target_cell="C0130",
                       arrive_min=65.2, expected_cells=0.84)]).to_csv(tmp_path / "crew_plan.csv", index=False)
    (tmp_path / "run_info.json").write_text(json.dumps(
        [dict(scenario_id="</script>T1", cutoff_step=6, model="physics_fallback",
              fallback_reason="FileNotFoundError: C:/Users/someone/weights")]))
    pd.DataFrame([
        dict(scenario_id="</script>T1", cutoff_step=6, rank=1, cell_id="C0002", row=0, col=2,
             burning_now=0.1, affected_now=0.2, new_affected_3=0.3, new_affected_6=0.4,
             model="physics_fallback", assigned_unit="U1"),
        dict(scenario_id="</script>T1", cutoff_step=6, rank=2, cell_id="C0130", row=2, col=2,
             burning_now=0.0, affected_now=0.1, new_affected_3=0.1, new_affected_6=0.2,
             model="physics_fallback", assigned_unit=""),
    ]).to_csv(tmp_path / "top_risk.csv", index=False)
    return tmp_path


def test_values_come_from_the_run(run_dir):
    v = build_map.collect(run_dir)["views"][0]
    assert v["layers"]["new_affected_6"] == [0.4] * 4096
    assert v["crew"] == [{"unit": "U1", "from": 0, "to": 130, "arrive": 65, "cells": 0.8}]
    assert v["model"] == "physics_fallback" and v["fallback"] == "FileNotFoundError"


def test_missing_scores_and_readings_are_not_invented(run_dir):
    d = build_map.collect(run_dir)
    assert d["scores"] is None and d["views"][0]["readings"] is None


def test_page_is_offline_and_labelled(run_dir, tmp_path):
    build_map.build(run_dir, tmp_path / "map.html")
    page = (tmp_path / "map.html").read_text(encoding="utf-8")
    assert "not an operational forecast" in page and "need a person to approve" in page
    assert "http://" not in page and "https://" not in page
    assert "/*DATA*/" not in page and page.count("</script>") == 1


def test_top_risk_rows_come_from_run(run_dir):
    v = build_map.collect(run_dir)["views"][0]
    assert v["top_risk"] == [
        dict(rank=1, cell_id="C0002", row=0, col=2, burning_now=0.1, affected_now=0.2,
             new_affected_3=0.3, new_affected_6=0.4, model="physics_fallback", assigned_unit="U1"),
        dict(rank=2, cell_id="C0130", row=2, col=2, burning_now=0.0, affected_now=0.1,
             new_affected_3=0.1, new_affected_6=0.2, model="physics_fallback", assigned_unit=""),
    ]
    assert v["top_risk_note"] == ""


def test_missing_top_risk_is_noted_not_invented(run_dir):
    (run_dir / "top_risk.csv").unlink()
    v = build_map.collect(run_dir)["views"][0]
    assert v["top_risk"] == []
    assert "not available" in v["top_risk_note"].lower()


def test_generated_page_contains_top_risk_table(run_dir, tmp_path):
    build_map.build(run_dir, tmp_path / "map.html")
    page = (tmp_path / "map.html").read_text(encoding="utf-8")
    assert "Top risk cells (next 60 min)" in page and 'id="toprisk"' in page
    assert "top_risk.csv from replay.py" in page
    start = page.index("const D = ") + len("const D = ")
    end = page.index(", N = 64", start)
    data = json.loads(page[start:end])
    rows = data["views"][0]["top_risk"]
    assert [r["rank"] for r in rows] == [1, 2] and rows[0]["cell_id"] == "C0002"
    assert rows[0]["assigned_unit"] == "U1" and rows[1]["model"] == "physics_fallback"
    assert "http://" not in page and "https://" not in page
    assert page.count("</script>") == 1


def test_page_has_upload_form_and_offline_status_view(run_dir, tmp_path):
    build_map.build(run_dir, tmp_path / "map.html")
    page = (tmp_path / "map.html").read_text(encoding="utf-8")
    for marker in ('id="uploadform"', 'id="files"', 'id="runstate"', 'id="runprogress"',
                   'id="runwarnings"', 'id="resultmodel"', 'id="resulttoprisk"', 'id="resultplan"',
                   'id="resultmap"', "/v1/runs", "setTimeout"):
        assert marker in page, marker
    assert "if (D) initMap(); else initUpload();" in page
    assert "not an operational forecast" in page and "need a person to approve" in page
    assert "http://" not in page and "https://" not in page and "//cdn" not in page
    assert "src=\"http" not in page and "href=\"http" not in page


def test_template_without_data_shows_upload_mode():
    page = (Path(__file__).resolve().parents[2] / "app" / "ui" / "map.html").read_text(encoding="utf-8")
    assert "const D = /*DATA*/null" in page
    assert 'id="uploadpanel" hidden' in page and 'id="mapmain"' in page
    assert "accepted" not in page.lower() or ".csv" in page
    assert "http://" not in page and "https://" not in page


def test_satellite_section_is_labelled_and_separate(run_dir, tmp_path):
    build_map.build(run_dir, tmp_path / "map.html")
    page = (tmp_path / "map.html").read_text(encoding="utf-8")
    sat = json.loads(page.split("const D = ")[1].split(", N = 64")[0])["satellite"]
    assert "Not used in the PS1 forecast or the crew plan" in sat["label"]
    assert '<section id="satellite" hidden>' in page
    assert len(sat["tiles"]) == 3
    for t in sat["tiles"]:
        assert len(t["today"]) == len(t["next_day"]) == len(t["probability"]) == 64 * 64
        assert set(t["today"]) | set(t["next_day"]) <= {0, 1}
        assert all(0 <= p <= 1 for p in t["probability"])
    ev = json.loads((build_map.SATELLITE.parent / "ndws_eval.json").read_text(encoding="utf-8"))["metrics"]
    whole = sat["whole_test_pr_auc_new_fire"]
    assert whole["model"] == round(ev["seed0"]["pr_auc_spread"], 4)
    assert whole["fire_stays_put"] == round(ev["persistence"]["pr_auc_spread"], 4)


def test_map_still_builds_without_the_satellite_file(run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(build_map, "SATELLITE", tmp_path / "missing.json")
    before = build_map.collect(run_dir)
    assert before["satellite"] is None and before["views"]
