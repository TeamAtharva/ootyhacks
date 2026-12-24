"""The offline map shows only what the replay produced. Made-up data. Issue #17."""
import json
import re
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
    # this older crew_plan.csv has no depart_min or treated_cells: they stay empty, nothing is invented
    assert v["crew"] == [{"unit": "U1", "from": 0, "to": 130, "depart": None, "arrive": 65, "cells": 0.8,
                          "treated": []}]
    assert v["model"] == "physics_fallback" and v["fallback"] == "FileNotFoundError"
    assert v["seconds"] is None and v["units_sent"] is None


def test_missing_scores_and_readings_are_not_invented(run_dir):
    d = build_map.collect(run_dir)
    assert d["scores"] is None and d["views"][0]["readings"] is None


def test_page_is_offline_and_labelled(run_dir, tmp_path):
    build_map.build(run_dir, tmp_path / "map.html")
    page = (tmp_path / "map.html").read_text(encoding="utf-8")
    assert "Fireline" in page and "How it works" in page
    assert "Practice tool" not in page and "need a person to approve" not in page
    assert 'id="movecount"' not in page and "decisionButtons" not in page
    assert "http://" not in page and "https://" not in page
    assert "/*DATA*/" not in page and "/*ROUTING*/" not in page and page.count("</script>") == 1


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
    assert "Highest risk in the next 60 min" in page and 'id="toprisk"' in page
    assert "top_risk.csv from replay.py" in page
    start = page.index("let D = ") + len("let D = ")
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
                   'id="runwarnings"', 'id="runanalysis"', 'id="results"',
                   "/v1/runs", "renderPipeline", "setTimeout"):
        assert marker in page, marker
    assert "startScreens();" in page
    assert "Practice tool" not in page and "need a person to approve" not in page
    assert "http://" not in page and "https://" not in page and "//cdn" not in page
    assert "src=\"http" not in page and "href=\"http" not in page


def test_template_without_data_shows_empty_dashboard():
    page = (Path(__file__).resolve().parents[2] / "app" / "ui" / "map.html").read_text(encoding="utf-8")
    assert "let D = /*DATA*/null" in page and "const sample = /*EXAMPLE*/null" in page
    assert 'id="uploadpanel" hidden' in page and '<main id="mapmain" hidden>' in page
    assert "No fire loaded." in page and 'id="watch" hidden' in page
    assert "id=\"usefiles\" href=\"#run\" hidden" in page
    assert ".csv" in page and "http://" not in page and "https://" not in page


def test_forecast_steps_do_not_show_fake_numbers_without_data():
    page = TEMPLATE.read_text(encoding="utf-8")
    assert 'id="dataNotice" hidden' in page
    assert "No forecast data loaded." in page
    assert "This saved preview contains forecasts only." in page
    assert "Feature counts appear when forecast data is loaded" in page
    assert "67 facts about each cell" not in page
    assert "71 facts per cell" not in page
    assert 'for all 4,096 cells." :' not in page


def test_how_it_works_is_explanation_only():
    page = TEMPLATE.read_text(encoding="utf-8")
    nav = page.split('<nav id="nav" aria-label="How it works">', 1)[1].split("</nav>", 1)[0]
    assert "About" in nav and "Forecast steps" in nav
    assert "satellite" not in nav and "photo" not in nav
    how_start = page.index('<main id="how" hidden>')
    how_end = page.index("</main>", how_start)
    how_body = page[how_start:how_end]
    assert 'type="file"' not in how_body
    assert 'id="satellite"' not in how_body and 'id="photolink"' not in how_body
    # The separate tools are parked, hidden and unlinked until the upload/navigation update.
    parked = page[how_end:]
    assert '<section class="part" id="satellite" hidden>' in parked
    assert 'id="satform"' in parked and 'id="satfile"' in parked


def test_satellite_section_is_labelled_and_separate(run_dir, tmp_path):
    build_map.build(run_dir, tmp_path / "map.html")
    page = (tmp_path / "map.html").read_text(encoding="utf-8")
    sat = json.loads(page.split("let D = ")[1].split(", N = 64")[0])["satellite"]
    assert "Not used in the PS1 forecast or the crew plan" in sat["label"]
    assert '<section class="part" id="satellite" hidden>' in page
    assert len(sat["tiles"]) == 3
    for t in sat["tiles"]:
        assert len(t["today"]) == len(t["next_day"]) == len(t["probability"]) == 64 * 64
        assert set(t["today"]) | set(t["next_day"]) <= {0, 1}
        assert all(0 <= p <= 1 for p in t["probability"])
    ev = json.loads((build_map.SATELLITE.parent / "r5_eval.json").read_text(encoding="utf-8"))["metrics"]
    whole = sat["whole_test_pr_auc_new_fire"]
    assert whole["model"] == round(ev["average_of_five"]["pr_auc_spread"], 4)
    assert whole["fire_stays_put"] == round(ev["persistence"]["pr_auc_spread"], 4)


def test_map_still_builds_without_the_satellite_file(run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(build_map, "SATELLITE", tmp_path / "missing.json")
    before = build_map.collect(run_dir)
    assert before["satellite"] is None and before["views"]


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "app" / "ui" / "map.html"
MODEL_STATUS = [
    ("Physics spread model", "in use"),
    ("LightGBM + MLP + ExtraTrees ensemble", "in use"),
    ("U-Net re-ranker", "in use"),
    ("Rule-based crew planner", "in use"),
    ("YOLO26n photo check", "separate check, not used in the forecast"),
    ("SegFormer-B0 thermal image reader", "experimental, separate check"),
    ("Five-member U-Net satellite ensemble", "separate check, next-day forecast"),
    ("ResNet18 U-Net", "synthetic-only experiment, not connected"),
    ("ASUFM, eitanlebras U-Net, FirePFN", "not used (weights or time-scale mismatch)"),
]


def built_page(run_dir, tmp_path):
    build_map.build(run_dir, tmp_path / "map.html")
    return (tmp_path / "map.html").read_text(encoding="utf-8")


def model_status_rows(page):
    """(model, status) pairs from the static model-status table, tags stripped."""
    body = page.split('id="modelstatustable">', 1)[1].split("</table>", 1)[0]
    rows = re.findall(r"<tr><td>(.*?)</td><td>(.*?)</td></tr>", body)
    return [(re.sub(r"<[^>]+>", "", a), re.sub(r"<[^>]+>", "", b)) for a, b in rows]


def assert_offline(page):
    for bad in ("http://", "https://", 'src="//', "href=\"//", "<link", "@import", "url(", "@font-face"):
        assert bad not in page, bad


def test_crew_depart_and_treated_cells_come_from_run(run_dir):
    plan = pd.read_csv(run_dir / "crew_plan.csv")
    plan["depart_min"], plan["treated_cells"] = 60.0, "C0130 C0131"
    plan.to_csv(run_dir / "crew_plan.csv", index=False)
    info = json.loads((run_dir / "run_info.json").read_text())
    info[0].update(elapsed_seconds=4.257, units_sent=1)
    (run_dir / "run_info.json").write_text(json.dumps(info))
    v = build_map.collect(run_dir)["views"][0]
    assert v["crew"] == [{"unit": "U1", "from": 0, "to": 130, "depart": 60.0, "arrive": 65, "cells": 0.8,
                          "treated": ["C0130", "C0131"]}]
    assert v["seconds"] == 4.3 and v["units_sent"] == 1


def test_remapped_cell_ids_also_map_treated_cells(run_dir):
    forecasts = pd.read_csv(run_dir / "forecasts.csv")
    forecasts["cell_id"] = forecasts.cell_id.str.replace("C", "X", regex=False)
    forecasts.to_csv(run_dir / "forecasts.csv", index=False)
    plan = pd.read_csv(run_dir / "crew_plan.csv")
    plan["from_cell"], plan["target_cell"], plan["treated_cells"] = "X0000", "X0130", "X0130 X0131"
    plan.to_csv(run_dir / "crew_plan.csv", index=False)
    ids = [f"C{i:04d}" for i in range(4096)]
    pd.DataFrame({"cell_id": [c.replace("C", "X") for c in ids], "grid_id": ids}).to_csv(run_dir / "cells.csv", index=False)
    v = build_map.collect(run_dir)["views"][0]
    assert v["crew"][0]["to"] == 130 and v["crew"][0]["treated"] == ["C0130", "C0131"]


def test_home_screen_has_fireline_navigation_and_empty_state():
    page = TEMPLATE.read_text(encoding="utf-8")
    assert "<title>Fireline — Fire map</title>" in page
    assert 'href="#fire">Fire map</a><a href="#how">How it works</a>' in page
    assert "<h1>Fire map</h1>" in page
    for text in ("No fire loaded.", "Use my own files", "Watch the example"):
        assert text in page, text
    assert "Practice tool" not in page and "No live forecast or crew dispatch" not in page
    assert not re.search(r"\b(Approve|Reject)\b", page)
    assert_offline(page)


def test_model_status_panel_is_exactly_the_team_table(run_dir, tmp_path):
    for page in (TEMPLATE.read_text(encoding="utf-8"), built_page(run_dir, tmp_path)):
        assert model_status_rows(page) == MODEL_STATUS
        body = page.split('id="modelstatustable">', 1)[1].split("</table>", 1)[0]
        assert not re.search(r"\d\.\d", body), "no scores in the status table"
        assert not re.search(r"\bM[1-7]\b", body), "use architecture names, not internal model codes"


def test_upload_screen_has_file_list_validation_progress_and_summary():
    page = TEMPLATE.read_text(encoding="utf-8")
    for marker in ('id="dropzone"', 'id="filelist"', 'id="filetotals"', 'id="uploaderror"', 'id="clearfiles"',
                   ">Upload and run</button>", 'id="runbar"', 'id="runbarfill"', 'id="runphase"', 'id="runelapsed"',
                   'id="runerror"', 'id="results"', 'id="runanalysis"', 'id="maplink"', 'id="jsonlink"'):
        assert marker in page, marker
    assert "/results`" in page and "renderPipeline($(\"runanalysis\")" in page
    assert "id=\"resulttabs\"" not in page
    # client-side limits match the server's limits in app/api/runs.py
    pytest.importorskip("fastapi")
    sys.path.insert(0, str(ROOT))
    from app.api import runs
    assert runs.MAX_FILES == 200 and runs.MAX_FILE_BYTES == 50 * 1024 * 1024 and runs.MAX_TOTAL_BYTES == 100 * 1024 * 1024
    assert "MAX_FILE = 50 * 1024 * 1024, MAX_TOTAL = 100 * 1024 * 1024, MAX_COUNT = 200" in page
    assert "EXT = /\\.(csv|tsv|txt|json|jsonl|parquet|xlsx|pdf|png|jpg|jpeg|bmp|tif|tiff|zip)$/i" in page
    # polls once per second, stops on success or failure, never reuses another run's answers
    assert "setTimeout(() => poll(id), 1000)" in page and 'if (s.state === "failed")' in page
    assert 'if (s.state === "succeeded")' in page and "if (id !== current) return;" in page
    assert 'cache: "no-store"' in page


def test_page_has_every_section_and_keeps_its_labels(run_dir, tmp_path):
    page = built_page(run_dir, tmp_path)
    for section in ("live", "agents", "models", "stress", "crews", "satellite", "honest"):
        assert re.search(rf'<section class="(stage|part)" id="{section}"', page), section
    for tab, name in (("tabdetail", "Selected square"), ("tabtop", "Top risk"), ("tabplan", "Crew plan")):
        assert f'data-tab="{tab}" aria-controls="{tab}">{name}</button>' in page
    for marker in ('id="celldetail"', 'id="toprisk"', 'id="plan"', 'id="layer"', 'id="crew"', 'id="outline"',
                   'id="relaylist"', 'id="followfig"', 'id="journeyfig"', 'id="improvedtable"', 'id="heldmaps"',
                   'id="ganttfig"', 'id="evidence"', 'id="pipeline"', 'id="modelstatustable"',
                   'id="howtitle"', 'class="howbar"', 'id="stresslevels"', 'id="stressheadline"'):
        assert marker in page, marker
    assert "Inside the Fireline forecast" in page and "01 · Forecast steps" in page
    assert '<h3>Limitations</h3>' in page and 'id="caveats"' not in page
    assert not re.search(r"\b(Approve|Reject)\b", page) and "Practice tool" not in page
    assert "U-Net re-ranker" in page and "Multilayer perceptron (MLP)" in page
    assert "one fire that was also used for tuning" in page
    assert_offline(page)
    assert page.count("<script>") == 1 and page.count("</script>") == 1
    assert "/*EVIDENCE*/null" not in page and "/*DATA*/null" not in page


def test_script_only_uses_elements_that_exist_and_never_writes_html():
    page = TEMPLATE.read_text(encoding="utf-8")
    body, script = page.split("<script>")
    ids = re.findall(r'\bid="([^"]+)"', body)
    assert len(ids) == len(set(ids)), "two elements share an id"
    assert set(re.findall(r'\$\("([^"]+)"\)', script)) <= set(ids)
    assert "innerHTML" not in script and "insertAdjacentHTML" not in script


def test_top_risk_rows_feed_the_detail_panel():
    page = TEMPLATE.read_text(encoding="utf-8")
    assert "tr.onclick = () => select(i, true)" in page
    for label in ("Risk rank", "Assigned crew", "Burning now", "Newly affected within 60 min", "squareName"):
        assert label in page, label


def test_older_run_without_trace_or_input_shows_nothing_invented(run_dir):
    d = build_map.collect(run_dir)
    assert d["views"][0]["trace"] is None and d["views"][0]["intake"] is None
    assert all(d[k] is None for k in ("terrain", "units", "ignition", "held_out", "feature_gain"))


def test_intake_counts_add_up_on_known_damage(tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    from ps1_fixtures import make_tables
    import clean
    tables = make_tables(cutoffs=(6,))
    th = tables["thermal_packets"].astype({"thermal_value": float})
    seen = th.index[th.available_step <= 6]
    th.loc[seen[:5], "thermal_value"] = float("nan")          # five broken
    th.loc[seen[5:8], "thermal_unit"] = "pct"                 # three to convert
    th.loc[seen[5:8], "thermal_value"] *= 100
    tables["thermal_packets"] = pd.concat([th, th.loc[seen[10:14]]], ignore_index=True)  # four repeated
    k = build_map.intake(tables, clean.build_snapshot(tables, "TEST_A", 6))
    assert k["broken"] == 5 and k["repeats"] == 4 and k["converted"] == 3
    assert k["arrived"] == len(seen) + 4 and k["kept"] == k["arrived"] - 9
    assert k["waiting"] == int((th.event_step.eq(6) & th.available_step.gt(6)).sum()) > 0
    assert sum(k["by_step"][0]) == k["arrived"] and sum(k["by_step"][1]) == k["waiting"]
    assert sum(s["arrived"] for s in k["sources"]) == k["arrived"]
    assert sum(s["kept"] for s in k["sources"]) == k["kept"]


def test_truth_is_shown_only_for_the_exact_organizer_files(tmp_path):
    for name in ("calibration_truth.csv", "thermal_packets.csv"):
        (tmp_path / name).write_text("scenario_id\nCAL01\n")
    assert build_map.held_out(tmp_path) is None


def test_run_demo_can_still_label_an_earlier_map(run_dir, tmp_path):
    """run_demo.py finds this exact heading to mark a map from an earlier run."""
    sys.path.insert(0, str(ROOT))
    import run_demo
    out = tmp_path / "out"
    out.mkdir()
    build_map.build(run_dir, out / "map.html")
    page = (out / "map.html").read_text(encoding="utf-8")
    assert run_demo.TITLE in page
    old = run_demo.earlier_map(out)
    assert old is not None and run_demo.EARLIER in old.read_text(encoding="utf-8")
