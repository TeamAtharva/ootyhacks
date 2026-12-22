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
