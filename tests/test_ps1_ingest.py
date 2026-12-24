"""Input files are found by their columns, whatever they are called or packed in."""
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app" / "ps1"))
import ingest  # noqa: E402

THERMAL = pd.DataFrame({"scenario_id": ["A"], "source_id": ["S"], "cell_id": ["C0001"], "event_step": [3],
                        "thermal_value": [0.9]})
WIND = pd.DataFrame({"scenario_id": ["A"], "event_step": [5], "wind_dir": [90], "windspeed": [4.0]})


def test_recognises_tables_under_any_name_and_skips_answers(tmp_path):
    THERMAL.to_csv(tmp_path / "drone (1).txt", sep="|", index=False)
    with zipfile.ZipFile(tmp_path / "stuff.zip", "w") as z:
        z.writestr("x/blow.csv", WIND.to_csv(index=False))
        z.writestr("calibration_truth.csv", THERMAL.to_csv(index=False))
    tables, warn = ingest.collect(tmp_path)
    assert len(tables["thermal_packets"]) == 1
    assert len(tables["weather_packets"]) == 1
    assert any("answers" in w for w in warn)


def test_excel_sheets_are_read(tmp_path):
    pytest.importorskip("openpyxl")
    with pd.ExcelWriter(tmp_path / "data.xlsx") as x:
        THERMAL.to_excel(x, sheet_name="one", index=False)
    assert len(ingest.collect(tmp_path)[0]["thermal_packets"]) == 1


def test_missing_checkpoints_and_terrain_are_filled_and_reported(tmp_path):
    THERMAL.to_csv(tmp_path / "a.csv", index=False)
    tables, warn = ingest.collect(tmp_path)
    tables = ingest.fill_required(tables, warn)
    assert tables["checkpoints"]["cutoff_step"].tolist() == [3]
    assert len(tables["terrain"]) == 4096
    assert any("terrain: not supplied" in w for w in warn)


def test_nothing_usable_is_refused(tmp_path):
    (tmp_path / "notes.csv").write_text("a,b\n1,2\n")
    tables, warn = ingest.collect(tmp_path)
    with pytest.raises(ValueError, match="No usable data"):
        ingest.fill_required(tables, warn)


def test_audit_records_file_roles_and_exclusions(tmp_path):
    import json
    import analysis
    THERMAL.to_csv(tmp_path / "sensor-dump.txt", sep="|", index=False)
    with zipfile.ZipFile(tmp_path / "stuff.zip", "w") as z:
        z.writestr("x/blow.csv", WIND.to_csv(index=False))
        z.writestr("calibration_truth.csv", THERMAL.to_csv(index=False))
    (tmp_path / "notes.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    audit = {}
    tables, _ = ingest.collect(tmp_path, audit=audit)
    records = {r["file"]: r for r in audit["files"]}
    assert records["sensor-dump.txt"]["table"] == "thermal_packets"
    assert records["sensor-dump.txt"]["method"] == "Column signatures"
    assert records["stuff.zip/x/blow.csv"]["table"] == "weather_packets"
    assert records["stuff.zip/calibration_truth.csv"]["table"] == ""
    assert "Answer data" in records["stuff.zip/calibration_truth.csv"]["reason"]
    assert records["notes.csv"]["table"] == ""
    summary = analysis.build(tables, audit, [{"model": "trained_blend"}])
    files = {f["file"]: f["role"] for f in summary["files"]}
    assert files["sensor-dump.txt"] == "Thermal readings" and files["notes.csv"] == "Not used"
    assert summary["routing"]["rows"][1]["model"] == "LightGBM"
    assert "Fixed weighting" in summary["routing"]["selection"]
    assert "U-Net re-ranker" in summary["routing"]["used"]
