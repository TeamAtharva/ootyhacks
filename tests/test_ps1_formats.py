"""Odd column names, odd cell names, latitude/longitude, PDF tables and heat pictures."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app" / "ps1"))
import formats  # noqa: E402
import ingest  # noqa: E402


def load(folder):
    tables, warn = ingest.collect(folder)
    return ingest.fill_required(tables, warn), warn


def test_units_in_names_typos_and_mapping_file(tmp_path):
    pd.DataFrame({"Scenario ID": ["A"], "Event Step": [2], "Wind Speed (km/h)": [36], "wind_from_dgr": [90]}).to_csv(
        tmp_path / "w.csv", index=False)
    pd.DataFrame({"scenario_id": ["A"], "source_id": ["S"], "zelle": ["C0001"], "event_step": [1],
                  "waerme": [0.8]}).to_csv(tmp_path / "t.csv", index=False)
    (tmp_path / "mapping.json").write_text(json.dumps({"zelle": "cell_id", "waerme": "thermal_value"}))
    tables, _ = load(tmp_path)
    assert tables["weather_packets"]["speed_unit"].tolist() == ["km/h"]
    assert "wind_from_deg" in tables["weather_packets"]
    assert tables["thermal_packets"]["cell_id"].tolist() == ["C0001"]


@pytest.mark.parametrize("cells", [["A1", "B1", "A2"], ["3_4", "3_5", "4_4"], ["north", "south", "east"]])
def test_unfamiliar_cell_names_get_positions(tmp_path, cells):
    pd.DataFrame({"scenario_id": "A", "source_id": "S", "cell_id": cells, "event_step": 1, "thermal_value": 0.9}
                 ).to_csv(tmp_path / "t.csv", index=False)
    tables, warn = load(tmp_path)
    ter = tables["terrain"]
    assert len(ter) == 3 and ter[["x_m", "y_m"]].notna().all(axis=None)
    assert not ter[["x_m", "y_m"]].duplicated().any()
    assert any("positions from" in w for w in warn)


def test_latitude_and_longitude_without_cell_ids(tmp_path):
    pd.DataFrame({"scenario_id": "A", "source_id": "S", "lat": [11.40, 11.401], "lon": [76.70, 76.70],
                  "event_step": 1, "thermal_value": 0.9}).to_csv(tmp_path / "t.csv", index=False)
    tables, _ = load(tmp_path)
    assert tables["thermal_packets"]["cell_id"].nunique() == 2
    assert tables["terrain"]["y_m"].max() > 0


def test_heat_picture(tmp_path):
    img = Image.new("L", (64, 64), 0)
    img.putpixel((0, 0), 255)
    img.save(tmp_path / "thermal_step_4.png")
    img.save(tmp_path / "holiday.png")
    tables, warn = load(tmp_path)
    th = tables["thermal_packets"]
    assert len(th) == 4096 and th.loc[th["thermal_value"].idxmax(), "cell_id"] == "C4032"  # top left = north west
    assert tables["checkpoints"]["cutoff_step"].tolist() == [4]
    assert any("holiday" in w and "not used" in w for w in warn)


def test_pdf_table(tmp_path, monkeypatch):
    class Page:
        def extract_tables(self):
            return [[["scenario_id", "source_id", "cell_id", "event_step", "thermal_value"],
                     ["A", "S", "C0001", "3", "0.9"]]]

    class Pdf:
        pages = [Page()]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    pdfplumber = pytest.importorskip("pdfplumber")
    monkeypatch.setattr(pdfplumber, "open", lambda _: Pdf())
    (tmp_path / "report.pdf").write_bytes(b"%PDF")
    tables, _ = load(tmp_path)
    assert tables["thermal_packets"]["thermal_value"].tolist() == [0.9]


def test_picture_is_laid_over_odd_cell_names():
    ids = [f"{chr(65 + c)}{r + 1}" for r in range(20) for c in range(20)]
    value = np.zeros((64, 64))
    value[0:8, 0:8] = 1.0
    picture = pd.DataFrame({"source_id": "IMAGE", "cell_id": [f"C{i:04d}" for i in range(4096)],
                            "scenario_id": "S1", "event_step": 1, "thermal_value": value.ravel()})
    tables = {"terrain": pd.DataFrame({"cell_id": ids}), "thermal_packets": picture}
    formats.positions(tables, [])
    thermal = tables["thermal_packets"].set_index("cell_id")
    assert len(thermal) == 400
    assert thermal.loc["A1", "thermal_value"] == 1.0
    assert thermal.loc["T20", "thermal_value"] == 0.0
