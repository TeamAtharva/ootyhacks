"""CPU-safe MODIS reader fixture tests: cutoff/no-leakage, scale/nodata, evidence."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")
rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402
from rasterio.warp import transform_bounds  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.vision.evidence import FutureImageryError, validate_evidence  # noqa: E402
from app.vision import modis  # noqa: E402

SINU = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs"


def _write_sinu_tif(path, raw, nodata=-3000, pixel_m=2500.0):
    grid = modis.grid_for("nilgiris")
    west, south, east, north = transform_bounds(grid["crs"], SINU, *grid["bounds"])
    width = int(np.ceil((east - west) / pixel_m))
    height = int(np.ceil((north - south) / pixel_m))
    data = np.full((height, width), raw, dtype=np.int16)
    if width > 2 and height > 2:
        data[0, 0] = nodata
        data[-1, -1] = nodata
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "int16",
        "crs": SINU,
        "transform": from_origin(west, north, pixel_m, pixel_m),
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)


def make_modis_dir(tmp_path, cutoff_after="2025-02-01T00:00:00Z"):
    early_id = "MOD13Q1.A2025001.h25v07.061.2025001010000"
    late_id = "MOD13Q1.A2025100.h25v07.061.2025105010000"
    files = {
        "250m_16_days_NDVI": ("early_ndvi.tif", early_id),
        "250m_16_days_EVI": ("early_evi.tif", early_id),
    }
    _write_sinu_tif(tmp_path / files["250m_16_days_NDVI"][0], 5000)
    _write_sinu_tif(tmp_path / files["250m_16_days_EVI"][0], 2500)
    _write_sinu_tif(tmp_path / "late_ndvi.tif", 7000)
    _write_sinu_tif(tmp_path / "late_evi.tif", 3500)
    manifest = {}
    for asset, (filename, iid) in files.items():
        manifest[filename] = {
            "item_id": iid,
            "asset": asset,
            "datetime": "2025-01-01T00:00:00Z",
            "href": f"https://example.invalid/{filename}",
            "scale": 0.0001,
            "offset": 0.0,
        }
    for asset, filename in (("250m_16_days_NDVI", "late_ndvi.tif"),
                            ("250m_16_days_EVI", "late_evi.tif")):
        manifest[filename] = {
            "item_id": late_id,
            "asset": asset,
            "datetime": "2025-04-10T00:00:00Z",
            "href": f"https://example.invalid/{filename}",
            "scale": 0.0001,
            "offset": 0.0,
        }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


def test_production_time_parses_real_item_id_format():
    got = modis.production_time("MOD13Q1.A2011353.h25v07.061.2021201182024")
    assert got == datetime(2021, 7, 20, 18, 20, 24, tzinfo=timezone.utc)
    assert modis.production_time("not-a-modis-id") is None


def test_cutoff_rejects_future_availability(tmp_path):
    modis_dir = make_modis_dir(tmp_path)
    items = modis.load_items(modis_dir)
    assert len(items) == 2
    early, late = items
    assert early["acquisition_time"] < early["available_time"]
    assert early["availability_basis"] == "item_id_production_timestamp"
    available, rejected = modis.select_available(items, "2025-02-01T00:00:00Z")
    assert [it["item_id"] for it in available] == [early["item_id"]]
    assert [it["item_id"] for it in rejected] == [late["item_id"]]
    with pytest.raises(FutureImageryError, match="after cutoff"):
        modis.read_item(modis_dir, late, "2025-02-01T00:00:00Z")
    with pytest.raises(ValueError, match="no MODIS"):
        modis.build_check(modis_dir, "2025-01-01T00:30:00Z")


def test_scale_nodata_and_sinusoidal_reprojection(tmp_path):
    modis_dir = make_modis_dir(tmp_path)
    grid = modis.grid_for("nilgiris")
    assert grid["crs"] == "EPSG:32643"
    assert (grid["rows"], grid["cols"]) == (98, 129)
    ndvi = modis.read_raster(modis_dir / "early_ndvi.tif", grid)
    evi = modis.read_raster(modis_dir / "early_evi.tif", grid)
    assert ndvi.shape == (98, 129)
    finite = np.isfinite(ndvi)
    assert finite.sum() > 1000 and finite.sum() < ndvi.size
    assert np.allclose(ndvi[finite], 0.5, atol=1e-4)
    assert np.allclose(evi[np.isfinite(evi)], 0.25, atol=1e-4)
    # Nodata corners must not leak as scaled values.
    assert not np.isclose(ndvi[finite], -0.3).any()


def test_build_check_evidence_contract_and_labels(tmp_path):
    modis_dir = make_modis_dir(tmp_path)
    record = modis.build_check(modis_dir, "2025-02-01T00:00:00Z")
    assert validate_evidence(record) is True
    assert record["external_dataset_only"] is True
    assert record["not_ps1_data"] is True
    assert record["evidence_type"] == "vegetation_fuel_context"
    assert record["fire_state_capable"] is False
    assert record["supports_10min_fire_state"] is False
    assert record["acquisition_time"] == "2025-01-01T00:00:00Z"
    assert record["available_time"] == "2025-01-01T01:00:00Z"
    assert record["cutoff"] == "2025-02-01T00:00:00Z"
    check = record["check"]
    assert check["no_leakage_past_cutoff"] is True
    assert check["items_available_at_cutoff"] == 1
    assert check["items_rejected_after_cutoff"] == 1
    assert check["can_support_10min_fire_state"] is False
    assert "not PS1 CAL01 evidence" in check["label"]
    assert record["grid"]["crs"] == "EPSG:32643"
    assert len(record["cells"]) == 98 * 129
    assert any("no_data" in cell["flags"] for cell in record["cells"])


def test_series_respects_cutoff_and_has_context_anomalies(tmp_path):
    modis_dir = make_modis_dir(tmp_path)
    record = modis.build_series(modis_dir, "2025-05-01T00:00:00Z", fire_label_root=tmp_path)
    assert record["external_dataset_only"] is True
    assert record["not_ps1_data"] is True
    assert record["not_ps1_cal01_evidence"] is True
    assert record["evidence_type"] == "vegetation_fuel_context"
    assert record["fire_detection_capable"] is False
    assert record["supports_10min_fire_state"] is False
    summary = record["summary"]
    assert summary["items_in_manifest"] == 2
    assert summary["items_available_at_cutoff"] == 2
    assert summary["items_rejected_after_cutoff"] == 0
    assert summary["no_leakage_past_cutoff"] is True
    assert "not PS1 CAL01 evidence" in record["disclaimer"]
    assert len(record["series"]) == 2
    for row in record["series"]:
        assert row["available_time"] <= record["requested_cutoff"]
        assert row["acquisition_time"]
    assert len(record["per_cell"]) == 98 * 129
    first = record["per_cell"][0]
    for key in ("cell_id", "row", "col", "ndvi_mean", "ndvi_std", "ndvi_latest",
                "ndvi_anomaly_z", "evi_mean", "evi_latest", "evi_anomaly_z",
                "valid", "flags"):
        assert key in first
    assert record["fires_comparison"]["status"] == "unavailable"
    assert "no labels" in record["fires_comparison"]["reason"]


def test_series_rejects_future_items_at_earlier_cutoff(tmp_path):
    modis_dir = make_modis_dir(tmp_path)
    record = modis.build_series(modis_dir, "2025-02-01T00:00:00Z", fire_label_root=tmp_path)
    summary = record["summary"]
    assert summary["items_available_at_cutoff"] == 1
    assert summary["items_rejected_after_cutoff"] == 1
    assert summary["no_leakage_past_cutoff"] is True
    assert len(record["series"]) == 1
    assert record["series"][0]["available_time"] <= record["requested_cutoff"]
    assert record["series"][0]["item_id"] == "MOD13Q1.A2025001.h25v07.061.2025001010000"
    # One observation is not enough for a descriptive anomaly z-score.
    assert all(cell["ndvi_anomaly_z"] is None for cell in record["per_cell"])
    assert any("anomaly_unavailable" in cell["flags"] for cell in record["per_cell"])
    assert any("insufficient_history" in cell["flags"] for cell in record["per_cell"])
    assert any(cell["valid"] for cell in record["per_cell"])
