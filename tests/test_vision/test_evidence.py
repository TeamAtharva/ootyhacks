"""Evidence contract shape, timestamps and uncertainty flags (synthetic fixture)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.vision.evidence import (  # noqa: E402
    SCHEMA_VERSION,
    FutureImageryError,
    build_vegetation_evidence,
    validate_evidence,
)

GRID = {"patch": "fixture", "crs": "EPSG:32643", "cell_size_m": 1000,
        "rows": 2, "cols": 2, "origin_x": 0, "origin_y": 2000}
PROV = {"provider": "fixture", "item_id": "TEST"}


def make_record(cutoff="2025-02-01T00:00:00Z"):
    ndvi = np.array([[0.5, np.nan], [np.nan, 1.5]], dtype=np.float32)
    evi = np.array([[0.2, np.nan], [0.1, 0.3]], dtype=np.float32)
    return build_vegetation_evidence(
        ndvi, evi,
        acquisition_time="2025-01-01T00:00:00Z",
        available_time="2025-01-20T00:00:00Z",
        cutoff=cutoff,
        provenance=PROV,
        grid=GRID,
    )


def test_evidence_contract_shape_and_flags():
    record = make_record()
    assert validate_evidence(record) is True
    assert record["schema_version"] == SCHEMA_VERSION
    assert record["evidence_type"] == "vegetation_fuel_context"
    assert record["external_dataset_only"] is True
    assert record["not_ps1_data"] is True
    assert record["fire_state_capable"] is False
    assert record["acquisition_time"] == "2025-01-01T00:00:00Z"
    assert record["available_time"] == "2025-01-20T00:00:00Z"
    assert record["cutoff"] == "2025-02-01T00:00:00Z"
    assert record["provenance"] == PROV
    assert len(record["cells"]) == 4

    by_pos = {(c["row"], c["col"]): c for c in record["cells"]}
    good = by_pos[(0, 0)]
    assert good["cell_id"] == "r0000c0000"
    assert good["valid"] is True and good["flags"] == []
    assert good["ndvi"] == pytest.approx(0.5)
    missing = by_pos[(0, 1)]
    assert missing["valid"] is False
    assert "no_data" in missing["flags"]
    assert missing["ndvi"] is None
    partial = by_pos[(1, 0)]
    assert partial["valid"] is True
    assert "ndvi_missing" in partial["flags"]
    out_of_range = by_pos[(1, 1)]
    assert out_of_range["valid"] is True
    assert "ndvi_out_of_expected_range" in out_of_range["flags"]

    unc = record["uncertainty"]
    assert unc["valid_cells"] == 3
    assert unc["total_cells"] == 4
    assert unc["valid_fraction"] == pytest.approx(0.75)
    assert unc["calibrated_probability"] is False
    assert isinstance(unc["flags"], list) and unc["flags"]
    assert "not PS1 CAL01 evidence" in record["disclaimer"]


def test_availability_after_cutoff_is_rejected():
    with pytest.raises(FutureImageryError, match="after cutoff"):
        make_record(cutoff="2025-01-10T00:00:00Z")


def test_invalid_inputs_and_validation():
    ndvi = np.zeros((2, 2), np.float32)
    with pytest.raises(ValueError, match="matching 2D"):
        build_vegetation_evidence(ndvi, np.zeros((3, 2), np.float32),
                                  acquisition_time="2025-01-01T00:00:00Z",
                                  available_time="2025-01-02T00:00:00Z", cutoff=None,
                                  provenance=PROV, grid=GRID)
    with pytest.raises(ValueError, match="does not match grid"):
        build_vegetation_evidence(np.zeros((3, 2), np.float32), np.zeros((3, 2), np.float32),
                                  acquisition_time="2025-01-01T00:00:00Z",
                                  available_time="2025-01-02T00:00:00Z", cutoff=None,
                                  provenance=PROV, grid=GRID)
    with pytest.raises(ValueError, match="provenance"):
        build_vegetation_evidence(ndvi, ndvi, acquisition_time="2025-01-01T00:00:00Z",
                                  available_time="2025-01-02T00:00:00Z", cutoff=None,
                                  provenance={}, grid=GRID)
    record = make_record()
    bad = dict(record)
    del bad["cells"]
    with pytest.raises(ValueError, match="missing keys"):
        validate_evidence(bad)
    bad2 = dict(record, not_ps1_data=False)
    with pytest.raises(ValueError, match="not_ps1_data"):
        validate_evidence(bad2)
    bad3 = dict(record, cutoff="2025-01-10T00:00:00Z")
    with pytest.raises(FutureImageryError):
        validate_evidence(bad3)
