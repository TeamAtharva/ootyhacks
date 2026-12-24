"""Schema and manifest contract tests for the Mission 01 six-patch data foundation (#19)."""
from app.data import manifest
from app.data.patches import PATCHES


def test_manifest_schema_and_decisions_cover_all_patches(tmp_path):
    built = manifest.build_manifest(data_root=tmp_path)
    assert built["manifest_version"] == manifest.VERSION
    assert set(built["patches"]) == set(PATCHES)
    assert len(built["schema"]["cells_columns"]) == 16
    assert len(built["schema"]["days_columns"]) == 35
    assert set(built["schema"]["cells_columns"]).isdisjoint({"place_km", "village"})
    assert "fire" in built["schema"]["days_columns"]
    for name, patch in built["patches"].items():
        assert patch["epsg"] == PATCHES[name].epsg
        assert patch["firms_country"] == PATCHES[name].firms_country
        assert patch["usable_decision"]
        assert patch["expected_years"] == list(range(2012, 2026))
        assert patch["gaps"]  # an empty data root must report explicit gaps, never invent coverage
    assert set(built["provenance_licensing"]) == {"firms", "dem", "worldcover", "weather", "osm", "fwi"}
    for source in built["provenance_licensing"].values():
        assert source["provenance"] and source["licence"]
