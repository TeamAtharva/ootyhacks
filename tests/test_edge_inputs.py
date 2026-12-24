"""Edge cases for what a judge might upload."""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app" / "ps1"))
import adapt  # noqa: E402
import clean  # noqa: E402
import formats  # noqa: E402
import ingest  # noqa: E402


def cols(names, mapping=None):
    warn = []
    df = pd.DataFrame([[1] * len(names)], columns=names)
    return formats.clean_columns(df, "t", mapping or {}, warn), warn


@pytest.mark.parametrize("raw,want", [
    ("Cell ID", "cell_id"), ("cellId", "cell_id"), ("CELL_ID", "cell_id"),
    ("cell-id", "cell_id"), (" cell_id ", "cell_id"), ("Cell.Id", "cell_id"),
    ("eventStep", "event_step"), ("Wind Speed", "wind_speed"),
    ("Fuel Density", "fuel_density"), ("thermalValue", "thermal_value"),
])
def test_column_spellings(raw, want):
    df, _ = cols([raw])
    assert want in df.columns


@pytest.mark.parametrize("raw,column,unit,spelling", [
    ("wind_speed_kmh", "wind_speed", "speed_unit", "km/h"),
    ("wind_speed_mph", "wind_speed", "speed_unit", "mph"),
    ("Wind Speed (km/h)", "wind_speed", "speed_unit", None),
    ("wind_speed [knots]", "wind_speed", "speed_unit", None),
    ("elevation_ft", "elevation", "elevation_unit", "ft"),
    ("Elevation (m)", "elevation", "elevation_unit", None),
    ("thermal_value_pct", "thermal_value", "thermal_unit", None),
])
def test_units_in_column_names(raw, column, unit, spelling):
    df, _ = cols([raw])
    assert column in df.columns and unit in df.columns
    if spelling:
        assert df[unit].iloc[0] == spelling


def test_mapping_wins():
    df, _ = cols(["Temp C"], {"temp c": "thermal_value"})
    assert "thermal_value" in df.columns


def test_typo_is_fixed_and_reported():
    df, warn = cols(["elevaton"])
    assert "elevation" in df.columns and warn


def test_short_name_is_not_guessed():
    df, _ = cols(["cel"])
    assert "cel" in df.columns


def test_duplicate_columns_do_not_stay_double():
    df, _ = cols(["cell_id", "Cell ID"])
    assert list(df.columns).count("cell_id") == 1


@pytest.mark.parametrize("name", ["heat2.png", "thermal_hot2.png", "heatmap_set3.png", "infrared_part4.png"])
def test_digits_in_a_word_are_not_a_step(name):
    """'heat2' means the second heat picture, not time step 2."""
    out = formats.heat_image(name, png(), [])
    assert out is not None and pd.isna(out["event_step"].iloc[0])


@pytest.mark.parametrize("name,step", [
    ("heat_step3.png", 3), ("thermal-t-4.png", 4), ("ir_step_12.png", 12),
    ("heat_30min.png", 3), ("heat_25_min.png", 3), ("thermal_t0.png", 0),
])
def test_step_from_picture_name(name, step):
    out = formats.heat_image(name, png(), [])
    assert int(out["event_step"].iloc[0]) == step


def png(size=(10, 10), value=200):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("L", size, value).save(buf, "PNG")
    return buf.getvalue()


@pytest.mark.parametrize("name", ["cat.png", "map.jpg", "first_map.png"])
def test_other_pictures_are_not_read(name):
    warn = []
    assert formats.heat_image(name, png(), warn) is None and warn


def test_heat_picture_has_every_cell_and_sane_values():
    out = formats.heat_image("heat.png", png(value=255), [])
    assert len(out) == 4096 and out["thermal_value"].between(0, 1).all()


def test_broken_picture_is_an_error_not_a_crash():
    with pytest.raises((ValueError, OSError)):
        formats.heat_image("heat.png", b"not a picture", [])


@pytest.mark.parametrize("ids", [
    ["R0C0", "R0C1", "R1C0", "R1C1"], ["0,0", "0,1", "1,0", "1,1"],
    ["r1_c1", "r1_c2", "r2_c1", "r2_c2"], ["A1", "A2", "B1", "B2"],
])
def test_cell_id_styles_give_a_square(ids):
    rows, columns, _ = formats._row_col(pd.Series(ids))
    assert len({(r, c) for r, c in zip(rows, columns)}) == 4


def put(tmp_path, name, text):
    p = tmp_path / name
    p.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return p


@pytest.mark.parametrize("name,text", [
    ("a.csv", "cell_id,event_step,thermal_value\nC0000,0,0.9\n"),
    ("a.tsv", "cell_id\tevent_step\tthermal_value\nC0000\t0\t0.9\n"),
    ("a.txt", "cell_id;event_step;thermal_value\nC0000;0;0.9\n"),
    ("a.txt", "cell_id|event_step|thermal_value\nC0000|0|0.9\n"),
    ("a.csv", "\ufeffcell_id,event_step,thermal_value\r\nC0000,0,0.9\r\n"),
    ("a.json", json.dumps([{"cell_id": "C0000", "event_step": 0, "thermal_value": 0.9}])),
    ("a.jsonl", '{"cell_id": "C0000", "event_step": 0, "thermal_value": 0.9}\n'),
])
def test_one_thermal_table_in_each_format(tmp_path, name, text):
    put(tmp_path, name, text)
    tables, _ = ingest.collect(tmp_path)
    assert len(tables["thermal_packets"]) == 1


def test_latin1_text_does_not_crash(tmp_path):
    put(tmp_path, "a.csv", "cell_id,event_step,thermal_value,note\nC0000,0,0.9,caf\xe9\n".encode("latin-1"))
    ingest.collect(tmp_path)


@pytest.mark.parametrize("name,data", [
    ("empty.csv", b""), ("header.csv", b"cell_id,event_step,thermal_value\n"),
    ("bad.json", b"{not json"), ("bad.parquet", b"nope"), ("bad.xlsx", b"nope"),
    ("bad.pdf", b"nope"), ("bad.zip", b"nope"), ("noise.bin", bytes(range(256))),
    ("notes.md", b"# hello"), ("scalar.json", b"5"), ("strings.json", b'["a","b"]'),
    ("nested.json", b'{"a": {"b": 1}}'), ("null.json", b"null"),
])
def test_bad_file_beside_good_file(tmp_path, name, data):
    put(tmp_path, name, data)
    put(tmp_path, "good.csv", "cell_id,event_step,thermal_value\nC0000,0,0.9\n")
    tables, _ = ingest.collect(tmp_path)
    assert len(tables["thermal_packets"]) >= 1


@pytest.mark.parametrize("text", ["[1,2]", '"x"', "5", "{bad", "null"])
def test_bad_mapping_file_is_ignored_with_a_warning(tmp_path, text):
    put(tmp_path, "mapping.json", text)
    put(tmp_path, "good.csv", "cell_id,event_step,thermal_value\nC0000,0,0.9\n")
    tables, warn = ingest.collect(tmp_path)
    assert len(tables["thermal_packets"]) == 1 and any("mapping" in w for w in warn)


def test_truth_file_is_not_read(tmp_path):
    put(tmp_path, "x_truth.csv", "cell_id,event_step,thermal_value\nC0000,0,0.9\n")
    put(tmp_path, "good.csv", "cell_id,event_step,thermal_value\nC0001,0,0.9\n")
    tables, _ = ingest.collect(tmp_path)
    assert list(tables["thermal_packets"]["cell_id"]) == ["C0001"]


def test_zip_with_parent_paths_stays_inside(tmp_path):
    work = tmp_path / "up"
    work.mkdir()
    with zipfile.ZipFile(work / "a.zip", "w") as z:
        z.writestr("../../escape.csv", "cell_id,event_step,thermal_value\nC0000,0,0.9\n")
    try:
        ingest.collect(work)
    except ValueError:
        pass
    assert not (tmp_path / "escape.csv").exists()
    assert not (tmp_path.parent / "escape.csv").exists()


def test_nothing_usable_says_so(tmp_path):
    put(tmp_path, "a.csv", "x,y\n1,2\n")
    with pytest.raises(ValueError, match="No usable data"):
        tables, warn = ingest.collect(tmp_path)
        ingest.fill_required(tables, warn)


def thermal(**kw):
    row = dict(scenario_id="S", source_id="A", cell_id="C0000", event_step=0,
               available_step=0, thermal_value=0.9, thermal_unit="fraction", quality_hint=1.0)
    row.update(kw)
    return pd.DataFrame([row])


@pytest.mark.parametrize("value,unit,kept", [
    (0.0, "fraction", 1), (1.0, "fraction", 1), (50, "pct", 1), (-0.1, "fraction", 0),
    (1.5, "fraction", 0), (101, "pct", 0), (np.nan, "fraction", 0), (np.inf, "fraction", 0),
])
def test_thermal_range(value, unit, kept):
    assert len(clean.clean_thermal(thermal(thermal_value=value, thermal_unit=unit))) == kept


def test_repeated_packet_counts_once():
    assert len(clean.clean_thermal(pd.concat([thermal(), thermal()]))) == 1


def test_late_packet_is_hidden():
    assert len(clean.visible(thermal(available_step=5), 3)) == 0


def weather(**kw):
    row = dict(scenario_id="S", station_id="W", event_step=0, available_step=0,
               wind_speed=3.0, speed_unit="m/s", wind_from_deg=90.0)
    row.update(kw)
    return pd.DataFrame([row])


@pytest.mark.parametrize("kw,kept", [
    ({}, 1), ({"speed_unit": "km/h"}, 1), ({"wind_from_deg": 0}, 1), ({"wind_from_deg": 360}, 1),
    ({"wind_from_deg": -1}, 0), ({"wind_from_deg": 361}, 0), ({"wind_speed": -1}, 0),
    ({"wind_speed": 1000}, 0), ({"wind_speed": np.nan}, 0), ({"speed_unit": "furlongs"}, 0),
])
def test_weather_range(kw, kept):
    assert len(clean.clean_weather(weather(**kw))) == kept


def terrain(n=4):
    return pd.DataFrame(dict(x_m=[0, 100, 0, 100][:n], y_m=[0, 0, 100, 100][:n]))


def base_tables(**over):
    t = {
        "thermal_packets": pd.DataFrame(dict(scenario_id=["S"], cell_id=["C0000"], event_step=[0], thermal_value=[0.9])),
        "weather_packets": pd.DataFrame(dict(scenario_id=["S"], event_step=[0], wind_speed=[3.0], wind_from_deg=[90])),
        "terrain": pd.DataFrame(dict(cell_id=["C0000", "C0001", "C0064", "C0065"])),
        "checkpoints": pd.DataFrame(dict(scenario_id=["S"], cutoff_step=[0])),
    }
    t.update(over)
    return t


@pytest.mark.parametrize("missing", ["terrain", "checkpoints"])
def test_required_tables_are_named(missing):
    t = base_tables()
    del t[missing]
    with pytest.raises(ValueError, match=missing):
        adapt.adapt(t)


def test_minimal_tables_adapt():
    out = adapt.adapt(base_tables())[0]
    assert len(out["terrain"]) == 4096


def test_position_clash_is_refused():
    with pytest.raises(ValueError):
        adapt.adapt(base_tables(terrain=pd.DataFrame(dict(cell_id=["a", "b"], x_m=[0, 0], y_m=[0, 0]))))


def test_too_large_grid_is_refused():
    t = pd.DataFrame(dict(cell_id=[f"a{i}" for i in range(65)], x_m=[100 * i for i in range(65)], y_m=[0] * 65))
    with pytest.raises(ValueError, match="64x64"):
        adapt.adapt(base_tables(terrain=t))


def test_empty_thermal_without_ignition_says_so():
    t = base_tables()
    t["thermal_packets"] = t["thermal_packets"].iloc[0:0]
    with pytest.raises(ValueError):
        adapt.adapt(t)


@pytest.mark.parametrize("step", [-1, 1001])
def test_checkpoint_out_of_range(step):
    with pytest.raises(ValueError):
        clean.build_snapshot(adapt.adapt(base_tables())[0], "nope", step)


def tiff(mode, value):
    from PIL import Image
    buf = io.BytesIO()
    Image.new(mode, (10, 10), value).save(buf, "TIFF")
    return buf.getvalue()


@pytest.mark.parametrize("name,mode,value,expected", [
    ("thermal.tif", "L", 255, 1.0), ("heat.tiff", "RGB", (255, 255, 255), 1.0), ("thermal_f.tif", "F", 0.5, 0.5),
])
def test_tiff_heat_picture_is_read(name, mode, value, expected):
    out = formats.heat_image(name, tiff(mode, value), [])
    assert len(out) == 4096 and out["thermal_value"].iloc[0] == expected


@pytest.mark.parametrize("mode,value", [("F", 310.0), ("I;16", 40000)])
def test_tiff_with_unknown_scale_is_refused(mode, value):
    with pytest.raises(ValueError):
        formats.heat_image("thermal.tif", tiff(mode, value), [])


def test_tiff_with_huge_declared_tiles_is_refused():
    from PIL import Image
    out = io.BytesIO()
    Image.new("L", (64, 64)).save(out, "TIFF", tiffinfo={322: 65536, 323: 65536})
    img = Image.open(io.BytesIO(out.getvalue()))
    img.tag_v2[322], img.tag_v2[323] = 65536, 65536
    with pytest.raises(ValueError, match="tiles are too large"):
        formats._check_tiff_storage(img)
