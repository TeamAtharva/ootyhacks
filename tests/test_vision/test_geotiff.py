"""GeoTIFF upload: files built here, plus real dataset tiles saved as GeoTIFF when they are present."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("torch")
rasterio = pytest.importorskip("rasterio")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient  # noqa: E402
from rasterio.io import MemoryFile  # noqa: E402
from rasterio.transform import Affine  # noqa: E402

from app.api.main import create_app  # noqa: E402
from app.vision import tfrecord  # noqa: E402
from app.vision.geotiff import read_tiles  # noqa: E402
from app.vision.r5_unet import LAYERS, STATS, load_models, predict_batch  # noqa: E402

REAL = ROOT / "data" / "vision" / "ndws_tfrecord" / "first10.tfrecord"
NORTH_UP = Affine(1000, 0, 500_000, 0, -1000, 4_000_000)
SOUTH_UP = Affine(1000, 0, 500_000, 0, 1000, 3_936_000)
client = TestClient(create_app())


def layers(height=64, width=64, **changes):
    out = {n: np.full((height, width), STATS[n][2], "f4") for n in LAYERS}
    out["PrevFireMask"] = np.zeros((height, width), "f4")
    out["PrevFireMask"][10:13, 20:23] = 1
    out.update(changes)
    return {k: v for k, v in out.items() if v is not None}


def tif(bands, transform=NORTH_UP, crs="EPSG:32611", names=None, **profile):
    height, width = next(iter(bands.values())).shape
    with warnings.catch_warnings(), MemoryFile() as memory:
        warnings.simplefilter("ignore")
        with memory.open(driver="GTiff", height=height, width=width, count=len(bands),
                         dtype="float32", crs=crs, transform=transform, **profile) as dst:
            for i, (name, values) in enumerate(bands.items(), 1):
                dst.write(values, i)
                dst.set_band_description(i, names[i - 1] if names else name)
        return memory.read()


def send(data, name="fire.tif"):
    return client.post("/v1/satellite", files={"files": (name, data)})


def test_good_file_is_predicted_with_north_at_the_top():
    bands = layers(th=np.full((64, 64), 180, "f4"))
    for name in ("fire.tif", "FIRE.TIFF"):
        reply = send(tif(bands), name)
        assert reply.status_code == 200, reply.text
    out = reply.json()
    assert out["row_order"] == "north at the top"
    got = out["tiles"][0]
    want = predict_batch(load_models(), {n: bands[n][None] for n in LAYERS}, south_up=False)[0]
    assert np.allclose(np.reshape(got["probability"], (64, 64)), want, atol=1e-4)
    assert "next_day" not in got and got["burning_today"] == 9


def test_south_up_file_gives_the_same_tiles():
    bands = layers(elevation=np.arange(4096, dtype="f4").reshape(64, 64))
    a = read_tiles(tif(bands))
    b = read_tiles(tif({k: v[::-1] for k, v in bands.items()}, SOUTH_UP))
    assert all(np.array_equal(a[k], b[k]) for k in bands)


def test_band_order_is_free_and_tiles_run_left_to_right_then_down():
    ground = np.repeat(np.repeat(np.arange(6, dtype="f4").reshape(2, 3), 64, 0), 64, 1)
    bands = layers(128, 192, elevation=ground)
    got = read_tiles(tif(dict(reversed(bands.items()))))
    assert got["elevation"].shape == (6, 64, 64)
    assert got["elevation"][:, 0, 0].tolist() == [0, 1, 2, 3, 4, 5]


def test_degrees_at_one_kilometre_are_accepted():
    step = 1000 / 111_320
    assert read_tiles(tif(layers(), Affine(step, 0, 76, 0, -step, 12), "EPSG:4326"))


def test_unknown_fire_cells_stay_unknown():
    mask = np.zeros((64, 64), "f4")
    mask[0, 0] = -1
    got = read_tiles(tif(layers(PrevFireMask=mask), nodata=-1))
    assert got["PrevFireMask"][0, 0, 0] == -1


HOLE = np.zeros((64, 64), "f4")
HOLE[5, 5] = np.nan


@pytest.mark.parametrize("data, words", [
    (lambda: tif(layers(erc=None)), "missing layers: erc"),
    (lambda: tif(layers(), names=[""] * 12), "missing layers"),
    (lambda: tif(layers(), names=["erc"] * 12), "appears twice"),
    (lambda: tif(layers(65, 64)), "multiples of 64"),
    (lambda: tif(layers(), Affine(30, 0, 0, 0, -30, 0)), "cells must be 1 km"),
    (lambda: tif(layers(), Affine(1000, 5, 0, 5, -1000, 0)), "rotated"),
    (lambda: tif(layers(), crs=None), "no coordinate system"),
    (lambda: tif(layers(pr=HOLE)), "pr: 1 cells have no value"),
    (lambda: tif(layers(vs=np.full((64, 64), -9999, "f4")), nodata=-9999), "vs: 4096 cells"),
    (lambda: tif(layers(tmmx=np.full((64, 64), 30, "f4"))), "kelvin"),
    (lambda: tif(layers(64 * 21, 64), compress="deflate"), "the limit is 20"),
    (lambda: b"not a tif", "not a readable GeoTIFF"),
    (lambda: b"", "not a readable GeoTIFF"),
    (lambda: tif(layers())[:9000], ""),
])
def test_bad_files_are_refused_with_a_reason(data, words):
    reply = send(data())
    assert reply.status_code == 422, reply.text
    assert words in reply.json()["detail"]


def test_small_file_cannot_ask_for_a_lot_of_memory():
    huge = tif(layers(), tiled=True, blockxsize=2048, blockysize=2048, compress="deflate")
    assert len(huge) < 5 * 1024 * 1024
    assert "blocks are too large" in send(huge).json()["detail"]
    many = layers() | {f"extra{i}": np.zeros((64, 64), "f4") for i in range(30)}
    assert "bands, the limit is" in send(tif(many)).json()["detail"]
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), MemoryFile() as memory:
        with memory.open(driver="GTiff", width=64, height=64, count=1, dtype="float32",
                         crs="EPSG:32611", transform=NORTH_UP) as dst:
            dst.write(np.zeros((64, 64), "f4"), 1)
            dst.write_mask(np.full((64, 64), 255, "u1"))
        masked = memory.read()
    assert "internal mask" in send(masked).json()["detail"]


def test_normal_block_layouts_are_accepted():
    for profile in ({"tiled": True, "blockxsize": 256, "blockysize": 256},
                    {"tiled": True, "blockxsize": 512, "blockysize": 512, "interleave": "pixel"}, {}):
        assert set(read_tiles(tif(layers(64, 1280), **profile))) == set(LAYERS)


@pytest.mark.skipif(not REAL.is_file(), reason="real TFRecord slice is not on this computer")
def test_real_tile_gives_the_same_answer_in_both_formats():
    raw = tfrecord.read_tiles(REAL.read_bytes(), max_tiles=20)
    first = {k: v[0] for k, v in raw.items()}
    a = send(REAL.read_bytes(), "a.tfrecord").json()["tiles"][0]
    b = send(tif(first, SOUTH_UP)).json()["tiles"][0]
    flip = np.reshape(b["probability"], (64, 64))[::-1]
    assert np.allclose(np.reshape(a["probability"], (64, 64)), flip, atol=2e-4)
    assert a.get("pr_auc_new_fire") == pytest.approx(b.get("pr_auc_new_fire"), abs=2e-3)
