import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from rasterio.io import MemoryFile

from app.api.main import create_app
from app.vision.thermal import find_heat


def tiff(values, dtype="float32", count=1):
    with MemoryFile() as memory:
        with memory.open(driver="GTiff", width=values.shape[1], height=values.shape[0],
                         count=count, dtype=dtype) as dst:
            for band in range(1, count + 1):
                dst.write(values.astype(dtype), band)
        return memory.read()


def picture(hot_rows):
    values = np.full((64, 80), 20.0)
    values[10:10 + hot_rows, 5:15] = 300.0
    return values


@pytest.mark.filterwarnings("ignore")
def test_heat_is_found_and_boxed():
    out = find_heat(tiff(picture(3)))
    assert out["heat_found"] and out["hot_pixels"] == 30
    assert out["box"] == [5, 10, 14, 12] and out["highest_c"] == 300.0


@pytest.mark.filterwarnings("ignore")
def test_a_few_hot_pixels_are_not_reported():
    out = find_heat(tiff(picture(1)))
    assert not out["heat_found"] and out["box"] is None


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("data", [b"", b"not a tiff", tiff(picture(3), "uint8"),
                                  tiff(picture(3), count=3), tiff(np.full((8, 8), np.nan)),
                                  tiff(np.full((8, 8), 30000.0))])
def test_files_without_temperatures_are_refused(data):
    with pytest.raises(ValueError):
        find_heat(data)


@pytest.mark.filterwarnings("ignore")
def test_upload_route(tmp_path):
    client = TestClient(create_app(tmp_path))
    good = client.post("/v1/thermal", files={"file": ("a.tiff", tiff(picture(3)))})
    assert good.status_code == 200 and good.json()["heat_found"]
    assert good.headers["cache-control"] == "no-store"
    assert client.post("/v1/thermal", files={"file": ("a.gif", b"x")}).status_code == 415
    assert client.post("/v1/thermal", files={"file": ("a.tif", b"x")}).status_code == 422


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kind", ["JPEG", "PNG"])
def test_thermal_picture_route(tmp_path, monkeypatch, kind):
    from app.vision import m5_read

    class Fake:
        def run(self, _, feed):
            assert feed["x"].shape == (1, 3, 512, 640)
            z = np.full((1, 1, 512, 640), -10.0, np.float32)
            z[0, 0, 10:15, 20:25] = 10.0
            return [z]

    monkeypatch.setattr(m5_read, "_load", lambda: Fake())
    buffer = io.BytesIO()
    Image.new("L", (64, 48), 100).save(buffer, kind)
    client = TestClient(create_app(tmp_path))
    response = client.post("/v1/thermal", files={"file": (f"a.{kind.lower()}", buffer.getvalue())})
    assert response.status_code == 200 and response.json()["fire_found"]
    assert response.json()["fire_pixels"] == 25
    assert response.headers["cache-control"] == "no-store"
    assert client.post("/v1/thermal", files={"file": ("a.jpg", b"junk")}).status_code == 422
