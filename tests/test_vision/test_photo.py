"""Photo fire and smoke check: shape of the answer, box limits and refusals."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api.main import create_app
from app.vision import photo

pytest.importorskip("onnxruntime")


def jpeg(size=(640, 480)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (40, 90, 40)).save(buffer, "JPEG")
    return buffer.getvalue()


def test_plain_green_picture_has_nothing():
    result = photo.find_fire_smoke(jpeg())
    assert result["size"] == [640, 480]
    assert not result["fire"]["found"] and not result["smoke"]["found"]
    assert result["fire"]["box"] is None and result["smoke"]["box"] is None


def test_box_is_mapped_back_to_the_picture(monkeypatch):
    class Fake:
        def run(self, _, feed):
            out = np.zeros((1, 6, 2), np.float32)
            out[0, :, 1] = [208, 208, 416, 416, 0.0, 0.9]
            return [out]

    monkeypatch.setattr(photo, "_load", lambda: Fake())
    result = photo.find_fire_smoke(jpeg((832, 416)))
    assert result["fire"] == {"found": True, "score": 0.9, "cut": 0.25, "box": [0, 0, 832, 416]}
    assert not result["smoke"]["found"]


@pytest.mark.parametrize("data", [b"", b"not a picture", jpeg()[:40]])
def test_bad_bytes_are_refused(data):
    with pytest.raises(ValueError):
        photo.find_fire_smoke(data)


def test_route(tmp_path):
    client = TestClient(create_app(tmp_path))
    good = client.post("/v1/photo", files={"file": ("a.jpg", jpeg(), "image/jpeg")})
    assert good.status_code == 200 and good.headers["cache-control"] == "no-store"
    assert client.post("/v1/photo", files={"file": ("a.gif", jpeg(), "image/gif")}).status_code == 415
    assert client.post("/v1/photo", files={"file": ("a.jpg", b"junk", "image/jpeg")}).status_code == 422
    assert client.get("/photo").status_code == 200
