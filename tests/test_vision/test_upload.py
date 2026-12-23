"""Live satellite upload: made-up TFRecords, plus an exact check on real records when they are present."""
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient  # noqa: E402

from app.api.main import create_app  # noqa: E402
from app.vision import upload  # noqa: E402
from app.vision.r5_unet import LAYERS, STATS, load_models, predict_batch  # noqa: E402
from app.vision.tfrecord import masked_crc, read_tiles  # noqa: E402

REAL = ROOT / "data" / "vision" / "ndws_tfrecord" / "first10.tfrecord"
client = TestClient(create_app())


def varint(n):
    out = b""
    while n > 127:
        out += bytes([n & 127 | 128])
        n >>= 7
    return out + bytes([n])


def field(number, body):
    return varint(number << 3 | 2) + varint(len(body)) + body


def record(layers):
    entries = b"".join(
        field(1, field(1, name.encode()) + field(2, field(2, field(1, np.asarray(v, "<f4").tobytes()))))
        for name, v in layers.items())
    body = field(1, entries)
    head = struct.pack("<Q", len(body))
    return head + struct.pack("<I", masked_crc(head)) + body + struct.pack("<I", masked_crc(body))


def tile(**changes):
    layers = {name: np.full((64, 64), STATS[name][2], "f4") for name in LAYERS}
    fire = np.zeros((64, 64), "f4")
    fire[30:33, 30:33] = 1
    after = np.zeros((64, 64), "f4")
    after[30:35, 30:35] = 1
    layers.update(PrevFireMask=fire, FireMask=after)
    layers.update(changes)
    return {k: v for k, v in layers.items() if v is not None}


def send(data, name="fire.tfrecord"):
    return client.post("/v1/satellite", files={"files": (name, data)})


def test_good_file_returns_the_model_output_and_keeps_row_order():
    data = record(tile())
    reply = send(data)
    assert reply.status_code == 200, reply.text
    assert reply.headers["cache-control"] == "no-store"
    out = reply.json()
    assert "Not used in the PS1 forecast" in out["label"]
    got = out["tiles"][0]
    raw = read_tiles(data)
    raw.pop("FireMask")
    want = predict_batch(load_models(), raw)[0]
    assert np.allclose(np.reshape(got["probability"], (64, 64)), want, atol=1e-4)
    assert np.reshape(got["today"], (64, 64))[30, 30] == 1
    assert got["burning_today"] == 9
    assert 0 <= got["pr_auc_new_fire"] <= 1


def test_without_the_next_day_no_truth_or_score_is_invented():
    got = send(record(tile(FireMask=None))).json()["tiles"][0]
    assert "next_day" not in got and "pr_auc_new_fire" not in got


@pytest.mark.parametrize("changes, words", [
    ({"erc": None}, "missing input layers: erc"),
    ({"tmmx": np.full((64, 64), 30, "f4")}, "tmmx must be in kelvin"),
    ({"NDVI": np.full((64, 64), 0.4, "f4")}, "NDVI must be scaled"),
    ({"sph": np.full((64, 64), 7, "f4")}, "sph"),
    ({"PrevFireMask": np.full((64, 64), 0.5, "f4")}, "PrevFireMask may only hold"),
    ({"FireMask": np.full((64, 64), 7, "f4")}, "FireMask may only hold"),
    ({"pr": np.full((64, 64), np.nan, "f4")}, "pr"),
    ({"pr": np.zeros((32, 32), "f4")}, "expected 4096"),
])
def test_wrong_layers_are_refused_with_a_reason(changes, words):
    reply = send(record(tile(**changes)))
    assert reply.status_code == 422
    assert words in reply.json()["detail"]


def test_damaged_files_are_refused():
    good = record(tile())
    flipped = bytearray(good)
    flipped[500] ^= 1
    for data in (b"", b"not a tfrecord at all", good[:-100], bytes(flipped)):
        assert send(data).status_code == 422


def test_other_request_errors():
    good = record(tile())
    assert send(good, "fire.csv").status_code == 415
    assert client.post("/v1/satellite", content=good).status_code == 415
    two = [("files", ("a.tfrecord", good)), ("files", ("b.tfrecord", good))]
    assert client.post("/v1/satellite", files=two).status_code == 400
    assert send(good * (upload.MAX_TILES + 1)).status_code in (413, 422)
    assert send(b"0" * (upload.MAX_BODY_BYTES + 1)).status_code == 413


def test_page_is_offline_and_labelled():
    page = client.get("/satellite")
    assert page.status_code == 200
    for bad in ("http://", "https://", "//cdn", "url(", "@import"):
        assert bad not in page.text
    assert "Not an operational forecast" in page.text
    assert "Not used in the PS1 forecast or the crew plan" in page.text


@pytest.mark.skipif(not REAL.is_file(), reason="real TFRecord slice is not on this computer")
def test_real_records_are_accepted():
    reply = send(REAL.read_bytes())
    assert reply.status_code == 200, reply.text
    assert len(reply.json()["tiles"]) == 10


def test_saved_examples_have_the_shape_of_an_upload_and_say_they_are_saved():
    reply = client.get("/v1/satellite/examples")
    body = reply.json()
    assert reply.headers["cache-control"] == "no-store" and "not a live run" in body["note"]
    assert "Not used in the PS1 forecast or the crew plan" in body["label"] and len(body["tiles"]) == 3
    for t in body["tiles"]:
        assert len(t["today"]) == len(t["next_day"]) == len(t["probability"]) == 64 * 64
        assert t["burning_today"] == t["today"].count(1) > 0 and t["highest_probability"] == max(t["probability"])
