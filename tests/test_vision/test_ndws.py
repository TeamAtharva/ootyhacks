"""CPU-safe NDWS zip fixture tests (no network, no raw data dependency)."""
import itertools
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

numcodecs = pytest.importorskip("numcodecs")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.vision.ndws import FEATURES, TARGET, NDWSSplit, split_path  # noqa: E402


def _ceil_div(a, b):
    return (a + b - 1) // b


def _write_array(zf, prefix, name, array, chunks):
    meta = {
        "chunks": list(chunks),
        "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1, "blocksize": 0},
        "dtype": "<f4",
        "fill_value": "NaN",
        "filters": None,
        "order": "C",
        "shape": list(array.shape),
        "zarr_format": 2,
    }
    zf.writestr(f"{prefix}/{name}/.zarray", json.dumps(meta))
    zf.writestr(f"{prefix}/{name}/.zattrs", json.dumps({"_ARRAY_DIMENSIONS": ["time", "y", "x"]}))
    codec = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=1)
    ranges = [range(_ceil_div(s, c)) for s, c in zip(array.shape, chunks)]
    for coords in itertools.product(*ranges):
        chunk = np.full(chunks, np.nan, dtype=np.float32)
        src_slices, dst_slices = [], []
        for dim, (ci, ch) in enumerate(zip(coords, chunks)):
            start = ci * ch
            stop = min(start + ch, array.shape[dim])
            src_slices.append(slice(start, stop))
            dst_slices.append(slice(0, stop - start))
        chunk[tuple(dst_slices)] = array[tuple(src_slices)]
        key = f"{prefix}/{name}/" + ".".join(str(c) for c in coords)
        zf.writestr(key, codec.encode(chunk.tobytes(order="C")))


def make_ndws_zip(path, split="test", n_tiles=3, prefix=None):
    prefix = prefix or f"{split}.zarr"
    rng = np.random.default_rng(0)
    arrays = {}
    for name in FEATURES:
        arrays[name] = rng.normal(size=(n_tiles, 64, 64)).astype(np.float32)
    fire = np.zeros((n_tiles, 64, 64), dtype=np.float32)
    fire[0, 3, 4] = 1.0
    fire[1, 10, 20] = 1.0
    fire[2, 0, 0] = 1.0
    arrays[TARGET] = fire
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{prefix}/.zgroup", json.dumps({"zarr_format": 2}))
        zf.writestr(f"{prefix}/.zattrs", "{}")
        for name, arr in arrays.items():
            _write_array(zf, prefix, name, arr, chunks=(2, 16, 32))
        # macOS resource forks must be ignored, including a decoy zarr group.
        zf.writestr("__MACOSX/._test.zarr", b"junk")
        zf.writestr(f"__MACOSX/{prefix}/._FireMask", b"\x00\x01corrupt")
        zf.writestr("__MACOSX/decoy.zarr/.zgroup", json.dumps({"zarr_format": 2}))
    return arrays


def test_zip_prefix_and_macos_entries_are_ignored(tmp_path):
    expected = make_ndws_zip(tmp_path / "test.zarr.zip", split="test")
    split = NDWSSplit.open(tmp_path, "test")
    try:
        assert split.prefix == "test.zarr"
        assert split.n_tiles == 3
        np.testing.assert_array_equal(split.read("FireMask", 0, 3), expected["FireMask"])
        tile = split.tile(0)
        assert set(tile["features"]) == set(FEATURES)
        np.testing.assert_array_equal(tile["FireMask"], expected["FireMask"][0])
        np.testing.assert_array_equal(tile["PrevFireMask"], expected["PrevFireMask"][0])
        for name in FEATURES:
            np.testing.assert_array_equal(tile["features"][name], expected[name][0])
    finally:
        split.close()


def test_splits_are_sequential_unshuffled_and_explicit_prefix_works(tmp_path):
    expected = make_ndws_zip(tmp_path / "eval.zarr.zip", split="eval")
    split = NDWSSplit(tmp_path / "eval.zarr.zip", prefix="eval.zarr/")
    try:
        indices = [tile["index"] for tile in split.iter_tiles()]
        assert indices == [0, 1, 2]
        assert [tile["index"] for tile in split.iter_tiles(1, 3)] == [1, 2]
        np.testing.assert_array_equal(split.read(TARGET, 1, 3), expected[TARGET][1:3])
        np.testing.assert_array_equal(split.tile(-1)["FireMask"], expected[TARGET][-1])
    finally:
        split.close()


def test_split_path_and_errors(tmp_path):
    assert split_path(tmp_path, "train").name == "train.zarr.zip"
    with pytest.raises(ValueError, match="unknown split"):
        split_path(tmp_path, "validation")
    with pytest.raises(FileNotFoundError):
        NDWSSplit.open(tmp_path, "train")
