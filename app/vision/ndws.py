"""Read the Next Day Wildfire Spread zarr-v2 zip splits without downloading or unzipping.

The Hugging Face archive stores a zarr v2 group under a top-level ``<split>.zarr/``
prefix together with macOS ``__MACOSX`` resource-fork entries. This reader handles
the prefix, ignores ``__MACOSX``, and reads chunks directly from the zip.

Splits are fixed and always iterated in stored order (no shuffling across split
boundaries). Units: 64x64 tiles at 1 km, next-day prediction, US-only.
"""
from __future__ import annotations

import itertools
import json
import zipfile
from pathlib import Path

import numpy as np

SPLITS = ("train", "eval", "test")

# The 12 input features exposed for each 64x64 tile.
FEATURES = (
    "elevation", "th", "vs", "tmmn", "tmmx", "sph",
    "pr", "pdsi", "NDVI", "population", "erc", "PrevFireMask",
)
TARGET = "FireMask"
ARRAYS = FEATURES + (TARGET,)
COORDS = ("time", "x", "y")


def split_path(ndws_dir, split):
    """Return ``<ndws_dir>/<split>.zarr.zip`` for train/eval/test."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    return Path(ndws_dir) / f"{split}.zarr.zip"


def _ignored(name):
    """True for macOS resource-fork entries (anything under __MACOSX or ._*)."""
    return any(part == "__MACOSX" or part.startswith("._") for part in name.split("/"))


def _infer_prefix(names, split=None):
    groups = sorted({
        name.split("/", 1)[0]
        for name in names
        if name.count("/") == 1 and name.endswith("/.zgroup")
    })
    if isinstance(split, str) and split.endswith(".zarr"):
        split = split[:-5]
    if split is not None:
        expected = f"{split}.zarr"
        if expected in groups:
            return expected
        raise ValueError(f"zip does not contain a zarr group named {expected!r}; found {groups}")
    if len(groups) == 1:
        return groups[0]
    if not groups:
        raise ValueError("zip contains no zarr group (.zgroup); ignoring __MACOSX entries")
    raise ValueError(f"zip contains multiple zarr groups {groups}; pass prefix explicitly")


class ZipZarrArray:
    """Minimal read-only zarr v2 array backed by one zip member set."""

    def __init__(self, zf, prefix, name):
        self._zf = zf
        self.prefix = prefix
        self.name = name
        meta_name = f"{prefix}/{name}/.zarray"
        try:
            self.meta = json.loads(zf.read(meta_name).decode("utf-8"))
        except KeyError as exc:
            raise KeyError(f"array {name!r} not found in zip prefix {prefix!r}") from exc
        if self.meta.get("zarr_format") != 2:
            raise ValueError(f"only zarr v2 arrays are supported, got {self.meta.get('zarr_format')}")
        if self.meta.get("filters"):
            raise ValueError("zarr filters are not supported by this minimal reader")
        self.shape = tuple(int(v) for v in self.meta["shape"])
        self.chunks = tuple(int(v) for v in self.meta["chunks"])
        self.dtype = np.dtype(self.meta["dtype"])
        self.order = self.meta.get("order", "C")
        fill = self.meta.get("fill_value", None)
        if fill == "NaN":
            fill = np.nan
        self.fill_value = fill

    def __len__(self):
        return self.shape[0] if self.shape else 0

    def _fill_array(self, shape):
        if self.fill_value is None:
            return np.zeros(shape, dtype=self.dtype)
        return np.full(shape, self.fill_value, dtype=self.dtype)

    def _read_chunk(self, coords):
        key = f"{self.prefix}/{self.name}/" + ".".join(str(c) for c in coords)
        try:
            raw = self._zf.read(key)
        except KeyError:
            return self._fill_array(self.chunks)
        compressor = self.meta.get("compressor")
        if compressor is not None:
            try:
                import numcodecs
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise ImportError("numcodecs is required to read compressed NDWS chunks") from exc
            raw = numcodecs.get_codec(compressor).decode(raw)
        flat = np.frombuffer(raw, dtype=self.dtype)
        return flat.reshape(self.chunks, order=self.order)

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        if len(key) > len(self.shape):
            raise IndexError("too many indices")
        key = key + (slice(None),) * (len(self.shape) - len(key))

        axes = []
        int_axes = []
        for dim, k in enumerate(key):
            if isinstance(k, (int, np.integer)):
                idx = np.array([int(k)], dtype=np.int64)
                if idx[0] < 0:
                    idx[0] += self.shape[dim]
                if not 0 <= idx[0] < self.shape[dim]:
                    raise IndexError(f"index {k} out of bounds for axis {dim}")
                int_axes.append(dim)
            elif isinstance(k, slice):
                idx = np.arange(*k.indices(self.shape[dim]), dtype=np.int64)
            else:
                raise TypeError(f"unsupported index type {type(k).__name__}")
            axes.append(idx)

        out = self._fill_array(tuple(len(a) for a in axes))
        chunk_choices = [np.unique(a // c) if len(a) else np.array([], dtype=np.int64)
                         for a, c in zip(axes, self.chunks)]
        if all(len(a) for a in axes):
            for combo in itertools.product(*chunk_choices):
                chunk = self._read_chunk(combo)
                local, positions = [], []
                for a, c, ci in zip(axes, self.chunks, combo):
                    pos = np.nonzero((a // c) == ci)[0]
                    positions.append(pos)
                    local.append(a[pos] - ci * c)
                out[np.ix_(*positions)] = chunk[np.ix_(*local)]
        # Integer-indexed axes were kept with length 1; drop them now.
        if int_axes:
            out = out.reshape([s for d, s in enumerate(out.shape) if d not in int_axes])
        return out


class NDWSSplit:
    """One fixed NDWS split (train, eval or test) read directly from its zip."""

    def __init__(self, zip_path, split=None, prefix=None):
        self.path = Path(zip_path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._zf = zipfile.ZipFile(self.path, mode="r")
        names = [n for n in self._zf.namelist() if not _ignored(n)]
        self.prefix = prefix.rstrip("/") if prefix else _infer_prefix(names, split)
        self._arrays = {}
        target = self.array(TARGET)
        if target.shape[1:] != (64, 64):
            raise ValueError(f"expected 64x64 tiles, got {target.shape}")

    @classmethod
    def open(cls, ndws_dir, split):
        path = split_path(ndws_dir, split)
        return cls(path, split=split)

    @property
    def n_tiles(self):
        return len(self.array(TARGET))

    def array(self, name):
        if name not in self._arrays:
            self._arrays[name] = ZipZarrArray(self._zf, self.prefix, name)
        return self._arrays[name]

    def shapes(self):
        return {name: self.array(name).shape for name in ARRAYS}

    def read(self, name, start=0, stop=None):
        """Read ``name[start:stop]`` in stored order without shuffling."""
        return np.asarray(self.array(name)[slice(start, stop)], dtype=np.float32)

    def tile(self, index):
        """Return one 64x64 tile: 12 features, PrevFireMask and FireMask target."""
        if index < 0:
            index += self.n_tiles
        if not 0 <= index < self.n_tiles:
            raise IndexError(f"tile index {index} out of range 0..{self.n_tiles - 1}")
        return {
            "index": int(index),
            "features": {name: np.asarray(self.array(name)[index], dtype=np.float32)
                         for name in FEATURES},
            "PrevFireMask": np.asarray(self.array("PrevFireMask")[index], dtype=np.float32),
            "FireMask": np.asarray(self.array(TARGET)[index], dtype=np.float32),
        }

    def iter_tiles(self, start=0, stop=None):
        """Yield tiles in stored order; indices are sequential and unshuffled."""
        stop = self.n_tiles if stop is None else min(int(stop), self.n_tiles)
        for i in range(int(start), stop):
            yield self.tile(i)

    def close(self):
        self._zf.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
