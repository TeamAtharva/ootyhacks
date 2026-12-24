"""Local NDWS zarr -> ASUFM input adapter (pure NumPy, no TensorFlow).

Feature order and DATA_STATS are copied verbatim from
bronteee/fire-asufm/data_utils.py (Apache-2.0, Bronte Sihan Li 2023/2024;
statistics originally from Google Research's Next Day Wildfire Spread,
Apache-2.0).  The local NDWS zarr archive exposes the same 12 feature names
in the same order (app/vision/ndws.py::FEATURES).

Mapping (zarr layer -> ASUFM channel):
  0 elevation      -> elevation      (m)
  1 th             -> th             (degrees clockwise from north)
  2 vs             -> vs             (m/s)
  3 tmmn           -> tmmn           (K)
  4 tmmx           -> tmmx           (K)
  5 sph            -> sph            (kg/kg)
  6 pr             -> pr             (mm)
  7 pdsi           -> pdsi           (Palmer Drought Severity Index)
  8 NDVI           -> NDVI           (scaled index)
  9 population     -> population     (people/km2)
 10 erc            -> erc            (Energy Release Component)
 11 PrevFireMask   -> PrevFireMask   (-1 unknown, 0 no fire, 1 fire)
Target FireMask (-1 unknown, 0 no fire, 1 fire) is never normalized; pixels
with FireMask == -1 are excluded from loss and metrics via valid_mask().

Each input feature x is clipped to [min_clip, max_clip] and z-scored with
(x - mean) / std as in upstream data_utils._clip_and_normalize().
"""
from __future__ import annotations

import numpy as np

from app.vision.ndws import FEATURES as NDWS_FEATURES
from app.vision.ndws import TARGET

from .config import INPUT_FEATURES, SIX_FEATURES

# (min_clip, max_clip, mean, std) from bronteee/fire-asufm/data_utils.py.
DATA_STATS: dict[str, tuple[float, float, float, float]] = {
    "elevation": (0.0, 3141.0, 657.3003, 649.0147),
    "pdsi": (-6.12974870967865, 7.876040384292651, -0.0052714925, 2.6823447),
    "NDVI": (-9821.0, 9996.0, 5157.625, 2466.6677),
    "pr": (0.0, 44.53038024902344, 1.7398051, 4.482833),
    "sph": (0.0, 1.0, 0.0071658953, 0.0042835088),
    "th": (0.0, 360.0, 190.32976, 72.59854),
    "tmmn": (253.15, 298.94891357421875, 281.08768, 8.982386),
    "tmmx": (253.15, 315.09228515625, 295.17383, 9.815496),
    "vs": (0.0, 10.024310074806237, 3.8500874, 1.4109988),
    "erc": (0.0, 106.24891662597656, 37.326267, 20.846027),
    "population": (0.0, 2534.06298828125, 25.531384, 154.72331),
    "PrevFireMask": (-1.0, 1.0, 0.0, 1.0),
    "FireMask": (-1.0, 1.0, 0.0, 1.0),
}

# Sanity: local archive order is identical to the ASUFM input contract.
if tuple(NDWS_FEATURES) != tuple(INPUT_FEATURES):
    raise RuntimeError(
        f"NDWS feature order {NDWS_FEATURES!r} != ASUFM order {INPUT_FEATURES!r}"
    )


def _canonical_feature_order(features) -> tuple[str, ...]:
    requested = tuple(features)
    unknown = [name for name in requested if name not in INPUT_FEATURES]
    if unknown:
        raise ValueError(f"unknown ASUFM input features: {', '.join(unknown)}")
    if len(set(requested)) != len(requested):
        raise ValueError("duplicate ASUFM input feature")
    canonical = tuple(name for name in INPUT_FEATURES if name in set(requested))
    if requested != canonical:
        raise ValueError(
            "features must be in canonical NDWS order: " + ", ".join(INPUT_FEATURES)
        )
    return canonical


def clip_and_normalize(values: np.ndarray, name: str) -> np.ndarray:
    """Clip to DATA_STATS bounds and z-score one NDWS feature."""
    if name not in DATA_STATS:
        raise ValueError(f"no data statistics for feature {name!r}")
    x = np.asarray(values, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"feature {name!r} contains missing or non-finite values")
    min_val, max_val, mean, std = DATA_STATS[name]
    x = np.clip(x, np.float32(min_val), np.float32(max_val))
    return ((x - np.float32(mean)) / np.float32(std)).astype(np.float32, copy=False)


def raw_to_inputs(
    raw: dict[str, np.ndarray],
    features: tuple[str, ...] | list[str] = INPUT_FEATURES,
) -> np.ndarray:
    """Convert a batch of raw NDWS layers to ASUFM input (B, C, 64, 64) float32."""
    features = _canonical_feature_order(features)
    missing = [name for name in features if name not in raw]
    if missing:
        raise ValueError(f"missing input features: {', '.join(missing)}")
    arrays = {name: np.asarray(raw[name], dtype=np.float32) for name in features}
    shape = arrays[features[0]].shape
    if len(shape) != 3 or shape[1:] != (64, 64):
        raise ValueError(f"expected tile batch shape (B, 64, 64), got {shape}")
    for name, arr in arrays.items():
        if arr.shape != shape:
            raise ValueError(
                f"feature {name!r} has shape {arr.shape}, expected {shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"feature {name!r} contains missing or non-finite values")
    out = np.empty((shape[0], len(features), 64, 64), dtype=np.float32)
    for channel, name in enumerate(features):
        out[:, channel] = clip_and_normalize(arrays[name], name)
    return out


def raw_target(raw: dict[str, np.ndarray] | np.ndarray) -> np.ndarray:
    """Return next-day FireMask labels as int8 (-1 unknown, 0 no fire, 1 fire)."""
    values = raw[TARGET] if isinstance(raw, dict) else raw
    y = np.asarray(values)
    if not np.isfinite(y).all():
        raise ValueError("FireMask contains missing or non-finite values")
    if not np.isin(y, (-1.0, 0.0, 1.0)).all():
        raise ValueError("FireMask must contain only -1, 0, 1")
    return y.astype(np.int8)


def valid_mask(labels: np.ndarray) -> np.ndarray:
    """Known next-day labels (0 or 1); FireMask == -1 is ignored."""
    labels = np.asarray(labels)
    return (labels == 0) | (labels == 1)


def spread_mask(labels: np.ndarray, prev_fire: np.ndarray) -> np.ndarray:
    """Known next-day labels where it was not burning today (PrevFireMask == 0)."""
    return valid_mask(labels) & (np.asarray(prev_fire) == 0)


def iter_split_batches(
    split,
    features: tuple[str, ...] | list[str] = INPUT_FEATURES,
    batch_size: int = 64,
    include_target: bool = True,
    start: int = 0,
    stop: int | None = None,
):
    """Yield (tile_index, inputs[B,C,64,64], target_or_None) in stored order.

    Reads blocks matching the zarr time-chunk size to avoid decompressing the
    same chunk once per mini-batch (same approach as app.vision.unet_train).
    """
    features = _canonical_feature_order(features)
    stop = split.n_tiles if stop is None else min(int(stop), split.n_tiles)
    start = int(start)
    batch_size = max(1, int(batch_size))
    block_size = max(1, int(split.array(TARGET).chunks[0]))
    for block_start in range(start, stop, block_size):
        block_stop = min(block_start + block_size, stop)
        raw = {name: split.read(name, block_start, block_stop) for name in features}
        inputs = raw_to_inputs(raw, features)
        target_block = (
            split.read(TARGET, block_start, block_stop) if include_target else None
        )
        for offset in range(0, block_stop - block_start, batch_size):
            idx = block_start + offset
            x = inputs[offset : offset + batch_size]
            y = (
                target_block[offset : offset + batch_size]
                if target_block is not None
                else None
            )
            yield idx, x, y


def build_cache(
    split,
    features: tuple[str, ...] | list[str] = INPUT_FEATURES,
    include_target: bool = True,
    start: int = 0,
    stop: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Precompute normalized float16 inputs (and int8 labels) for a split.

    Upstream casts features to float16 in NextDayFireDataset; keeping the cache
    in host memory avoids re-reading/decompressing the zarr zip every epoch.
    """
    features = _canonical_feature_order(features)
    stop = split.n_tiles if stop is None else min(int(stop), split.n_tiles)
    start = int(start)
    n = stop - start
    x_cache = np.empty((n, len(features), 64, 64), dtype=np.float16)
    y_cache = np.empty((n, 64, 64), dtype=np.int8) if include_target else None
    for idx, x, y in iter_split_batches(
        split,
        features,
        batch_size=256,
        include_target=include_target,
        start=start,
        stop=stop,
    ):
        count = len(x)
        x_cache[idx - start : idx - start + count] = x.astype(np.float16)
        if y_cache is not None:
            y_cache[idx - start : idx - start + count] = raw_target(y)
    return x_cache, y_cache


__all__ = [
    "DATA_STATS",
    "INPUT_FEATURES",
    "SIX_FEATURES",
    "TARGET",
    "build_cache",
    "clip_and_normalize",
    "iter_split_batches",
    "raw_target",
    "raw_to_inputs",
    "spread_mask",
    "valid_mask",
]
