"""Read one multi-band GeoTIFF into the same tiles that `tfrecord.read_tiles` returns.

Each band must be named (band description) after a model layer. The file must already
be on 1 km cells: nothing is resampled, reprojected or filled in. Anything missing or
unexpected raises ValueError with a plain message. Rows come back with north first.
"""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.enums import MaskFlags
from rasterio.errors import RasterioError
from rasterio.io import MemoryFile

from app.vision.r5_unet import LAYERS, TILE
from app.vision.tfrecord import TARGET

FIRE = ("PrevFireMask", TARGET)
METRES_PER_DEGREE = 111_320
MAX_BANDS = 32
MAX_BLOCK_CELLS = 512 * 512


def _check_storage(src) -> None:
    """Bound the memory a read needs: a tiny file can declare huge internal blocks."""
    if src.count > MAX_BANDS:
        raise ValueError(f"the file has {src.count} bands, the limit is {MAX_BANDS}")
    if any(h * w > MAX_BLOCK_CELLS for h, w in src.block_shapes):
        raise ValueError("internal blocks are too large, save the file with 256 x 256 blocks")
    # An internal mask has its own block size, which rasterio does not show.
    if any(MaskFlags.per_dataset in flags for flags in src.mask_flag_enums):
        raise ValueError("internal mask or alpha bands are not supported, use a nodata value")


def _check_grid(src) -> None:
    if src.crs is None:
        raise ValueError("the GeoTIFF has no coordinate system")
    t = src.transform
    if t.b or t.d or t.a <= 0 or t.e == 0:
        raise ValueError("the GeoTIFF is rotated or mirrored, save it with north up")
    # For degrees, 1 km is measured along a meridian, as Earth Engine does at scale 1000.
    unit = METRES_PER_DEGREE if src.crs.is_geographic else src.crs.linear_units_factor[1]
    for size in (t.a * unit, abs(t.e) * unit):
        if not 900 <= size <= 1100:
            raise ValueError(f"cells must be 1 km, this file has cells of about {size:.0f} m")


def _bands(src) -> dict[str, int]:
    names = [(d or "").strip() for d in src.descriptions]
    found = {}
    for number, name in enumerate(names, 1):
        if name not in LAYERS and name != TARGET:
            continue
        if name in found:
            raise ValueError(f"band name {name} appears twice")
        if src.scales[number - 1] != 1 or src.offsets[number - 1] != 0:
            raise ValueError(f"{name}: scaled bands are not supported, save the real values")
        found[name] = number
    missing = [n for n in LAYERS if n not in found]
    if missing:
        raise ValueError("missing layers: " + ", ".join(missing)
                         + " (each band description must be the layer name)")
    return found


def _tiles(src, name: str, number: int) -> np.ndarray:
    if np.issubdtype(np.dtype(src.dtypes[number - 1]), np.complexfloating):
        raise ValueError(f"{name}: complex numbers are not supported")
    band = src.read(number, masked=True)
    values = np.asarray(band.data, dtype=np.float32)
    bad = np.ma.getmaskarray(band) | ~np.isfinite(values)
    if name in FIRE:
        bad &= values != -1  # -1 is the dataset's own "unknown" value
    if bad.any():
        raise ValueError(f"{name}: {int(bad.sum())} cells have no value")
    if src.transform.e > 0:
        values = values[::-1]
    down, across = src.height // TILE, src.width // TILE
    return (values.reshape(down, TILE, across, TILE).swapaxes(1, 2)
            .reshape(-1, TILE, TILE).copy())


def read_tiles(data: bytes, max_tiles: int | None = None) -> dict[str, np.ndarray]:
    """Return {layer: (tiles, 64, 64)}, tiles numbered left to right, then down."""
    if not data:  # rasterio would open an empty file for writing
        raise ValueError("this is not a readable GeoTIFF file")
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), MemoryFile(data) as memory:
            with memory.open(driver="GTiff") as src:
                if src.width % TILE or src.height % TILE:
                    raise ValueError(f"width and height must be multiples of {TILE} cells, "
                                     f"this file is {src.width} x {src.height}")
                count = (src.width // TILE) * (src.height // TILE)
                if max_tiles is not None and count > max_tiles:
                    raise ValueError(f"the file holds {count} tiles, the limit is {max_tiles}")
                _check_storage(src)
                _check_grid(src)
                return {name: _tiles(src, name, n) for name, n in _bands(src).items()}
    except (RasterioError, OSError) as error:
        raise ValueError("this is not a readable GeoTIFF file") from error
