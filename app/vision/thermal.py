"""Heat above 80 degrees C in a radiometric thermal TIFF (one temperature per pixel).

A fixed rule, not a model: it finds heat, not proof of fire. Separate evidence only, never
part of the PS1 forecast. Ordinary colour or grey thermal pictures hold no temperatures
and are refused.
"""
from __future__ import annotations

import warnings

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning, RasterioError
from rasterio.io import MemoryFile

from app.vision.geotiff import _check_storage

HOT = 80.0         # degrees C
MIN_PIXELS = 20    # fewer hot pixels than this is not reported
MAX_SIDE = 4096


def read_temperatures(data: bytes) -> np.ndarray:
    """Return (rows, columns) in degrees C. Raises ValueError with a plain reason."""
    if not data:  # rasterio would open an empty file for writing
        raise ValueError("this is not a readable TIFF file")
    try:
        with warnings.catch_warnings(), rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            warnings.simplefilter("ignore", NotGeoreferencedWarning)  # camera files have no map position
            with MemoryFile(data) as memory, memory.open(driver="GTiff") as src:
                if src.count != 1 or not src.dtypes[0].startswith("float"):
                    raise ValueError("not a temperature file: one band of decimal degrees C is needed, "
                                     "a thermal picture holds colours, not temperatures")
                if max(src.width, src.height) > MAX_SIDE:
                    raise ValueError(f"the picture is larger than {MAX_SIDE} pixels on one side")
                _check_storage(src)
                values = src.read(1).astype(np.float32)
    except (RasterioError, OSError) as error:
        raise ValueError("this is not a readable TIFF file") from error
    if not np.isfinite(values).all() or values.min() < -100 or values.max() > 2000:
        raise ValueError("temperatures are missing or outside -100 to 2000 degrees C")
    return values


def find_heat(data: bytes) -> dict:
    values = read_temperatures(data)
    hot = values >= HOT
    rows, columns = np.nonzero(hot)
    count = int(hot.sum())
    seen = count >= MIN_PIXELS
    return {
        "label": "Heat above 80 degrees C in one thermal picture. Not proof of fire, "
                 "not used in the PS1 forecast or the crew plan.",
        "heat_found": seen,
        "hot_pixels": count,
        "hot_share": round(count / values.size, 6),
        "highest_c": round(float(values.max()), 1),
        "size": [int(values.shape[1]), int(values.shape[0])],
        # left, top, right, bottom around all hot pixels
        "box": [int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())] if seen else None,
    }
