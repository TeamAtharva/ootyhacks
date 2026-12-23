"""Live satellite upload: a TFRecord or GeoTIFF goes in, a next-day fire map comes out.

Separate evidence only. Nothing here feeds the PS1 forecast or the crew plan. The file is read
in memory, never stored, and missing or badly scaled layers are refused, never filled in.
"""
from __future__ import annotations

import json
import math
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool

from app.api.runs import _parse_multipart, _safe_name

EXAMPLES = Path(__file__).resolve().parents[2] / "docs" / "vision" / "demo_tiles.json"
GEOTIFF = (".tif", ".tiff")
EXTENSIONS = (".tfrecord", ".tfrecords") + GEOTIFF
MAX_TILES = 20
MAX_BODY_BYTES = 5 * 1024 * 1024
NO_STORE = {"Cache-Control": "no-store"}
LABEL = (
    "Separate satellite evidence: next day, 1 km cells, model trained on US fires. "
    "Not used in the PS1 forecast or the crew plan."
)
router = APIRouter()
_one_at_a_time = threading.Lock()


@lru_cache(maxsize=1)
def _models():
    from app.vision.r5_unet import load_models

    return load_models()


def check_units(tiles: dict[str, np.ndarray]) -> None:
    """Refuse the unit mistakes that the model would otherwise silently clip."""
    for t in range(len(tiles["PrevFireMask"])):
        where = f"tile {t + 1}"
        for name in ("tmmn", "tmmx"):
            middle = float(np.median(tiles[name][t]))
            if not 200 <= middle <= 350:
                raise ValueError(f"{where}: {name} must be in kelvin (middle value is {middle:.1f})")
        ndvi = tiles["NDVI"][t]
        if ndvi.any() and np.abs(ndvi).max() <= 1:
            raise ValueError(f"{where}: NDVI must be scaled by 10,000, this looks like -1 to 1")
        if float(np.median(tiles["sph"][t])) > 0.1:
            raise ValueError(f"{where}: sph (specific humidity) must be in kg/kg, not g/kg")
        if not np.isin(tiles["PrevFireMask"][t], (-1, 0, 1)).all():
            raise ValueError(f"{where}: PrevFireMask may only hold -1 (unknown), 0 or 1")


def _number(value) -> float | None:
    return None if value is None or not math.isfinite(value) else round(float(value), 4)


def predict_file(data: bytes, geotiff: bool = False) -> dict:
    """Read, check and score one file. Raises ValueError with a plain reason."""
    from app.vision.metrics import score_predictions
    from app.vision.r5_unet import predict_batch
    from app.vision.tfrecord import TARGET

    if geotiff:
        from app.vision.geotiff import read_tiles
    else:
        from app.vision.tfrecord import read_tiles

    with _one_at_a_time:  # reading unpacks the file, so limit it to one upload as well
        raw = read_tiles(data, max_tiles=MAX_TILES)
    truth = raw.pop(TARGET, None)
    if truth is not None and not np.isin(truth, (-1, 0, 1)).all():
        raise ValueError("FireMask may only hold -1 (unknown), 0 or 1")
    check_units(raw)
    with _one_at_a_time:
        probability = predict_batch(_models(), raw, south_up=not geotiff)
    today = raw["PrevFireMask"]
    tiles = []
    for t in range(len(today)):
        tile = {
            "tile": t + 1,
            "today": today[t].astype(int).ravel().tolist(),
            "probability": np.round(probability[t].astype(float), 4).ravel().tolist(),
            "burning_today": int((today[t] == 1).sum()),
            "highest_probability": round(float(probability[t].max()), 4),
        }
        if truth is not None:
            tile["next_day"] = truth[t].astype(int).ravel().tolist()
            new_fire = (truth[t] == 1) & (today[t] == 0)
            if new_fire.any():
                scores = score_predictions(probability[t : t + 1], truth[t : t + 1], today[t : t + 1])
                tile["pr_auc_new_fire"] = _number(scores["pr_auc_spread"])
        tiles.append(tile)
    return {
        "label": LABEL,
        "model": "R5 U-Net, average of five copies (MIT)",
        "row_order": ("north at the top" if geotiff else
                      "as stored in the file: the original dataset puts south at the top"),
        "tiles": tiles,
    }


async def _read_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(413, f"file is too large, the limit is {MAX_TILES} tiles (about 4 MB)")
    return bytes(body)


@router.get("/v1/satellite/examples")
def satellite_examples(response: Response) -> dict:
    """Saved test tiles from demo_tiles.py, in the shape of an upload answer. Nothing is run."""
    if not EXAMPLES.is_file():
        raise HTTPException(404, "the saved satellite examples are not in this copy")
    saved = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    response.headers.update(NO_STORE)
    return {
        "label": LABEL,
        "model": saved["model"],
        "row_order": "as stored in the file: the original dataset puts south at the top",
        "note": f"Saved output, not a live run. How the tiles were chosen: {saved['tile_rule']}",
        "tiles": [{**t, "burning_today": t["today"].count(1), "highest_probability": max(t["probability"])}
                  for t in saved["tiles"]],
    }


@router.post("/v1/satellite")
async def satellite_predict(request: Request, response: Response) -> dict:
    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        raise HTTPException(415, "send one .tfrecord or .tif file as multipart/form-data")
    files = _parse_multipart(await _read_body(request), content_type)
    if len(files) != 1:
        raise HTTPException(400, "send exactly one file")
    name, data = files[0]
    name = _safe_name(name).lower()
    if not name.endswith(EXTENSIONS):
        raise HTTPException(415, "only .tfrecord and .tif files are supported")
    try:
        result = await run_in_threadpool(predict_file, data, name.endswith(GEOTIFF))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except (ImportError, OSError) as error:
        raise HTTPException(503, "the satellite model is not available on this computer") from error
    response.headers.update(NO_STORE)
    return result


def heat_file(data: bytes) -> dict:
    from app.vision.thermal import find_heat

    with _one_at_a_time:
        return find_heat(data)


@router.post("/v1/thermal")
async def thermal_heat(request: Request, response: Response) -> dict:
    """One radiometric thermal TIFF in, where it is hotter than 80 degrees C out."""
    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        raise HTTPException(415, "send one thermal file as multipart/form-data")
    files = _parse_multipart(await _read_body(request), content_type)
    if len(files) != 1:
        raise HTTPException(400, "send exactly one file")
    name, data = files[0]
    suffix = _safe_name(name).lower()
    if not suffix.endswith(GEOTIFF + (".jpg", ".jpeg", ".png")):
        raise HTTPException(415, "only .tif temperature files or .jpg/.png thermal pictures are supported")
    try:
        result = await run_in_threadpool(heat_file if suffix.endswith(GEOTIFF) else picture_file, data)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except (ImportError, OSError) as error:
        raise HTTPException(503, "thermal reading is not available on this computer") from error
    response.headers.update(NO_STORE)
    return result


def picture_file(data: bytes) -> dict:
    from app.vision.m5_read import read_picture

    with _one_at_a_time:
        return read_picture(data)


def photo_file(data: bytes) -> dict:
    from app.vision.photo import find_fire_smoke

    with _one_at_a_time:
        return find_fire_smoke(data)


@router.post("/v1/photo")
async def photo_check(request: Request, response: Response) -> dict:
    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        raise HTTPException(415, "send one .jpg or .png file as multipart/form-data")
    files = _parse_multipart(await _read_body(request), content_type)
    if len(files) != 1:
        raise HTTPException(400, "send exactly one file")
    name, data = files[0]
    if not _safe_name(name).lower().endswith((".jpg", ".jpeg", ".png")):
        raise HTTPException(415, "only .jpg and .png photos are supported")
    try:
        result = await run_in_threadpool(photo_file, data)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except (ImportError, OSError) as error:
        raise HTTPException(503, "the photo model is not available on this computer") from error
    response.headers.update(NO_STORE)
    return result
