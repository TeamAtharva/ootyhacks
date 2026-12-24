"""Likely fire in an ordinary thermal picture (.jpg/.png), using our trained SegFormer-B0 (ONNX).

Experimental and separate evidence only, never part of the PS1 forecast. Grouped 4-fold capture-time
block cross-validation on 738 FLAME 3 pictures (one Oregon burn), seeds 0/1, 15 epochs per fold:
mean F1 .814/.807, false fire 0/90 and 1/90 no-fire pictures, 4/4 folds passed the limits per seed.
The earlier reused 109-picture split was not a fresh test. Weights come from nvidia/mit-b0
(research or evaluation use only) and stay on this computer.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PIL import Image

from app.vision.photo import read_photo

WEIGHTS = Path(__file__).resolve().parents[2] / "data" / "vision" / "flame3" / "runs_gate" / "m5.onnx"
CUT, GATE = 3.0, 5.065673828125  # selected on original training/practice only (epoch 35)
MIN_PIXELS = 20
WIDTH, HEIGHT = 640, 512            # size of the training pictures
_lock = threading.Lock()
_session = None


def _load():
    global _session
    with _lock:
        if _session is None:
            import onnxruntime as ort

            if not WEIGHTS.is_file():
                raise OSError(f"thermal picture model not found: {WEIGHTS}")
            _session = ort.InferenceSession(str(WEIGHTS), providers=["CPUExecutionProvider"])
    return _session


def read_picture(data: bytes) -> dict:
    """Return the fire reading. Raises ValueError with a plain reason."""
    image = read_photo(data).convert("L").resize((WIDTH, HEIGHT), Image.BILINEAR)
    x = (np.asarray(image, np.float32) / 255 - 0.449) / 0.226
    z = _load().run(None, {"x": np.repeat(x[None, None], 3, axis=1)})[0][0, 0]
    # the picture check: its 20th highest score must pass, or nothing in it counts
    picture = np.partition(z.ravel(), -MIN_PIXELS)[-MIN_PIXELS]
    fire = (z >= CUT) & (picture >= GATE)
    rows, columns = np.nonzero(fire)
    found = len(rows) >= MIN_PIXELS
    return {
        "label": "experimental thermal picture model; may raise false fire; not used by the forecast",
        "fire_found": found,
        "fire_pixels": len(rows),
        "fire_share": round(len(rows) / z.size, 4),
        "box": [int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())] if found else None,
    }
