"""Fire and smoke in an ordinary camera photo, using a D-Fire YOLO26n model (AGPL-3.0).

Separate evidence only, never part of the PS1 forecast or the crew plan.
"""
from __future__ import annotations

import io
import threading
from pathlib import Path

import numpy as np
from PIL import Image

WEIGHTS = Path(__file__).parent / "weights" / "dfire" / "dfire.onnx"
SIZE = 416
SMOKE_CUT, FIRE_CUT = 0.35, 0.25  # the model author's own cut-offs, not tuned by us
MAX_PIXELS = 25_000_000
_lock = threading.Lock()
_session = None


def _load():
    global _session
    with _lock:
        if _session is None:
            import onnxruntime as ort

            _session = ort.InferenceSession(str(WEIGHTS), providers=["CPUExecutionProvider"])
    return _session


def read_photo(data: bytes) -> Image.Image:
    """Return an RGB picture. Raises ValueError with a plain reason."""
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("the photo is larger than 25 million pixels")
            return image.convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("this is not a readable JPEG or PNG photo") from error


def find_fire_smoke(data: bytes) -> dict:
    image = read_photo(data)
    scale = SIZE / max(image.size)
    width, height = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    left, top = (SIZE - width) // 2, (SIZE - height) // 2
    canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
    canvas.paste(image.resize((width, height), Image.BILINEAR), (left, top))
    tensor = np.asarray(canvas, np.float32).transpose(2, 0, 1)[None] / 255.0
    out = _load().run(None, {"images": tensor})[0][0]  # (centre x, centre y, width, height, smoke, fire) x anchors
    found = {}
    for name, row, cut in (("smoke", 4, SMOKE_CUT), ("fire", 5, FIRE_CUT)):
        best = int(out[row].argmax())
        score = float(out[row, best])
        box = None
        if score >= cut:
            x, y, w, h = (float(v) for v in out[:4, best])
            box = [max(0, round((x - w / 2 - left) / scale)), max(0, round((y - h / 2 - top) / scale)),
                   min(image.width, round((x + w / 2 - left) / scale)),
                   min(image.height, round((y + h / 2 - top) / scale))]
        found[name] = {"found": score >= cut, "score": round(score, 3), "cut": cut, "box": box}
    return {
        "label": "Fire and smoke check on one photo. It can miss fire and can raise false alarms. "
                 "Not used in the PS1 forecast or the crew plan.",
        "size": [image.width, image.height],
        **found,  # box is left, top, right, bottom of the strongest detection
    }
