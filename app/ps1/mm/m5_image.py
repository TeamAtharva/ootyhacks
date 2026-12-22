"""M5 image-to-grid reader (multimodel doc box M5). One job: turn an image (png/jpg/tif) into a 64x64 grid and thermal packet rows.
Called by detector.detect for image extensions. Supersedes the 'image reader not built' stub. Linked from FINAL_WORKFLOW_PLAN.md run list.
User said: "keep runnign one after another choose the best thing u can choose we need to win thehackathon stick to the md file ok?"
Assumption (TODO confirm): brighter = hotter; grid row-major cell_id = r*64+c matches PS1 terrain; image covers the whole 64x64 area."""
import numpy as np, pandas as pd
from PIL import Image

N = 64


def image_to_grid(path, n=N) -> np.ndarray:
    """Return float32 (n,n) in [0,1]: grayscale, resized, min-max scaled. Flat image -> zeros (no fake signal)."""
    im = Image.open(path).convert("L").resize((n, n), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    return np.zeros((n, n), np.float32) if hi - lo < 1e-6 else (a - lo) / (hi - lo)


def grid_to_packets(g, step, thresh=0.6, source_id="IMG", delay=0) -> pd.DataFrame:
    """Cells above thresh become thermal packets in the PS1 packet schema (event_step=step, available_step=step+delay)."""
    idx = np.flatnonzero(g.ravel() >= thresh)
    return pd.DataFrame({"packet_id": [f"{source_id}_{step}_{i}" for i in idx], "source_id": source_id,
                         "cell_id": [f"C{i:04d}" for i in idx], "event_step": step, "available_step": step + delay,
                         "thermal_value": g.ravel()[idx], "thermal_unit": "fraction", "quality_hint": "image"})
