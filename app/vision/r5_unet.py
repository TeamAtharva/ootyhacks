"""R5: next-day fire U-Net, average of five trained copies (seeds 0 to 4).

Model, input steps and weights come from
https://github.com/mcybar/ndws-wildfire-spread (MIT, copyright 2026 Ming Yue Wu),
commit 9dcceadd2d2ca8dc5d2ddfbc422fe49df12f01f7, release weights-v1.
The layer names and STATS come from Google Research (Apache-2.0).
Both notices are in app/vision/weights/r5/.

External evidence only: 1 km squares, next day, trained on US fires. It never
feeds the PS1 forecast or the crew plan.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

WEIGHTS = Path(__file__).resolve().parent / "weights" / "r5" / "r5_seeds0-4.safetensors"
SEEDS = (0, 1, 2, 3, 4)
TILE = 64
PAD = 16
SOURCE_COMMIT = "9dcceadd2d2ca8dc5d2ddfbc422fe49df12f01f7"

# Layer order the model was trained with: (min, max, mean, standard deviation).
STATS = {
    "elevation": (0.0, 3141.0, 657.0, 649.0),
    "pdsi": (-6.1, 7.9, 0.0, 2.7),
    "NDVI": (-9821.0, 9996.0, 5158.0, 2467.0),
    "pr": (0.0, 44.5, 1.7, 4.5),
    "sph": (0.0, 1.0, 0.0072, 0.0043),
    "th": (0.0, 360.0, 190.3, 72.6),
    "tmmn": (253.2, 298.9, 281.1, 9.0),
    "tmmx": (253.2, 315.1, 295.2, 9.8),
    "vs": (0.0, 10.0, 3.9, 1.4),
    "erc": (0.0, 106.0, 37.0, 21.0),
    "population": (0.0, 2534.0, 26.0, 155.0),
    "PrevFireMask": (-1.0, 1.0, 0.0, 1.0),
}
LAYERS = tuple(STATS)
SCALED = tuple(n for n in LAYERS if n not in ("th", "vs", "PrevFireMask"))


def _block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class R5UNet(nn.Module):
    def __init__(self, in_ch=14):
        super().__init__()
        self.enc1, self.enc2 = _block(in_ch, 32), _block(32, 64)
        self.enc3, self.enc4 = _block(64, 128), _block(128, 256)
        self.up3, self.dec3 = nn.ConvTranspose2d(256, 128, 2, stride=2), _block(256, 128)
        self.up2, self.dec2 = nn.ConvTranspose2d(128, 64, 2, stride=2), _block(128, 64)
        self.up1, self.dec1 = nn.ConvTranspose2d(64, 32, 2, stride=2), _block(64, 32)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.enc3(F.max_pool2d(b, 2))
        d = self.enc4(F.max_pool2d(c, 2))
        c = self.dec3(torch.cat((self.up3(d), c), 1))
        b = self.dec2(torch.cat((self.up2(c), b), 1))
        return self.head(self.dec1(torch.cat((self.up1(b), a), 1)))


def build_inputs(raw, south_up=True):
    """Turn the 12 raw layers, each (B, 64, 64), into the model input (B, 14, 96, 96).

    `south_up` says row 0 is the southern edge, as in the NDWS copy we use; the
    model itself wants north first. Missing layers or non-finite values are an
    error: nothing is filled in.
    """
    missing = [n for n in LAYERS if n not in raw]
    if missing:
        raise ValueError(f"missing input layers: {', '.join(missing)}")
    x = {n: np.asarray(raw[n], dtype=np.float32) for n in LAYERS}
    shape = x["PrevFireMask"].shape
    if len(shape) != 3 or shape[1:] != (TILE, TILE):
        raise ValueError(f"layers must have shape (B, {TILE}, {TILE}), got {shape}")
    for n, v in x.items():
        if v.shape != shape:
            raise ValueError(f"layer {n} has shape {v.shape}, expected {shape}")
        if not np.isfinite(v).all():
            raise ValueError(f"layer {n} has missing or non-finite values")
    # Same rule as training: an impossible wind reading becomes no wind.
    bad = (x["th"] < 0) | (x["th"] > 360) | (x["vs"] < 0)
    x["th"], x["vs"] = np.where(bad, 0, x["th"]), np.where(bad, 0, x["vs"])
    t = {}
    for n, v in x.items():
        v = np.clip(v, *STATS[n][:2]).astype(np.float32)
        t[n] = torch.from_numpy((v[:, ::-1] if south_up else v).copy())
    scaled = [(t[n] - STATS[n][2]) / STATS[n][3] for n in SCALED]
    angle = torch.deg2rad(t["th"] + 180)
    wind = [t["vs"] * torch.sin(angle) / 4, t["vs"] * torch.cos(angle) / 4]
    fire = t["PrevFireMask"]
    layers = scaled + wind + [fire, torch.ones_like(fire), torch.zeros_like(fire)]
    return F.pad(torch.stack(layers, 1), (PAD,) * 4)


def load_models(path=WEIGHTS, device="cpu"):
    """The five trained copies, ready for `predict_batch`."""
    from safetensors.torch import load_file

    saved = load_file(str(path))
    models = []
    for s in SEEDS:
        p = f"s{s}."
        m = R5UNet()
        m.load_state_dict({k[len(p):]: v.float() if v.is_floating_point() else v
                           for k, v in saved.items() if k.startswith(p)})
        models.append(m.to(device).eval())
    return models


@torch.no_grad()
def predict_batch(models, raw, device="cpu", south_up=True):
    """Next-day fire probability (B, 64, 64), averaged over `models`, in input row order."""
    x = build_inputs(raw, south_up).to(device)
    c = slice(PAD, PAD + TILE)
    p = torch.stack([torch.sigmoid(m(x))[:, 0, c, c] for m in models]).mean(0).cpu().numpy()
    return (p[:, ::-1] if south_up else p).copy()


def convert(runs_dir, out=WEIGHTS):
    """Pack the upstream seed checkpoints into one half-precision safetensors file."""
    from safetensors.torch import save_file

    packed = {}
    for s in SEEDS:
        ck = torch.load(Path(runs_dir) / f"s{s}" / "ckpt.pt", map_location="cpu",
                        weights_only=True)
        for k, v in ck["best_model"].items():
            packed[f"s{s}.{k}"] = (v.half() if v.is_floating_point() else v).clone()
    save_file(packed, str(out), metadata={
        "source": "https://github.com/mcybar/ndws-wildfire-spread release weights-v1, run R5",
        "commit": SOURCE_COMMIT, "licence": "MIT, copyright 2026 Ming Yue Wu",
        "change": "five checkpoints packed together, stored as 16-bit floats",
        "seeds": json.dumps(SEEDS)})


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Pack the upstream R5 checkpoints into one file.")
    p.add_argument("runs_dir", help="folder with s0..s4/ckpt.pt")
    convert(p.parse_args().runs_dir)
