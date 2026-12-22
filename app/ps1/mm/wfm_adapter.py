"""Wildfire-FM zero-shot adapter: our 64x64 grid -> 16-channel input -> 5 seed U-Nets -> per-cell score.
Channel contract: sota_models/weights/RAI-Lab__Wildfire-FM/models/wildfire_fm/input_channels.json (native units, no normalisation).
Assumptions (TODO confirm): weather uniform over grid (station mean, last 6 steps); fuel code / canopy are proxies from land_cover / fuel_density;
housing & population = 0. Model was trained on 5 km California with 12 h lead; we run it unmodified at 100 m / 10 min."""
import os, sys, numpy as np, torch
# FIRELINE_SOTA_WEIGHTS = folder that holds RAI-Lab__Wildfire-FM (https://huggingface.co/RAI-Lab/Wildfire-FM)
WD = os.path.join(os.environ.get("FIRELINE_SOTA_WEIGHTS", ""), "RAI-Lab__Wildfire-FM")
if not os.path.isdir(WD):
    raise ImportError("Wildfire-FM weights not found: set FIRELINE_SOTA_WEIGHTS to the folder holding RAI-Lab__Wildfire-FM")
sys.path.insert(0, os.path.join(WD, "models", "wildfire_fm"))
from modeling_unet import UNetSmallFlex
from stages import visible, N
FUEL_CODE = {"grass": 101, "shrub": 142, "forest": 161}  # FBFM40 proxy codes
_models = None
def models():
    global _models
    if _models is None:
        _models = []
        for s in (1, 7, 42, 99, 123):
            m = UNetSmallFlex(in_ch=16, base=32, dropout=0.1, norm_type="group", norm_groups=8, use_aux_spatial_head=True)
            ck = torch.load(os.path.join(WD, "models", "wildfire_fm", "checkpoints", f"seed_{s}", "best_firms_prauc.pt"), map_location="cpu")
            m.load_state_dict(ck.get("model", ck)); m.eval(); _models.append(m)
    return _models
def build_input(wx, ter, scn, cutoff):
    w = visible(wx[wx.scenario_id == scn], cutoff); w = w[w.event_step >= cutoff - 6]
    t = float(w.temp_c.mean()) if len(w) else 25.0; h = float(w.humidity_pct.mean()) if len(w) else 50.0
    a = np.deg2rad(w.wind_from_deg) if len(w) else np.array([0.0])
    sp = w.wind_speed if len(w) else np.array([0.0])
    u = float((-sp * np.sin(a)).mean()); v = float((-sp * np.cos(a)).mean())
    g = np.log(max(h, 1) / 100) + 17.27 * t / (237.3 + t); d2m = 237.3 * g / (17.27 - g)  # Magnus dew point
    x = np.zeros((16, N, N), np.float32)
    x[0] = t + 273.15; x[1] = d2m + 273.15; x[2] = u; x[3] = v; x[5] = 101325.0; x[6] = 1000.0; x[7] = 24000.0; x[10] = 1.0
    r = (ter.y_m // 100).astype(int).clip(0, N - 1); c = (ter.x_m // 100).astype(int).clip(0, N - 1)
    x[11][r, c] = 1.0
    x[12][r, c] = ter.land_cover.map(FUEL_CODE).fillna(0).to_numpy()
    x[13][r, c] = (ter.fuel_density.fillna(0) * 100).to_numpy()
    return x
@torch.no_grad()
def score(wx, ter, scn, cutoff):
    x = torch.from_numpy(build_input(wx, ter, scn, cutoff))[None]
    p = np.mean([torch.sigmoid(m(x)).numpy() for m in models()], 0)[0, 0]
    return p  # [N,N] occupancy prob, row=y col=x
