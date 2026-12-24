"""Isolated PS1/computer-vision evidence support for the Wildfire-FM transfer experiment.

Nothing in app/vision/wildfire_fm is called by PS1 replay, the API or the UI. Wildfire-FM is an
external California-trained 5 km / 12 h comparator, never PS1 100 m / 10 min evidence.

The experimental current-fire channel is defined here (not in the default zero-shot adapter):
channel 15 (`population`, unused/zero in the base adapter) holds visible current-fire state in
fraction 0..1, max(thermal_value * quality_hint) over available_step <= cutoff and
event_step >= cutoff - 6.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PS1 = ROOT / "app" / "ps1"
if str(PS1) not in sys.path:
    sys.path.insert(0, str(PS1))

from stages import visible, N  # noqa: E402
from mm import wfm_adapter as W  # noqa: E402

FIRE_STATE_CHANNEL = 15


def fire_state_mask(th, scn, cutoff):
    d = visible(th[th.scenario_id == scn], cutoff)
    d = d[d.event_step >= cutoff - 6]
    out = np.zeros((N, N), np.float32)
    if len(d):
        idx = d.cell_id.str[1:].astype(int).to_numpy()
        v = np.clip(np.nan_to_num(d.thermal_value.to_numpy(float) * d.quality_hint.to_numpy(float)), 0.0, 1.0)
        np.maximum.at(out, (idx // N, idx % N), v)
    return out


def build_input_with_fire(wx, ter, scn, cutoff, th):
    x = W.build_input(wx, ter, scn, cutoff)
    x[FIRE_STATE_CHANNEL] = fire_state_mask(th, scn, cutoff)
    return x
