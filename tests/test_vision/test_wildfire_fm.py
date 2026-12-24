"""Wildfire-FM adapter scope/contract checks.

Wildfire-FM is a California-trained 5 km / 12 h occupancy model; any score is external
zero-shot comparator evidence, never PS1 100 m / 10 min evidence.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
PS1 = ROOT / "app" / "ps1"
if str(PS1) not in sys.path:
    sys.path.insert(0, str(PS1))


def _weights_root():
    base = os.environ.get("FIRELINE_SOTA_WEIGHTS")
    if not base:
        return None
    p = Path(base) / "RAI-Lab__Wildfire-FM"
    return p if p.is_dir() else None


def test_adapter_keeps_scope_explicit_in_source():
    text = (ROOT / "app" / "ps1" / "mm" / "wfm_adapter.py").read_text(encoding="utf-8")
    for token in ("5 km", "12 h", "California", "not PS1 100 m / 10 min"):
        assert token in text


def test_adapter_contract_and_score_when_weights_available():
    if _weights_root() is None:
        pytest.skip("Wildfire-FM weights not local; set FIRELINE_SOTA_WEIGHTS to the folder holding RAI-Lab__Wildfire-FM")

    from mm import wfm_adapter as W

    assert "5 km" in W.MODEL_SCOPE and "12 h" in W.MODEL_SCOPE
    assert "California" in W.MODEL_SCOPE and "not PS1 100 m / 10 min" in W.MODEL_SCOPE

    wx = pd.DataFrame({
        "scenario_id": ["CAL01", "CAL01"],
        "event_step": [10, 10],
        "available_step": [10, 10],
        "wind_speed": [5.0, 7.0],
        "wind_from_deg": [90.0, 270.0],
        "temp_c": [20.0, 22.0],
        "humidity_pct": [40.0, 60.0],
    })
    yy, xx = np.meshgrid(np.arange(64) * 100.0, np.arange(64) * 100.0, indexing="ij")
    ter = pd.DataFrame({
        "y_m": yy.ravel(), "x_m": xx.ravel(),
        "land_cover": np.tile(["grass", "shrub", "forest", "rock"], 1024),
        "fuel_density": np.full(4096, 0.5),
    })

    x = W.build_input(wx, ter, "CAL01", 10)
    assert x.shape == (16, 64, 64) and x.dtype == np.float32
    assert np.isfinite(x).all()
    assert 280.0 < float(x[0, 0, 0]) < 310.0          # t2m native Kelvin
    assert 200.0 < float(x[1, 0, 0]) <= float(x[0, 0, 0]) + 1e-4  # d2m native Kelvin, <= t2m
    assert np.allclose(x[10], 1.0)                   # firewx_valid
    assert set(np.unique(x[11])).issubset({0.0, 1.0})  # static_valid
    assert set(np.unique(x[12])).issubset({0.0, 101.0, 142.0, 161.0})
    assert 0.0 <= float(x[13].min()) and float(x[13].max()) <= 100.0

    p = W.score(wx, ter, "CAL01", 10)
    assert p.shape == (64, 64) and np.isfinite(p).all()
    assert 0.0 <= float(p.min()) and float(p.max()) <= 1.0


def test_experimental_fire_channel_is_visible_only_when_weights_available():
    if _weights_root() is None:
        pytest.skip("Wildfire-FM weights not local; set FIRELINE_SOTA_WEIGHTS to the folder holding RAI-Lab__Wildfire-FM")

    from app.vision.wildfire_fm.features import FIRE_STATE_CHANNEL, fire_state_mask

    assert FIRE_STATE_CHANNEL == 15
    th = pd.DataFrame({
        "scenario_id": ["SYN100"] * 3,
        "cell_id": ["C0000", "C0001", "C0000"],
        "event_step": [8, 8, 8],
        "available_step": [9, 9, 20],
        "thermal_value": [0.4, 0.9, 0.9],
        "quality_hint": [1.0, 0.5, 1.0],
    })
    m = fire_state_mask(th, "SYN100", 10)
    assert m.shape == (64, 64)
    assert np.isclose(m[0, 0], 0.4)   # future available_step=20 reading must not leak
    assert np.isclose(m[0, 1], 0.45)
    assert float(m.min()) >= 0.0 and float(m.max()) <= 1.0
