"""SFSU U-Net preprocessing/channel contract on tiny synthetic arrays."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.vision.sfsu_preprocessing import (  # noqa: E402
    NDWS_CHANNELS,
    apply_missing_rules,
    clean_features,
    to_inputs,
)

STATS = {
    name: {"lower": -10.0, "upper": 10.0, "median": 0.0, "mean": 0.0, "std": 1.0}
    for name in ("NDVI", "elevation", "erc", "pdsi", "population", "pr", "sph", "tmmn", "tmmx", "vs")
}


def raw_tile():
    shape = (4, 4)
    return {
        "NDVI": np.full(shape, 0.5, np.float32),
        "elevation": np.full(shape, 500.0, np.float32),
        "erc": np.full(shape, 20.0, np.float32),
        "pdsi": np.full(shape, -1.0, np.float32),
        "population": np.full(shape, 0.0, np.float32),
        "pr": np.full(shape, 0.0, np.float32),
        "sph": np.full(shape, 0.005, np.float32),
        "th": np.full(shape, 90.0, np.float32),
        "tmmn": np.full(shape, 280.0, np.float32),
        "tmmx": np.full(shape, 300.0, np.float32),
        "vs": np.full(shape, 3.0, np.float32),
        "PrevFireMask": np.full(shape, -1.0, np.float32),
    }


def test_to_inputs_channel_order_and_prev_fire_unknown():
    cleaned = clean_features(raw_tile(), STATS)
    inputs = to_inputs(cleaned)
    assert inputs.shape == (len(NDWS_CHANNELS), 4, 4) == (13, 4, 4)
    # wind direction 90 degrees -> sin 1, cos 0
    assert inputs[1] == pytest.approx(1.0)
    assert inputs[2] == pytest.approx(0.0, abs=1e-6)
    # PrevFireMask -1 is unknown, not fire.
    assert inputs[12].sum() == 0.0
    # Standardized NDVI: (0.5 - 0)/1 = 0.5; log1p(0)=0 -> z-score 0.
    assert inputs[9] == pytest.approx(0.5, abs=1e-5)
    assert inputs[10] == pytest.approx(0.0, abs=1e-6)


def test_shared_zero_fill_becomes_nan_and_nan_wind_is_zero():
    raw = raw_tile()
    for name in ("tmmn", "tmmx", "vs", "sph", "erc", "th"):
        raw[name][:] = 0.0
    missing = apply_missing_rules(raw)
    for name in ("tmmn", "tmmx", "vs", "sph", "erc", "th"):
        assert np.isnan(missing[name]).all()
    cleaned = clean_features(raw, STATS)
    # Wind direction has no statistics entry and stays NaN (channels map it to 0, 0).
    assert np.isnan(cleaned["th"]).all()
    assert all(np.isfinite(cleaned[name]).all() for name in cleaned if name != "th")
    inputs = to_inputs(cleaned)
    assert np.isfinite(inputs).all()
    assert np.allclose(inputs[1], 0.0) and np.allclose(inputs[2], 0.0)


def test_negative_precipitation_rule():
    raw = raw_tile()
    raw["pr"][0, 0] = -0.5
    raw["pr"][0, 1] = -5.0
    cleaned = clean_features(raw, STATS)
    # -0.5 mm becomes 0 before log1p/standardization; -5 mm is missing -> median fill.
    assert cleaned["pr"][0, 0] == pytest.approx(0.0, abs=1e-6)
    assert cleaned["pr"][0, 1] == pytest.approx(0.0, abs=1e-6)
