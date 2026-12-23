"""The satellite model we ship: strict inputs, and the saved files load and run offline."""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from app.vision import r5_unet as r5  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def raw_layers(batch=1):
    rng = np.random.default_rng(0)
    out = {}
    for name in r5.LAYERS:
        lo, hi = r5.STATS[name][:2]
        out[name] = rng.uniform(lo, hi, (batch, 64, 64)).astype(np.float32)
    out["PrevFireMask"] = (rng.random((batch, 64, 64)) < 0.02).astype(np.float32)
    return out


def test_missing_layer_is_refused():
    raw = raw_layers()
    del raw["erc"]
    with pytest.raises(ValueError, match="missing input layers.*erc"):
        r5.build_inputs(raw)


def test_wrong_size_and_bad_numbers_are_refused():
    small = {k: v[:, :32, :32] for k, v in raw_layers().items()}
    with pytest.raises(ValueError, match="shape"):
        r5.build_inputs(small)
    raw = raw_layers()
    raw["tmmx"][0, 3, 3] = np.nan
    with pytest.raises(ValueError, match="tmmx"):
        r5.build_inputs(raw)


def test_input_shape_and_impossible_wind():
    raw = raw_layers()
    raw["vs"][0, 0, 0] = -5.0
    x = np.asarray(r5.build_inputs(raw))
    assert x.shape == (1, 14, 96, 96)
    assert np.isfinite(x).all()


def test_saved_copies_average_to_probabilities():
    models = r5.load_models()
    assert len(models) == len(r5.SEEDS) == 5
    raw = raw_layers()
    p = np.asarray(r5.predict_batch(models, raw))
    assert p.shape == (1, 64, 64)
    assert ((p >= 0) & (p <= 1)).all()
    singles = [np.asarray(r5.predict_batch([m], raw)) for m in models]
    np.testing.assert_allclose(p, np.mean(singles, axis=0), atol=1e-5)


def test_row_order_flag_only_flips_the_map():
    models = r5.load_models()[:1]
    raw = raw_layers()
    flipped = {k: v[:, ::-1].copy() for k, v in raw.items()}
    a = np.asarray(r5.predict_batch(models, raw, south_up=True))
    b = np.asarray(r5.predict_batch(models, flipped, south_up=False))
    np.testing.assert_allclose(a, b[:, ::-1], atol=1e-5)


def test_licence_notices_ship_with_the_weights():
    folder = Path(r5.WEIGHTS).parent
    assert "MIT" in (folder / "LICENSE").read_text(encoding="utf-8")
    assert "Apache" in (folder / "NOTICE").read_text(encoding="utf-8")


def test_scores_file_is_labelled_and_beats_fire_stays_put():
    d = json.loads((ROOT / "docs/vision/r5_eval.json").read_text(encoding="utf-8"))
    assert d["not_ps1_data"] is True and d["tiles_evaluated"] == 1689
    m = d["metrics"]
    assert m["average_of_five"]["pr_auc_spread"] > m["persistence"]["pr_auc_spread"]
