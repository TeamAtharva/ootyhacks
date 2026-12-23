"""CPU-safe fixture tests for the compact U-Net training loop (no raw data/network)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.vision.ndws import FEATURES, TARGET  # noqa: E402
from app.vision.sfsu_unet import UNet  # noqa: E402
from app.vision.unet_train import (  # noqa: E402
    build_device_input_cache,
    cached_batches,
    iter_split_batches,
    predict_cached,
    predict_split,
    raw_to_inputs,
    train_epoch,
    weighted_bce_loss,
)

STATS = {
    name: {"lower": -10.0, "upper": 10.0, "median": 0.0, "mean": 0.0, "std": 1.0}
    for name in ("NDVI", "elevation", "erc", "pdsi", "population", "pr", "sph", "tmmn", "tmmx", "vs")
}


class _FakeArray:
    def __init__(self, chunks):
        self.chunks = chunks


class _FakeSplit:
    """Minimal NDWSSplit-compatible object backed by tiny synthetic arrays."""

    def __init__(self, n_tiles=3):
        self.n_tiles = n_tiles
        rng = np.random.default_rng(0)
        shape = (n_tiles, 64, 64)
        self.data = {
            "NDVI": np.full(shape, 0.4, np.float32),
            "elevation": np.full(shape, 500.0, np.float32),
            "erc": np.full(shape, 20.0, np.float32),
            "pdsi": np.full(shape, -1.0, np.float32),
            "population": rng.uniform(0.0, 5.0, size=shape).astype(np.float32),
            "pr": rng.uniform(0.0, 2.0, size=shape).astype(np.float32),
            "sph": np.full(shape, 0.005, np.float32),
            "th": rng.uniform(0, 360, size=shape).astype(np.float32),
            "tmmn": np.full(shape, 280.0, np.float32),
            "tmmx": np.full(shape, 300.0, np.float32),
            "vs": np.full(shape, 3.0, np.float32),
            "PrevFireMask": np.zeros(shape, np.float32),
        }
        self.data["PrevFireMask"][:, 1:3, 1:3] = 1.0
        self.data["PrevFireMask"][:, 5, 5] = -1.0
        labels = np.zeros(shape, dtype=np.float32)
        labels[:, 2:6, 3:7] = 1.0
        labels[:, 0, 0] = -1.0
        self.data[TARGET] = labels
        self.reads = []

    def array(self, name):
        return _FakeArray((2, 16, 32))

    def read(self, name, start=0, stop=None):
        self.reads.append((name, start, stop))
        return self.data[name][start:stop]


def test_weighted_bce_loss_ignores_unknown_and_upweights_fire():
    # All three pixels have logit 0 -> BCE = log(2). Two valid: one fire (x3), one no-fire (x1);
    # the third unknown (-1) must not contribute.
    logits = torch.zeros(1, 1, 3)
    targets = torch.tensor([[[1.0, 0.0, -1.0]]])
    loss = weighted_bce_loss(logits, targets, positive_weight=3.0)
    expected = torch.log(torch.tensor(2.0))
    assert torch.isclose(loss, expected, atol=1e-6)


def test_iter_split_batches_is_sequential_and_returns_13_channels():
    split = _FakeSplit(n_tiles=3)
    batches = list(iter_split_batches(split, STATS, batch_size=2, include_target=True))
    assert [b[0] for b in batches] == [0, 2]
    assert batches[0][1].shape == (2, 13, 64, 64)
    assert batches[1][1].shape == (1, 13, 64, 64)
    assert batches[0][2].shape == (2, 64, 64)
    np.testing.assert_array_equal(batches[0][2], split.data[TARGET][0:2])
    assert np.isfinite(batches[0][1]).all()
    # Test 3x3 channel order uses PrevFireMask == 1 as prev_fire (unknown -1 is not fire).
    assert np.count_nonzero(batches[0][1][:, 12] == 1.0) > 0


def test_train_epoch_updates_weights_and_predict_split_shape():
    torch.manual_seed(0)
    model = UNet(in_ch=13, enc_channels=[4, 8, 16], bottleneck_ch=16, dropout=0.0)
    before = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    split = _FakeSplit(n_tiles=3)
    batches = list(iter_split_batches(split, STATS, batch_size=2, include_target=True))
    stats = train_epoch(model, batches, optimizer, "cpu", positive_weight=3.0)
    assert stats["steps"] == 2
    assert stats["tiles"] == 3
    assert np.isfinite(stats["loss"])
    assert any(not torch.equal(a, b.detach()) for a, b in zip(before, model.parameters()))
    probs = predict_split(model, split, STATS, "cpu", batch_size=2)
    assert probs.shape == (3, 64, 64)
    assert np.isfinite(probs).all()
    assert probs.min() >= 0.0 and probs.max() <= 1.0


def test_device_input_cache_and_cached_batches():
    split = _FakeSplit(n_tiles=3)
    x_cache, y_cache = build_device_input_cache(split, STATS, "cpu", include_target=True, batch_size=2)
    assert x_cache.shape == (3, 13, 64, 64)
    assert x_cache.dtype == torch.float16
    assert y_cache.shape == (3, 64, 64)
    assert y_cache.dtype == torch.int8
    batches = list(cached_batches(x_cache, y_cache, batch_size=2))
    assert [b[0] for b in batches] == [0, 2]
    assert batches[0][1].shape == (2, 13, 64, 64)
    assert batches[1][1].shape == (1, 13, 64, 64)
    torch.manual_seed(0)
    model = UNet(in_ch=13, enc_channels=[4, 8, 16], bottleneck_ch=16, dropout=0.0)
    probs = predict_cached(model, x_cache, "cpu", batch_size=2)
    assert probs.shape == (3, 64, 64)
    assert np.isfinite(probs).all()
    assert probs.min() >= 0.0 and probs.max() <= 1.0


def test_raw_to_inputs_shape_and_finite():
    shape = (2, 8, 8)
    raw = {
        "NDVI": np.full(shape, 0.4, np.float32),
        "elevation": np.full(shape, 500.0, np.float32),
        "erc": np.full(shape, 20.0, np.float32),
        "pdsi": np.full(shape, -1.0, np.float32),
        "population": np.full(shape, 1.0, np.float32),
        "pr": np.full(shape, 0.5, np.float32),
        "sph": np.full(shape, 0.005, np.float32),
        "th": np.full(shape, np.nan, np.float32),
        "tmmn": np.full(shape, 280.0, np.float32),
        "tmmx": np.full(shape, 300.0, np.float32),
        "vs": np.full(shape, 3.0, np.float32),
        "PrevFireMask": np.full(shape, -1.0, np.float32),
    }
    inputs = raw_to_inputs(raw, STATS)
    assert inputs.shape == (2, 13, 8, 8)
    assert np.isfinite(inputs).all()
