"""CPU-safe fixture tests for ASUFM (model) and the local NDWS zarr adapter."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.vision.asufm.config import (  # noqa: E402
    INPUT_FEATURES,
    SIX_FEATURES,
    ASUFMConfig,
    get_asfum_6_configs,
    get_asufm_12_configs,
)
from app.vision.asufm.data import (  # noqa: E402
    DATA_STATS,
    build_cache,
    clip_and_normalize,
    iter_split_batches,
    raw_target,
    raw_to_inputs,
    spread_mask,
    valid_mask,
)
from app.vision.asufm.model import ASUFM, FocalModulation  # noqa: E402
from app.vision.asufm.train import weighted_bce_loss  # noqa: E402
from app.vision.ndws import FEATURES as NDWS_FEATURES  # noqa: E402


def _raw_batch(batch: int = 2, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    raw = {}
    for name in INPUT_FEATURES:
        lo, hi = DATA_STATS[name][:2]
        raw[name] = rng.uniform(lo, hi, (batch, 64, 64)).astype(np.float32)
    raw["PrevFireMask"] = (rng.random((batch, 64, 64)) < 0.05).astype(np.float32)
    raw["PrevFireMask"][0, 0, 0] = -1.0
    return raw


def _raw_targets(batch: int = 2) -> np.ndarray:
    y = np.zeros((batch, 64, 64), dtype=np.float32)
    y[:, 2:5, 7:10] = 1.0
    y[0, 0, 0] = -1.0
    return y


class _FakeArray:
    def __init__(self, chunks):
        self.chunks = chunks


class _FakeSplit:
    """Minimal NDWSSplit-compatible fixture split backed by tiny arrays."""

    def __init__(self, n_tiles: int = 5):
        self.n_tiles = n_tiles
        rng = np.random.default_rng(1)
        shape = (n_tiles, 64, 64)
        self.data = {}
        for name in INPUT_FEATURES:
            if name == "PrevFireMask":
                arr = (rng.random(shape) < 0.03).astype(np.float32)
                arr[:, 0, 0] = -1.0
                self.data[name] = arr
            else:
                lo, hi = DATA_STATS[name][:2]
                self.data[name] = rng.uniform(lo, hi, shape).astype(np.float32)
        target = np.zeros(shape, dtype=np.float32)
        target[:, 1:4, 1:4] = 1.0
        target[:, 0, 1] = -1.0
        self.data["FireMask"] = target
        self.reads = []

    def array(self, name):
        return _FakeArray((2, 16, 32))

    def read(self, name, start=0, stop=None):
        self.reads.append((name, start, stop))
        return self.data[name][start:stop]


# --------------------------------------------------------------------------
# Config / model
# --------------------------------------------------------------------------
def test_config_matches_verified_reference_values():
    cfg = get_asufm_12_configs()
    assert cfg.image_size == 64 and cfg.patch_size == 4
    assert cfg.in_chans == 12 and cfg.embed_dim == 96
    assert cfg.depths == (2, 2, 2, 2)
    assert cfg.num_heads == (3, 6, 12, 24)
    assert cfg.window_size == 8 and cfg.mlp_ratio == 4.0
    assert cfg.focal is True and cfg.mode == "swin"
    assert cfg.focal_level == 1 and cfg.focal_window == 3 and cfg.focal_factor == 2
    assert get_asfum_6_configs().in_chans == 6
    assert INPUT_FEATURES == (
        "elevation", "th", "vs", "tmmn", "tmmx", "sph",
        "pr", "pdsi", "NDVI", "population", "erc", "PrevFireMask",
    )
    assert SIX_FEATURES == (
        "elevation", "th", "sph", "pr", "NDVI", "PrevFireMask",
    )


def test_full_model_forward_shape_and_parameter_count():
    model = ASUFM(get_asufm_12_configs(), num_classes=1).eval()
    # Matches upstream fire-asufm (including the unused decoder FM modules
    # and the duplicate patch_embed module).
    assert sum(p.numel() for p in model.parameters()) == 35_057_056
    state = model.state_dict()
    assert "encoder.layers.0.blocks.0.modulation.f.weight" in state
    assert "decoder.layers_up.1.blocks.0.modulation.f.weight" in state
    assert "patch_embed.proj.weight" in state
    assert "encoder.patch_embed.proj.weight" in state
    assert state["encoder.patch_embed.proj.weight"].shape[1] == 12
    assert state["patch_embed.proj.weight"].shape[1] == 4  # upstream quirk
    with torch.no_grad():
        logits = model(torch.zeros(1, 12, 64, 64))
    assert logits.shape == (1, 1, 64, 64)
    assert torch.isfinite(logits).all()
    with pytest.raises(ValueError, match="Input image size"):
        model.eval()(torch.zeros(1, 12, 32, 32))


def test_six_channel_model_forward_shape():
    model = ASUFM(get_asfum_6_configs()).eval()
    assert model.config.in_chans == 6
    with torch.no_grad():
        out = model(torch.zeros(2, 6, 64, 64))
    assert out.shape == (2, 1, 64, 64)


def test_tiny_model_forward_backward_reaches_focal_and_attention():
    cfg = ASUFMConfig(
        in_chans=12,
        embed_dim=16,
        depths=(1, 1, 1, 1),
        num_heads=(1, 2, 4, 8),
        window_size=4,
        drop_path_rate=0.0,
        focal=True,
        focal_level=2,
        focal_window=3,
        focal_factor=2,
    )
    torch.manual_seed(0)
    model = ASUFM(cfg)
    x = torch.randn(2, 12, 64, 64)
    logits = model(x)
    assert logits.shape == (2, 1, 64, 64)
    y = torch.zeros(2, 64, 64)
    y[:, 3:6, 4:8] = 1.0
    y[0, 0, 0] = -1.0
    loss = weighted_bce_loss(logits, y, positive_weight=3.0)
    assert torch.isfinite(loss)
    loss.backward()
    fm_grad = model.encoder.layers[0].blocks[0].modulation.f.weight.grad
    assert fm_grad is not None and torch.isfinite(fm_grad).all()
    assert fm_grad.abs().sum() > 0
    att_grad = model.encoder.layers[0].blocks[0].attn.qkv.weight.grad
    assert att_grad is not None and torch.isfinite(att_grad).all()
    up_grad = model.decoder.up.expand.weight.grad
    assert up_grad is not None and torch.isfinite(up_grad).all()


def test_focal_modulation_shape_and_levels():
    fm = FocalModulation(16, focal_window=3, focal_level=2, focal_factor=2).eval()
    assert fm.kernel_sizes == [3, 5]
    with torch.no_grad():
        out = fm(torch.randn(2, 8, 8, 16))
    assert out.shape == (2, 8, 8, 16)
    assert torch.isfinite(out).all()


def test_model_is_deterministic_in_eval_and_accepts_numpy_mapping():
    torch.manual_seed(1)
    model = ASUFM(get_asufm_12_configs()).eval()
    x = torch.randn(1, 12, 64, 64)
    with torch.no_grad():
        a = model(x)
        b = model(x)
    torch.testing.assert_close(a, b, atol=0, rtol=0)


# --------------------------------------------------------------------------
# Data adapter
# --------------------------------------------------------------------------
def test_data_stats_order_and_local_ndws_mapping():
    assert tuple(NDWS_FEATURES) == INPUT_FEATURES
    assert len(INPUT_FEATURES) == 12
    assert DATA_STATS["elevation"] == (0.0, 3141.0, 657.3003, 649.0147)
    assert DATA_STATS["th"] == (0.0, 360.0, 190.32976, 72.59854)
    assert DATA_STATS["tmmn"][0] == 253.15
    assert DATA_STATS["sph"] == (0.0, 1.0, 0.0071658953, 0.0042835088)
    assert DATA_STATS["PrevFireMask"] == (-1.0, 1.0, 0.0, 1.0)


def test_raw_to_inputs_matches_clip_zscore_in_exact_channel_order():
    raw = _raw_batch(batch=2)
    # Force clipping on a few channels.
    raw["elevation"][0, 0, 0] = -50.0
    raw["elevation"][0, 0, 1] = 5000.0
    raw["th"][1, 2, 3] = 720.0
    raw["pr"][0, 5, 5] = 100.0
    raw["PrevFireMask"][0, 0, 0] = -1.0
    x = raw_to_inputs(raw)
    assert x.shape == (2, 12, 64, 64) and x.dtype == np.float32
    assert np.isfinite(x).all()
    for ch, name in enumerate(INPUT_FEATURES):
        expected = clip_and_normalize(raw[name], name)
        np.testing.assert_allclose(x[:, ch], expected, rtol=0, atol=1e-6)
    # PrevFireMask is clipped to [-1, 1] and has mean 0 / std 1 -> unchanged.
    np.testing.assert_array_equal(x[:, 11], raw["PrevFireMask"])
    # Clip bounds: elevation 5000 clips to 3141 -> (3141-657.3003)/649.0147.
    assert np.isclose(x[0, 0, 0, 0], (0.0 - 657.3003) / 649.0147, atol=1e-5)
    assert np.isclose(x[0, 0, 0, 1], (3141.0 - 657.3003) / 649.0147, atol=1e-5)
    # Distinct channel values prove order follows INPUT_FEATURES.
    raw_distinct = {
        name: np.full((1, 64, 64), float(i), dtype=np.float32)
        for i, name in enumerate(INPUT_FEATURES)
    }
    raw_distinct["th"] = np.full((1, 64, 64), 180.0, dtype=np.float32)
    xd = raw_to_inputs(raw_distinct)
    for ch, name in enumerate(INPUT_FEATURES):
        np.testing.assert_allclose(xd[:, ch], clip_and_normalize(raw_distinct[name], name))


def test_six_feature_subset_matches_canonical_order():
    raw = _raw_batch()
    x12 = raw_to_inputs(raw, INPUT_FEATURES)
    x6 = raw_to_inputs(raw, SIX_FEATURES)
    assert x6.shape == (2, 6, 64, 64)
    expected_channels = [INPUT_FEATURES.index(name) for name in SIX_FEATURES]
    np.testing.assert_array_equal(x6, x12[:, expected_channels])
    with pytest.raises(ValueError, match="canonical NDWS order"):
        raw_to_inputs(raw, ("th", "elevation"))
    with pytest.raises(ValueError, match="unknown ASUFM input features"):
        raw_to_inputs(raw, ("elevation", "bogus"))
    with pytest.raises(ValueError, match="duplicate"):
        raw_to_inputs(raw, ("elevation", "elevation"))


def test_adapter_rejects_missing_nonfinite_and_bad_shapes():
    raw = _raw_batch()
    del raw["erc"]
    with pytest.raises(ValueError, match="missing input features.*erc"):
        raw_to_inputs(raw)
    raw = _raw_batch()
    raw["tmmx"][0, 3, 3] = np.nan
    with pytest.raises(ValueError, match="tmmx"):
        raw_to_inputs(raw)
    raw = _raw_batch()
    small = {k: v[:, :32, :32].copy() for k, v in raw.items()}
    with pytest.raises(ValueError, match="shape"):
        raw_to_inputs(small)
    raw = _raw_batch()
    raw["pdsi"] = raw["pdsi"][0]
    with pytest.raises(ValueError, match="shape"):
        raw_to_inputs(raw)


def test_raw_target_and_valid_spread_masks():
    y = _raw_targets()
    t = raw_target({"FireMask": y})
    assert t.dtype == np.int8 and t.shape == (2, 64, 64)
    assert set(np.unique(t)).issubset({-1, 0, 1})
    prev = np.zeros_like(y)
    prev[:, 2:4, 2:4] = 1.0
    valid = valid_mask(t)
    spread = spread_mask(t, prev)
    assert valid[0, 0, 0] == np.bool_(False)
    assert valid.sum() == 2 * 4096 - 1  # 1 unknown pixel excluded
    assert spread[0, 2, 2] == np.bool_(False)  # prev == 1 -> not spread
    assert spread[0, 2, 9] == np.bool_(True)  # prev == 0 and label == 1
    assert spread[0, 0, 0] == np.bool_(False)  # unknown label excluded
    assert spread.sum() == valid.sum() - int(((prev == 1) & valid).sum())
    with pytest.raises(ValueError, match="-1, 0, 1"):
        raw_target({"FireMask": np.full((1, 64, 64), 2.0, dtype=np.float32)})
    with pytest.raises(ValueError, match="non-finite"):
        raw_target({"FireMask": np.full((1, 64, 64), np.nan, dtype=np.float32)})


def test_iter_split_batches_is_sequential_aligned_to_chunks():
    split = _FakeSplit(n_tiles=5)
    batches = list(iter_split_batches(split, batch_size=2, include_target=True))
    assert [b[0] for b in batches] == [0, 2, 4]
    assert [b[1].shape for b in batches] == [(2, 12, 64, 64), (2, 12, 64, 64), (1, 12, 64, 64)]
    assert all(b[2].shape == b[1].shape[:1] + (64, 64) for b in batches)
    np.testing.assert_array_equal(
        batches[0][1], raw_to_inputs({k: split.data[k][0:2] for k in INPUT_FEATURES})
    )
    np.testing.assert_array_equal(batches[0][2], split.data["FireMask"][0:2])
    assert np.isfinite(batches[2][1]).all()
    # Reading stops at the requested stop tile, in stored order.
    split2 = _FakeSplit(n_tiles=5)
    limited = list(iter_split_batches(split2, batch_size=2, start=1, stop=4))
    assert [b[0] for b in limited] == [1, 3]
    assert limited[-1][1].shape == (1, 12, 64, 64)


def test_build_cache_dtypes_and_values():
    split = _FakeSplit(n_tiles=5)
    x_cache, y_cache = build_cache(split, INPUT_FEATURES)
    assert x_cache.shape == (5, 12, 64, 64) and x_cache.dtype == np.float16
    assert y_cache.shape == (5, 64, 64) and y_cache.dtype == np.int8
    expected0 = raw_to_inputs({k: split.data[k][0:2] for k in INPUT_FEATURES}).astype(np.float16)
    np.testing.assert_array_equal(x_cache[0:2], expected0)
    np.testing.assert_array_equal(y_cache, split.data["FireMask"].astype(np.int8))
    assert np.isfinite(x_cache.astype(np.float32)).all()

    x6, y6 = build_cache(split, SIX_FEATURES, include_target=False, stop=3)
    assert x6.shape == (3, 6, 64, 64) and x6.dtype == np.float16
    assert y6 is None


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------
def test_weighted_bce_ignores_unknown_and_weights_fire():
    # Valid pixels: one fire (weight 3), one no-fire (weight 1). Unknown -1 ignored.
    logits = torch.zeros(1, 1, 3)
    targets = torch.tensor([[[1.0, 0.0, -1.0]]])
    loss = weighted_bce_loss(logits, targets, positive_weight=3.0)
    expected = (3.0 * torch.log(torch.tensor(2.0)) + 1.0 * torch.log(torch.tensor(2.0))) / 2.0
    assert torch.isclose(loss, expected, atol=1e-6)
    # Changing the logit at the unknown pixel must not change the loss.
    logits2 = torch.tensor([[[0.0, 0.0, 50.0]]])
    loss2 = weighted_bce_loss(logits2, targets, positive_weight=3.0)
    assert torch.isclose(loss, loss2, atol=1e-6)
    # All-unknown batch is guarded (no NaN).
    all_unknown = torch.full((1, 1, 2), -1.0)
    assert torch.isfinite(weighted_bce_loss(torch.zeros(1, 1, 2), all_unknown))


def test_licence_notice_and_citations_ship_with_code():
    folder = ROOT / "app/vision/asufm"
    license_text = (folder / "LICENSE").read_text(encoding="utf-8")
    notice = (folder / "NOTICE").read_text(encoding="utf-8")
    assert "Apache License" in license_text and "Version 2.0" in license_text
    assert "bronteee/fire-asufm" in notice
    assert "688dda94dec9e3b22f149f2b9335d3b38fd2277f" in notice
    assert "10.1109/CAI59869.2024.00278" in notice
    model_src = (folder / "model.py").read_text(encoding="utf-8")
    assert "10.1109/CAI59869.2024.00278" in (folder / "__init__.py").read_text(encoding="utf-8")
    assert "Apache" in model_src


def test_eval_json_is_labelled_and_has_required_metrics():
    d = json.loads((ROOT / "docs/vision/asufm_eval.json").read_text(encoding="utf-8"))
    assert d["external_dataset_only"] is True
    assert d["not_ps1_data"] is True
    assert d["not_ps1_cal01_evidence"] is True
    assert d["evaluated"] is True and d["run"] is True
    for key in ("pr_auc_all", "pr_auc_spread", "brier_all", "brier_spread"):
        assert isinstance(d[key], float) and np.isfinite(d[key])
    pc = d["positive_counts"]
    assert pc["tiles"] == d["tiles_evaluated"] == 1689
    assert pc["valid_cells"] == 6_727_699
    assert pc["next_day_positives"] == 84_331
    assert pc["spread_positives"] == 60_758
    agg = d["per_tile_aggregates"]
    assert agg["total_tiles"] == 1689
    assert agg["tiles_with_next_positive"] == 1487
    assert agg["tiles_with_spread_positive"] == 1464
    for key in ("config", "device", "versions", "runtime_seconds", "comparison"):
        assert key in d and d[key] is not None
    for name in ("persistence", "sfsu_unet_mean", "compact_unet_seed0", "r5_unet"):
        assert f"asufm_minus_{name}_pr_auc_all" in d["comparison"]
    assert d["config"]["in_ch"] == 12
    assert d["config"]["parameters"] == 35_057_056
