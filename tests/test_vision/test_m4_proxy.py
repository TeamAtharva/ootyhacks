"""CPU-safe fixture tests for the bounded M4 proxy experiment (no raw data/network)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.vision.m4_proxy import (  # noqa: E402
    D4_TRANSFORMS,
    ModelEMA,
    apply_d4_batch,
    blend_probabilities,
    build_filtered_train_cache,
    build_sfsu_cache_from_raw,
    candidate_is_better,
    choose_blend_alpha,
    combined_loss,
    eval_gate,
    fine_tune_seed,
    masked_bce_loss,
    masked_dice_loss,
    per_tile_probability_aggregates,
    score_block,
    select_train_tiles,
    selection_score,
    transform_wind_degrees,
    transform_wind_sin_cos,
    warmup_cosine,
)
from app.vision.ndws import TARGET  # noqa: E402
from app.vision.sfsu_preprocessing import NDWS_CHANNELS, clean_features, to_inputs  # noqa: E402
from app.vision.sfsu_unet import UNet  # noqa: E402
from app.vision.unet_train import raw_to_inputs  # noqa: E402

STATS = {
    name: {"lower": -10.0, "upper": 10.0, "median": 0.0, "mean": 0.0, "std": 1.0}
    for name in ("NDVI", "elevation", "erc", "pdsi", "population", "pr", "sph", "tmmn", "tmmx", "vs")
}
FEATURE_NAMES = (
    "elevation", "th", "vs", "tmmn", "tmmx", "sph",
    "pr", "pdsi", "NDVI", "population", "erc", "PrevFireMask",
)


def raw_tile(shape=(8, 8), seed=0):
    rng = np.random.default_rng(seed)
    tile = {}
    for name in FEATURE_NAMES:
        if name == "th":
            tile[name] = rng.uniform(0.0, 360.0, size=shape).astype(np.float32)
        elif name == "NDVI":
            tile[name] = rng.uniform(0.0, 0.8, size=shape).astype(np.float32)
        elif name == "elevation":
            tile[name] = rng.uniform(100.0, 1500.0, size=shape).astype(np.float32)
        elif name == "erc":
            tile[name] = rng.uniform(5.0, 80.0, size=shape).astype(np.float32)
        elif name == "pdsi":
            tile[name] = rng.uniform(-3.0, 3.0, size=shape).astype(np.float32)
        elif name == "population":
            tile[name] = rng.uniform(0.0, 5.0, size=shape).astype(np.float32)
        elif name == "pr":
            tile[name] = rng.uniform(0.0, 2.0, size=shape).astype(np.float32)
        elif name == "sph":
            tile[name] = rng.uniform(0.002, 0.012, size=shape).astype(np.float32)
        elif name in ("tmmn", "tmmx"):
            tile[name] = rng.uniform(270.0, 310.0, size=shape).astype(np.float32)
        elif name == "vs":
            tile[name] = rng.uniform(0.5, 8.0, size=shape).astype(np.float32)
        else:  # PrevFireMask
            tile[name] = rng.integers(0, 2, size=shape).astype(np.float32)
    return tile


def test_masked_losses_ignore_unknown_and_match_upstream_values():
    logits = torch.zeros(1, 1, 3)
    targets = torch.tensor([[[1.0, 0.0, -1.0]]])
    # Valid pixels: fire (weight x3) and no-fire, both at logit 0 -> BCE log(2).
    # Upstream masked_bce means over valid pixels: (3*log2 + 1*log2) / 2 = 2*log2.
    bce = masked_bce_loss(logits, targets, positive_weight=3.0)
    assert torch.isclose(bce, torch.tensor(2.0 * math.log(2.0)), atol=1e-6)
    # Soft Dice over the two valid pixels: p=0.5, y=[1,0], smooth=1 -> 1/3.
    dice = masked_dice_loss(logits, targets)
    assert torch.isclose(dice, torch.tensor(1.0 / 3.0), atol=1e-6)
    combined = combined_loss(logits, targets, bce_weight=0.7, dice_weight=0.3)
    assert torch.isclose(combined, 0.7 * bce + 0.3 * dice, atol=1e-6)

    unknown_only = torch.full((1, 1, 2), -1.0)
    zero = masked_bce_loss(torch.zeros(1, 1, 2), unknown_only)
    assert torch.isfinite(zero) and float(zero) == 0.0
    zero_dice = masked_dice_loss(torch.zeros(1, 1, 2), unknown_only)
    assert torch.isfinite(zero_dice) and float(zero_dice) == 0.0


def test_wind_vector_transform_matches_degrees_for_all_transforms():
    th = np.linspace(0.0, 360.0, 73, endpoint=False, dtype=np.float32)
    sin_values = torch.from_numpy(np.sin(np.deg2rad(th)).astype(np.float32))
    cos_values = torch.from_numpy(np.cos(np.deg2rad(th)).astype(np.float32))
    for h_flip in (False, True):
        for v_flip in (False, True):
            for rot in range(4):
                degrees = transform_wind_degrees(th, h_flip, v_flip, rot)
                expected_sin = np.sin(np.deg2rad(degrees))
                expected_cos = np.cos(np.deg2rad(degrees))
                got_sin, got_cos = transform_wind_sin_cos(
                    sin_values, cos_values, h_flip, v_flip, rot
                )
                np.testing.assert_allclose(got_sin.numpy(), expected_sin, atol=1e-5)
                np.testing.assert_allclose(got_cos.numpy(), expected_cos, atol=1e-5)
    with pytest.raises(ValueError):
        transform_wind_degrees(th, rotations_ccw=4)


def test_apply_d4_batch_matches_raw_transform_pipeline_and_labels():
    raw = raw_tile(shape=(8, 8), seed=3)
    raw["th"][0, 0] = np.nan  # missing wind -> (0, 0) after to_inputs
    x = torch.from_numpy(raw_to_inputs({k: v[None] for k, v in raw.items()}, STATS))
    labels = np.zeros((1, 8, 8), dtype=np.float32)
    labels[0, 1:4, 2:5] = 1.0
    labels[0, 0, 0] = -1.0
    y = torch.from_numpy(labels)

    expected_xs, expected_ys = [], []
    for h_flip, v_flip, rot in D4_TRANSFORMS:
        assert v_flip is False  # canonical 8-element D4 enumeration
        transformed = {}
        for name, array in raw.items():
            a = array
            if h_flip:
                a = np.flip(a, axis=-1)
            if v_flip:
                a = np.flip(a, axis=-2)
            if rot:
                a = np.rot90(a, k=rot, axes=(-2, -1))
            transformed[name] = np.ascontiguousarray(a)
        transformed["th"] = transform_wind_degrees(transformed["th"], h_flip, v_flip, rot)
        expected_xs.append(raw_to_inputs({k: v[None] for k, v in transformed.items()}, STATS)[0])
        y_expected = labels[0]
        if h_flip:
            y_expected = np.flip(y_expected, axis=-1)
        if v_flip:
            y_expected = np.flip(y_expected, axis=-2)
        if rot:
            y_expected = np.rot90(y_expected, k=rot, axes=(-2, -1))
        expected_ys.append(y_expected)

    transforms = torch.arange(len(D4_TRANSFORMS), dtype=torch.long)
    batch_x = x.repeat(len(D4_TRANSFORMS), 1, 1, 1)
    batch_y = y.repeat(len(D4_TRANSFORMS), 1, 1)
    got_x, got_y = apply_d4_batch(batch_x, batch_y, transforms)
    for i in range(len(D4_TRANSFORMS)):
        np.testing.assert_allclose(got_x[i].numpy(), expected_xs[i], atol=1e-5)
        np.testing.assert_array_equal(got_y[i].numpy(), expected_ys[i])
    assert int(got_x.shape[1]) == len(NDWS_CHANNELS) == 13
    assert np.isfinite(got_x.numpy()).all()


def test_select_train_tiles_drops_duplicates_and_empty_tiles():
    shape = (4, 4)
    base = {name: np.full(shape, 1.0, dtype=np.float32) for name in FEATURE_NAMES}
    raw = {name: np.stack([base[name], base[name].copy(), base[name] * 2.0]) for name in FEATURE_NAMES}
    target = np.zeros((3, *shape), dtype=np.float32)
    target[0, 1, 1] = 1.0
    target[1, 1, 1] = 1.0  # exact duplicate of tile 0
    target[2, :, :] = -1.0  # entirely unknown tile
    seen = set()
    keep, counts = select_train_tiles(raw, target, seen)
    np.testing.assert_array_equal(keep, [True, False, False])
    assert counts == {
        "duplicates_removed": 1,
        "empty_removed": 1,
        "union_removed": 2,
        "kept": 1,
    }
    assert len(seen) == 2


class _FakeArray:
    def __init__(self, chunks):
        self.chunks = chunks


class _FakeSplit:
    def __init__(self):
        self.n_tiles = 4
        self.data = {}
        rng = np.random.default_rng(0)
        for name in FEATURE_NAMES:
            if name == "th":
                values = rng.uniform(0, 360, size=(4, 64, 64)).astype(np.float32)
            elif name == "NDVI":
                values = np.full((4, 64, 64), 0.4, np.float32)
            elif name == "elevation":
                values = np.full((4, 64, 64), 500.0, np.float32)
            elif name == "erc":
                values = np.full((4, 64, 64), 20.0, np.float32)
            elif name == "pdsi":
                values = np.full((4, 64, 64), -1.0, np.float32)
            elif name == "population":
                values = rng.uniform(0, 5, size=(4, 64, 64)).astype(np.float32)
            elif name == "pr":
                values = rng.uniform(0, 2, size=(4, 64, 64)).astype(np.float32)
            elif name == "sph":
                values = np.full((4, 64, 64), 0.005, np.float32)
            elif name in ("tmmn", "tmmx"):
                values = np.full((4, 64, 64), 290.0, np.float32)
            elif name == "vs":
                values = np.full((4, 64, 64), 3.0, np.float32)
            else:
                values = np.zeros((4, 64, 64), np.float32)
            self.data[name] = values
        # Tile 1 duplicates tile 0; tile 3 is entirely unknown.
        for name in FEATURE_NAMES:
            self.data[name][1] = self.data[name][0]
        labels = np.zeros((4, 64, 64), dtype=np.float32)
        labels[:, 2:4, 2:4] = 1.0
        labels[3, :, :] = -1.0
        self.data[TARGET] = labels

    def array(self, name):
        return _FakeArray((2, 16, 32))

    def read(self, name, start=0, stop=None):
        return self.data[name][start:stop]


def test_build_filtered_train_cache_filters_only_train_and_returns_float16():
    split = _FakeSplit()
    x_cache, y_cache, cleaning = build_filtered_train_cache(split, STATS, "cpu")
    assert cleaning == {
        "original_tiles": 4,
        "tiles_used": 2,
        "duplicates_removed": 1,
        "empty_removed": 1,
        "union_removed": 2,
    }
    assert x_cache.shape == (2, 13, 64, 64)
    assert x_cache.dtype == torch.float16
    assert y_cache.shape == (2, 64, 64)
    assert y_cache.dtype == torch.int8
    assert torch.isfinite(x_cache.float()).all()
    assert set(y_cache.unique().tolist()) <= {-1.0, 0.0, 1.0}


def test_model_ema_updates_parameters_and_copies_buffers():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.register_buffer("buffer", torch.zeros(1))

    model = Tiny()
    ema = ModelEMA(model, decay=0.5)
    assert all(not p.requires_grad for p in ema.ema.parameters())
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.buffer.fill_(2.0)
    ema.update(model)
    assert torch.isclose(ema.ema.weight, torch.tensor([0.5]))
    assert torch.isclose(ema.ema.buffer, torch.tensor([2.0]))
    with torch.no_grad():
        model.weight.fill_(2.0)
        model.buffer.fill_(3.0)
    ema.update(model)
    assert torch.isclose(ema.ema.weight, torch.tensor([1.25]))
    assert torch.isclose(ema.ema.buffer, torch.tensor([3.0]))


def test_eval_gate_requires_both_metrics_for_every_seed():
    names = ("seed0", "seed1")
    base = {
        name: {"pr_auc_all": 0.30, "pr_auc_spread": 0.20} for name in names
    }
    better = {
        name: {"pr_auc_all": 0.31, "pr_auc_spread": 0.21} for name in names
    }
    assert eval_gate(better, base, seed_names=names)["passed"] is True
    worse_one = {
        "seed0": {"pr_auc_all": 0.31, "pr_auc_spread": 0.21},
        "seed1": {"pr_auc_all": 0.31, "pr_auc_spread": 0.19},
    }
    gate = eval_gate(worse_one, base, seed_names=names)
    assert gate["passed"] is False
    assert gate["per_seed"]["seed1"]["improved_spread"] is False


def test_selection_score_and_per_tile_aggregates():
    assert selection_score({"pr_auc_all": 0.4, "pr_auc_spread": 0.2}) == pytest.approx(0.3)
    assert selection_score({"pr_auc_all": 0.4}) is None
    assert selection_score({"pr_auc_all": float("nan"), "pr_auc_spread": 0.2}) is None

    labels = np.zeros((2, 4, 4), dtype=np.float32)
    labels[0, 0, 0] = 1.0
    labels[1, 1, 1] = 1.0
    labels[0, 3, 3] = -1.0
    prev = np.zeros((2, 4, 4), dtype=np.float32)
    prev[0, 0, 0] = 1.0  # already burning yesterday -> not spread
    probs = np.full((2, 4, 4), 0.2, dtype=np.float32)
    probs[0, 0, 0] = 0.8
    probs[1, 1, 1] = 0.7
    block = score_block(probs, labels, prev)
    assert block["positives"] == {"all": 2, "spread": 1}
    assert block["all"]["positive_cells"] == 2
    assert block["spread"]["positive_cells"] == 1
    agg = per_tile_probability_aggregates(probs, labels, prev)
    assert agg["tiles"] == 2
    assert agg["positive_cells_per_tile_all"]["total"] == 2
    assert agg["positive_cells_per_tile_spread"]["total"] == 1
    assert agg["tiles_with_valid_cells"] == 2
    assert 0.0 <= agg["tile_mean_probability_all"]["min"] <= 1.0


def test_warmup_cosine_schedule_endpoints():
    assert warmup_cosine(0, warmup_steps=10, total_steps=100, min_ratio=0.01) == pytest.approx(0.1)
    assert warmup_cosine(9, warmup_steps=10, total_steps=100, min_ratio=0.01) == pytest.approx(1.0)
    assert warmup_cosine(10, warmup_steps=10, total_steps=100, min_ratio=0.01) == pytest.approx(1.0)
    assert warmup_cosine(100, warmup_steps=10, total_steps=100, min_ratio=0.01) == pytest.approx(0.01)


def test_candidate_is_better_requires_both_metrics_when_requested():
    baseline = {"pr_auc_all": 0.30, "pr_auc_spread": 0.20}
    best_score = 0.25
    # Higher mean but lower spread: allowed in v1 mode, rejected in Pareto mode.
    candidate = {"pr_auc_all": 0.34, "pr_auc_spread": 0.19}
    assert candidate_is_better(candidate, baseline, best_score, False)[0] is True
    assert candidate_is_better(candidate, baseline, best_score, True)[0] is False
    better_both = {"pr_auc_all": 0.31, "pr_auc_spread": 0.21}
    assert candidate_is_better(better_both, baseline, best_score, True)[0] is True
    equal = {"pr_auc_all": 0.30, "pr_auc_spread": 0.20}
    assert candidate_is_better(equal, baseline, best_score, True)[0] is False
    assert candidate_is_better({"pr_auc_all": float("nan")}, baseline, best_score, False)[0] is False


def test_blend_probabilities_and_eval_alpha_selection():
    proxy = np.array([[[0.8, 0.2], [0.4, 0.6]]], dtype=np.float32)
    r5 = np.array([[[0.2, 0.8], [0.6, 0.4]]], dtype=np.float32)
    blended = blend_probabilities(proxy, r5, 0.25)
    np.testing.assert_allclose(blended, [[[0.35, 0.65], [0.55, 0.45]]], atol=1e-6)
    assert blend_probabilities(proxy, r5, 0.0).dtype == np.float32
    np.testing.assert_array_equal(blend_probabilities(proxy, r5, 1.0), proxy)
    with pytest.raises(ValueError):
        blend_probabilities(proxy, r5, 1.1)
    with pytest.raises(ValueError):
        blend_probabilities(proxy, r5[0], 0.5)

    rows = [
        {"alpha_on_proxy": 0.0, "selection_score": 0.300},
        {"alpha_on_proxy": 0.2, "selection_score": 0.310},
        {"alpha_on_proxy": 0.3, "selection_score": 0.310},  # tie -> lower alpha
        {"alpha_on_proxy": 0.5, "selection_score": None},
    ]
    chosen = choose_blend_alpha(rows)
    assert chosen["alpha_on_proxy"] == 0.2
    with pytest.raises(ValueError):
        choose_blend_alpha([{"alpha_on_proxy": 0.0, "selection_score": None}])


def test_build_sfsu_cache_from_raw_matches_preprocessing():
    tile = raw_tile(shape=(64, 64), seed=5)
    raw = {name: np.stack([array, array]) for name, array in tile.items()}
    cache = build_sfsu_cache_from_raw(raw, STATS, "cpu", batch_size=1)
    assert cache.shape == (2, 13, 64, 64)
    assert cache.dtype == torch.float16
    assert torch.isfinite(cache.float()).all()
    expected = raw_to_inputs(raw, STATS).astype(np.float16)
    np.testing.assert_allclose(cache.float().numpy(), expected.astype(np.float32), atol=1e-4)


def test_fine_tune_seed_falls_back_to_epoch0_when_all_candidates_regress(tmp_path):
    safetensors_torch = pytest.importorskip("safetensors.torch")
    yaml_path = tmp_path / "tiny.yaml"
    yaml_path.write_text(
        "name: tiny\nargs:\n  in_ch: 13\n  enc_channels: [2, 4, 8]\n"
        "  bottleneck_ch: 8\n  dropout: 0.0\n",
        encoding="utf-8",
    )
    torch.manual_seed(0)
    init_model = UNet(in_ch=13, enc_channels=[2, 4, 8], bottleneck_ch=8, dropout=0.0)
    weights_path = tmp_path / "init.safetensors"
    safetensors_torch.save_file(
        {key: value.detach().cpu().contiguous() for key, value in init_model.state_dict().items()},
        str(weights_path),
    )
    train_x = torch.randn(4, 13, 64, 64)
    train_y = torch.zeros(4, 64, 64)
    train_y[:, 1, 1] = 1.0
    eval_x = torch.randn(2, 13, 64, 64)
    eval_labels = np.zeros((2, 64, 64), dtype=np.float32)
    eval_labels[0, 1, 1] = 1.0
    eval_prev = np.zeros((2, 64, 64), dtype=np.float32)
    baseline_eval = {
        "pr_auc_all": 1.0,
        "pr_auc_spread": 1.0,
        "brier_all": 0.0,
        "brier_spread": 0.0,
    }
    result = fine_tune_seed(
        weights_path,
        yaml_path,
        "cpu",
        train_x,
        train_y,
        eval_x,
        eval_labels,
        eval_prev,
        seed=0,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        warmup_epochs=0,
        min_lr=1e-4,
        patience=1,
        ema_decay=0.995,
        baseline_eval_metrics=baseline_eval,
        require_both_improve=True,
    )
    assert result["best_epoch"] == 0
    assert result["best_eval_metrics"] == baseline_eval
    assert len(result["epoch_history"]) == 1
    assert result["epoch_history"][0]["selected_best"] is False
    initial_state = safetensors_torch.load_file(str(weights_path), device="cpu")
    for key, value in initial_state.items():
        assert torch.equal(result["best_state"][key], value)
