"""Offline, CPU-only checks for the isolated PS1 comparison."""
import numpy as np
import pandas as pd
import pytest
import torch

from app.ps1.neural_spread.evaluate import split, summarize
from app.ps1.neural_spread.fit import train_member
from app.ps1.neural_spread.model import ResNet18UNet, TARGETS, constrain, small_unet


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("factory", [ResNet18UNet, small_unet])
def test_grid_and_constraints(factory):
    net = factory(3).cpu().eval()
    mask = torch.ones(2, 64, 64, dtype=torch.bool)
    mask[:, 1, 2] = False
    with torch.no_grad():
        logits = net(torch.zeros(2, 3, 64, 64))
        logits[:, :, 0, 0] = torch.tensor([1., -1., 1., -1.])
        p = constrain(logits.sigmoid(), mask)
    assert p.shape == (2, 4, 64, 64) and p.flatten(2).shape[-1] == 4096
    assert torch.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert (p[:, :, 1, 2] == 0).all()
    assert (p[:, 1] >= p[:, 0]).all() and (p[:, 3] >= p[:, 2]).all()


def test_cpu_training_repeats_with_seed():
    rng = torch.Generator().manual_seed(6)
    x = torch.rand(2, 3, 64, 64, generator=rng)
    y = torch.rand(2, 4, 64, 64, generator=rng).round()
    mask = torch.ones(2, 64, 64)

    def predict(seed):
        net = train_member(lambda c: ResNet18UNet(c, width=4), x, y, mask, seed, steps=2)
        with torch.no_grad():
            return net(x)

    first = predict(11)
    assert torch.equal(first, predict(11))
    assert not torch.equal(first, predict(12))


def test_split():
    train, held = split(range(6), range(6, 10))
    assert set(train).isdisjoint(held)
    assert held == ["SYN006", "SYN007", "SYN008", "SYN009"]
    for a, b in [([1], [1]), ([1, 1], [2]), ([], [2]), ([1], [])]:
        with pytest.raises(ValueError):
            split(a, b)


def test_zero_positives_excluded_only_from_pr_auc():
    truth = pd.DataFrame({"scenario_id": ["SYN006"] * 2 + ["SYN007"] * 2,
                          "cell_id": ["C0000", "C0001"] * 2, "cutoff_step": 18, "burnable": 1})
    pred = truth.drop(columns="burnable")
    for key in TARGETS:
        truth[key] = [0, 0, 0, 1]
        pred[key] = np.array([.5, .5, .0, 1.])
    summary = summarize(pred, truth, ["SYN006", "SYN007"])
    for key in TARGETS:
        assert summary["fires"]["SYN006"][key]["pr_auc"] is None
        assert summary["mean_pr_auc"][key] == 1
        assert summary["mean_brier"][key] == .125
    empty = summarize(pred, truth, ["SYN006"])
    assert all(v is None for v in empty["mean_pr_auc"].values())


def test_output_path_is_anchored_and_override_is_local(tmp_path, monkeypatch):
    from pathlib import Path
    from app.ps1.neural_spread.evaluate import output_path
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    assert output_path() == root / "docs/ps1_blackout/outputs/neural_spread.json"
    assert output_path("custom.json") == tmp_path / "custom.json"
    assert output_path(tmp_path / "run.json") == tmp_path / "run.json"


def test_parameter_match_and_original_control():
    from app.ps1.neural_spread.expanded import capacity_unet

    def size(factory):
        return sum(p.numel() for p in factory(67).parameters() if p.requires_grad)

    assert size(small_unet) == 491364
    assert size(ResNet18UNet) == 919796
    assert abs(size(capacity_unet) / size(ResNet18UNet) - 1) < .002


def test_sensor_controls_ignore_truth_and_rock():
    from app.ps1.neural_spread.controls import sensor_baselines
    f = pd.DataFrame({"cell_id": list("abcd"), "cutoff_step": 3,
                      "ev_max3": [.8, 0., .9, 0.], "ev_cum_strong": [1, 0, 2, 1]})
    mask = np.array([[True, True], [False, True]])
    p = sensor_baselines(f, mask)
    assert p["persistence"].burning_now.tolist() == [1, 0, 0, 0]
    assert p["persistence"].affected_now.tolist() == [1, 0, 0, 1]
    assert not p["persistence"][list(TARGETS[2:])].to_numpy().any()
    d = p["distance"]
    assert d.new_affected_6[1] > d.new_affected_3[1] > 0
    assert not d.new_affected_6.iloc[[0, 2, 3]].any()
    empty = sensor_baselines(f.assign(ev_max3=0), mask)
    assert not empty["distance"].new_affected_6.any()


def test_corruption_is_paired_and_deterministic():
    from app.ps1.neural_spread.controls import packets
    frame = pd.DataFrame({"scenario_id": "SYN014", "cell_id": [f"C{i:04d}" for i in range(256)],
                          "cutoff_step": 0, "burning_now": 0, "affected_now": 0})
    normal, light, heavy = (packets(frame, 14, level) for level in ("standard", "light", "heavy"))
    pd.testing.assert_frame_equal(heavy, packets(frame, 14, "heavy"))
    assert heavy.packet_id.duplicated().sum() > light.packet_id.duplicated().sum()
    originals = [df.drop_duplicates("packet_id").reset_index(drop=True) for df in (normal, light, heavy)]
    for df, extra in zip(originals, (0, 1, 3)):
        assert df.cell_id.equals(originals[0].cell_id)
        assert (df.available_step == originals[0].available_step + extra).all()
    assert originals[2].thermal_value.isna().sum() > originals[1].thermal_value.isna().sum()
    assert (originals[2].thermal_value == -999).any()


def test_platt_requires_validation_rows_and_preserves_constraints():
    from app.ps1.neural_spread.metrics import calibrate, fit_platt, reliability
    labels = pd.DataFrame({"scenario_id": "val", "cell_id": list("abcd"), "cutoff_step": 1,
                           "burnable": [1, 1, 1, 0]})
    pred = labels.drop(columns="burnable")
    for t in TARGETS:
        labels[t] = [0, 0, 1, 0]
        pred[t] = [.1, .5, .8, .9]
    labels["new_affected_3"] = 0
    with pytest.raises(ValueError):
        fit_platt(pred, labels, ["val"], ["val"])
    with pytest.raises(ValueError):
        fit_platt(pred, labels.assign(scenario_id="test"), ["val"], ["test"])
    params = fit_platt(pred, labels, ["val"], ["test"])
    assert params["new_affected_3"] is None
    terrain = pd.DataFrame({"cell_id": list("abcd"), "land_cover": ["forest"] * 3 + ["rock"]})
    out = calibrate(pred, params, terrain)
    assert (out.new_affected_6 >= out.new_affected_3).all()
    assert (out.affected_now >= out.burning_now).all()
    assert not out.loc[3, list(TARGETS)].any()
    raw = reliability(pred, labels)
    assert raw["burning_now"]["ece"] == pytest.approx((.1 + .5 + .2) / 3)


def test_paired_metrics_exclude_nulls_and_count_strict_wins():
    from app.ps1.neural_spread.metrics import compare, calibration_gate

    def scores(ap, brier):
        return {"fires": {str(i): {t: dict(positives=int(a is not None), pr_auc=a, brier=b)
                                   for t in TARGETS} for i, (a, b) in enumerate(zip(ap, brier))},
                "mean_pr_auc": dict.fromkeys(TARGETS, np.mean(ap[1:])),
                "mean_brier": dict.fromkeys(TARGETS, np.mean(brier))}

    raw = scores([None, .3, .5], [.1, .2, .3])
    other = scores([None, .2, .6], [.1, .4, .2])
    compare({"m7": raw, "other": other})
    stats = other["across_fires"]["burning_now"]
    assert stats["positive_fires"] == stats["pr_auc"]["n"] == 2
    assert stats["pr_auc"]["m7_wins"] == 1
    assert stats["brier"]["n"] == 3 and stats["brier"]["ties"] == 1
    assert stats["pr_auc"]["leave_one_fire_out_margin_range"] == pytest.approx([-.1, .1])
    assert not calibration_gate(raw, other)["all_targets"]
    assert not calibration_gate(raw, scores([None, .2, .4], [.1, .1, .1]))["all_targets"]
    assert calibration_gate(raw, scores([None, .3, .5], [.1, .1, .1]))["all_targets"]


def test_followup_partitions_are_new_and_disjoint():
    from app.ps1.neural_spread.evaluate import FOLLOWUP
    assert list(map(len, FOLLOWUP)) == [10, 4, 10]
    ids = [1000 * s + i for s in range(3) for group in FOLLOWUP for i in group]
    assert len(ids) == len(set(ids)) and min(ids) > 21


def test_bootstrap_resamples_whole_runs_and_masks_only_undefined_scores():
    from app.ps1.neural_spread.evaluate import bootstrap_weights, interval
    groups = [["a", "b"], ["a", "b"]]
    w = bootstrap_weights(groups)
    assert np.array_equal(w, bootstrap_weights(groups))
    assert (w.sum(1) == 4).all()
    assert set(w[:, :2].sum(1)) == {0, 2, 4}
    assert interval(w, np.full(4, np.nan)) is None
    assert interval(w, np.array([.5, np.nan, .5, .5])) == [.5, .5]
    assert interval(w, np.array([0., 0., 1., 1.])) == [0., 1.]


def test_followup_keeps_pairs_and_requires_consistent_wins_and_reliability():
    import copy
    import json
    from app.ps1.neural_spread.evaluate import followup_report
    from app.ps1.neural_spread.metrics import compare

    def predictor(ap, brier=.1, ece=.05):
        return dict(fires={name: {t: dict(positives=int(value is not None), pr_auc=value,
                                          brier=brier) for t in TARGETS}
                           for name, value in zip(("quiet", "active"), (None, ap))},
                    reliability={t: dict(ece=ece) for t in TARGETS})

    def fixture(seed, ap):
        rows = dict(m7=predictor(ap), m7_platt=predictor(ap, .09, .06),
                    trained_blend=predictor(.3), trained_blend_platt=predictor(.3, .09, .04),
                    unet_w44=predictor(.4))
        compare(rows)
        return dict(config=dict(seed=seed, test=["quiet", "active"],
                                fire_seeds=dict(quiet=seed * 10, active=seed * 10 + 1)),
                    models=rows, damage=dict(light=copy.deepcopy(rows), heavy=copy.deepcopy(rows)),
                    standard_calibration_gate={}, caveat="synthetic", command="fixture")

    runs = [fixture(0, .6), fixture(1, .6), fixture(2, .38)]
    with pytest.raises(ValueError, match="repeated"):
        followup_report([runs[0], runs[0]])
    out = followup_report(runs)
    json.dumps(out, allow_nan=False)
    for level in (out["models"], *out["damage"].values()):
        assert len(level["m7"]["fires"]) == 6
        row = level["unet_w44"]["across_fires"]["new_affected_3"]
        assert row["pr_auc"]["n"] == 3 and row["brier"]["n"] == 6
        assert row["pr_auc"]["m7_wins"] == 2
        assert row["pr_auc"]["m7_margin"]["ci95"][0] < 0
    gates = out["decisions"]
    assert gates["spread"]["new_affected_3"]["best"] == "unet_w44"
    assert gates["spread"]["new_affected_3"]["gain"] > .02
    assert not gates["review_only"]
    assert not gates["calibration"]["m7"]["all_targets"]
    assert gates["calibration"]["trained_blend"]["all_targets"]
    assert followup_report([fixture(i, .45) for i in range(3)])["decisions"]["review_only"]
