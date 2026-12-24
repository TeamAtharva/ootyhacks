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


def test_improvement_protocol_was_declared_before_fitting():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "docs/ps1_blackout/neural_spread/IMPROVEMENT.md"
    text = path.read_text(encoding="utf-8")
    assert "Declared **before fitting**" in text
    assert "## Hypothesis" in text
    assert "+0.020" in text
    assert "Never tune on test" in text
    assert "synthetic-only" in text.lower()


def test_improvement_selects_best_validation_milestone_and_earlier_tie():
    from app.ps1.neural_spread.improve import select_milestone
    def summary(ap3, ap6):
        return {"mean_pr_auc": {"new_affected_3": ap3, "new_affected_6": ap6}}
    summaries = {300: summary(.20, .30), 450: summary(.25, .35), 600: summary(.25, .35)}
    assert select_milestone(summaries) == (450, .30)
    assert select_milestone({600: summary(.2, .3), 300: summary(.2, .3)}) == (300, .25)


def test_improvement_milestone_training_is_seeded_and_saves_requested_steps():
    from app.ps1.neural_spread.improve import train_member_milestones
    rng = torch.Generator().manual_seed(6)
    x = torch.rand(2, 3, 64, 64, generator=rng)
    y = torch.rand(2, 4, 64, 64, generator=rng).round()
    mask = torch.ones(2, 64, 64)
    factory = lambda c: ResNet18UNet(c, width=4)
    first = train_member_milestones(x, y, mask, 11, 2, (1, 2), factory=factory)
    second = train_member_milestones(x, y, mask, 11, 2, (1, 2), factory=factory)
    assert set(first) == {1, 2}
    assert all(torch.equal(first[step][k], second[step][k]) for step in first for k in first[step])
    assert any(not torch.equal(first[1][k], first[2][k]) for k in first[1])


def test_improvement_comparison_reports_paired_gain_wins_and_decision():
    from app.ps1.neural_spread.evaluate import bootstrap_weights
    from app.ps1.neural_spread.improve import compare_runs

    def fire(ap, brier=.01):
        return {t: {"positives": 1, "pr_auc": ap, "brier": brier} for t in TARGETS}

    def existing_comparator(ap, brier=.012):
        return {"fires": {f"{s}:{n}": fire(ap, brier) for s in (0, 1) for n in ("A", "B")},
                "mean_run_ece": {t: .02 for t in TARGETS}}

    small = {k: v for k, v in existing_comparator(.25, .013).items()
             if k != "mean_run_ece"}
    for row in small["fires"].values():
        for target in TARGETS[:2]:
            row[target]["pr_auc"] = .45
    existing = {"models": {
        "m7": existing_comparator(.20),
        "m7_platt": existing_comparator(.20),
        "trained_blend": existing_comparator(.30, .011),
        "small_unet_4head": small,
    }}
    runs = []
    for seed, aps in ((0, (.40, .35)), (1, (.38, .33))):
        runs.append({"seed": seed, "test_summary": {"fires": {
            "A": fire(aps[0]), "B": fire(aps[1])}},
            "reliability_ece": {t: .01 for t in TARGETS}})
    weights = bootstrap_weights([[f"0:{n}" for n in ("A", "B")],
                                 [f"1:{n}" for n in ("A", "B")]])
    combined, comparison, decision = compare_runs(runs, existing, weights)
    assert "m7_platt" not in combined and "m7" in combined
    assert comparison["burning_now"]["best_comparator"] == "small_unet_4head"
    assert comparison["burning_now"]["comparator_ece"] is None
    item = comparison["new_affected_3"]
    assert item["best_comparator"] == "trained_blend"
    assert item["wins"] == 4 and item["eligible"] == 4
    assert item["wins_by_run"] == {"0": 2, "1": 2}
    assert item["strict_majority_each_run"] is True
    assert item["mean_gain"] > .02
    assert item["gain_ci95"][0] > 0
    assert item["leave_one_fire_out_margin_range"] is not None
    assert decision["passed"] is True and decision["review_only"] is True


def test_schedule_ema_protocol_was_declared_before_fitting():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "docs/ps1_blackout/neural_spread/SCHEDULE_EMA.md"
    text = path.read_text(encoding="utf-8")
    assert "Declared **before fitting**" in text
    assert "OneCycleLR" in text and "EMA" in text and "1,000" in text
    assert "+0.020" in text
    assert "synthetic-only" in text.lower()


def test_schedule_ema_training_is_seeded_and_snapshots_ema_steps():
    from app.ps1.neural_spread.schedule_ema import train_member_schedule_ema
    rng = torch.Generator().manual_seed(6)
    x = torch.rand(2, 3, 64, 64, generator=rng)
    y = torch.rand(2, 4, 64, 64, generator=rng).round()
    mask = torch.ones(2, 64, 64)
    factory = lambda c: ResNet18UNet(c, width=4)
    kwargs = dict(ema_start=10, factory=factory)
    first = train_member_schedule_ema(x, y, mask, 11, 20, (10, 20), **kwargs)
    second = train_member_schedule_ema(x, y, mask, 11, 20, (10, 20), **kwargs)
    assert set(first) == {10, 20}
    assert all(torch.equal(first[step][k], second[step][k]) for step in first for k in first[step])
    assert any(not torch.equal(first[10][k], first[20][k]) for k in first[10])
    with pytest.raises(ValueError):
        train_member_schedule_ema(x, y, mask, 11, 20, (5, 20), **kwargs)


def test_loss_weighting_protocol_was_declared_before_fitting():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "docs/ps1_blackout/neural_spread/LOSS_WEIGHTING.md"
    text = path.read_text(encoding="utf-8")
    assert "Declared **before fitting**" in text
    assert "pos_weight" in text and "Dice" in text and "0.25" in text and "0.5" in text
    assert "+0.020" in text
    assert "synthetic-only" in text.lower()


def test_weighted_loss_training_is_seeded_and_loss_changes_weights():
    from app.ps1.neural_spread.loss_weighting import (
        prevalence_pos_weight, train_member_loss, weighted_loss)
    rng = torch.Generator().manual_seed(6)
    x = torch.rand(2, 3, 64, 64, generator=rng)
    y = torch.rand(2, 4, 64, 64, generator=rng).round()
    mask = torch.ones(2, 64, 64)
    pw = prevalence_pos_weight(y, mask)
    assert pw.shape == (4,) and torch.isfinite(pw).all()
    assert ((pw >= 1) & (pw <= 20 ** .5 + 1e-5)).all()
    logits = torch.zeros(2, 4, 64, 64, requires_grad=True)
    loss = weighted_loss(logits, y, mask, pw, torch.tensor([.5, .5, 1.5, 1.5]), .5)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    factory = lambda c: ResNet18UNet(c, width=4)
    first = train_member_loss(x, y, mask, 11, 2, (1, 2), pw, torch.tensor([.5, .5, 1.5, 1.5]),
                              .25, factory=factory)
    second = train_member_loss(x, y, mask, 11, 2, (1, 2), pw, torch.tensor([.5, .5, 1.5, 1.5]),
                               .25, factory=factory)
    other = train_member_loss(x, y, mask, 11, 2, (1, 2), pw, torch.tensor([.5, .5, 1.5, 1.5]),
                              .5, factory=factory)
    assert set(first) == {1, 2}
    assert all(torch.equal(first[s][k], second[s][k]) for s in first for k in first[s])
    assert any(not torch.equal(first[2][k], other[2][k]) for k in first[2])


def test_full_grid_protocol_was_declared_before_fitting():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "docs/ps1_blackout/neural_spread/FULL_GRID.md"
    text = path.read_text(encoding="utf-8")
    assert "Declared **before fitting**" in text
    assert "64x64" in text and "reflect" in text
    assert "+0.020" in text
    assert "synthetic-only" in text.lower()


def test_full_grid_training_is_seeded_and_uses_64_windows():
    from app.ps1.neural_spread.full_grid import train_member_full_grid
    rng = torch.Generator().manual_seed(6)
    x = torch.rand(2, 3, 64, 64, generator=rng)
    y = torch.rand(2, 4, 64, 64, generator=rng).round()
    mask = torch.ones(2, 64, 64)
    factory = lambda c: ResNet18UNet(c, width=4)
    first = train_member_full_grid(x, y, mask, 11, 2, (1, 2), factory=factory)
    second = train_member_full_grid(x, y, mask, 11, 2, (1, 2), factory=factory)
    assert set(first) == {1, 2}
    assert all(torch.equal(first[s][k], second[s][k]) for s in first for k in first[s])
    assert any(not torch.equal(first[1][k], first[2][k]) for k in first[1])
    with pytest.raises(ValueError):
        train_member_full_grid(x, y, mask, 11, 2, (3,), factory=factory)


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
