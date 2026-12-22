"""Expanded PS1 comparison. The validation and test splits never enter model training."""
from pathlib import Path

import pandas as pd
import torch

from .controls import DAMAGE, damage_tables
from .evaluate import frames, models, summarize
from .fit import train_member
from .metrics import METRICS, calibrate, calibration_gate, compare, descriptive, fit_platt, reliability
from .model import TARGETS, ResNet18UNet, constrain, small_unet

CALIBRATE = ("m7", "trained_blend")


def capacity_unet(cin):
    """Closest integer base width to M7 for the 67 PS1 input channels."""
    net = models.make_unet(cin, w=44)
    net.out = torch.nn.Conv2d(44, len(TARGETS), 1)
    return net


def train_networks(inputs, config):
    x, mask, labels, _ = inputs
    trained, sizes = {}, {}
    for tag, factory in (("small_unet_4head", small_unet), ("unet_w44", capacity_unet),
                         ("m7", ResNet18UNet)):
        trained[tag] = []
        for seed in config["seeds"]:
            net = train_member(factory, x, labels, mask, seed, config["steps_per_seed"])
            trained[tag].append(net)
            sizes[tag] = sum(p.numel() for p in net.parameters() if p.requires_grad)
            print(f"{tag} seed {seed} complete ({sizes[tag]} parameters)", flush=True)
    config["parameters_per_member"] = sizes
    return trained


def as_frame(keys, probabilities, mask):
    scores = constrain(probabilities, mask).cpu().numpy()
    pred = keys.copy()
    pred[list(TARGETS)] = scores.transpose(0, 2, 3, 1).reshape(-1, len(TARGETS))
    return pred


@torch.inference_mode()
def infer(nets, inputs):
    x, mask, _, keys = inputs
    members = []
    for net in nets:
        # Limit activation memory on laptop GPUs.
        members.append(torch.cat([net(batch).sigmoid() for batch in x.split(8)]))
    return as_frame(keys, torch.stack(members).mean(0), mask), members


def seed_scores(members, inputs, truth, names, seeds):
    _, mask, _, keys = inputs
    by_seed = {}
    for seed, probabilities in zip(seeds, members):
        row = summarize(as_frame(keys, probabilities, mask), truth, names)
        by_seed[str(seed)] = {m: row["mean_" + m] for m in METRICS}
    return dict(by_seed=by_seed, across_seeds={
        m: {target: descriptive([row[m][target] for row in by_seed.values()])
            for target in TARGETS} for m in METRICS})


def predictions(tables, names, bundle, nets, device, seed_check=None):
    baselines = {}
    inputs = frames(tables, None, names, bundle, device, baselines, simple=True)
    preds = {k: pd.concat(parts, ignore_index=True) for k, parts in baselines.items()}
    for tag, members in nets.items():
        preds[tag], individual = infer(members, inputs)
        if seed_check is not None:
            truth, seeds, output = seed_check
            output[tag] = seed_scores(individual, inputs, truth, names, seeds)
    return preds


def cal01_check(data, tables, bundle, nets, device):
    path = next((p for p in (Path(data) / "calibration_truth.csv",
                             Path(data) / "core_reference/calibration_truth.csv") if p.is_file()), None)
    if path is None:
        return {"status": "unavailable", "reason": "calibration_truth.csv missing in data or core_reference"}
    truth = pd.read_csv(path)
    truth = truth[truth.scenario_id == "CAL01"]
    if truth.empty:
        return {"status": "unavailable", "reason": "no CAL01 rows in calibration_truth.csv"}
    inputs = frames(tables, None, ["CAL01"], bundle, device)
    pred, _ = infer(nets["m7"], inputs)
    return dict(status="scored_once", training="synthetic only",
                caveat="One organizer fire used for tuning elsewhere. Excluded from synthetic summaries.",
                scores=summarize(pred, truth, ["CAL01"])["fires"]["CAL01"])


def evaluate_expanded(result, tables, truth, bundle, device, data, cal01):
    cfg = result["config"]
    names, validation, test = cfg["train"], cfg["validation"], cfg["test"]
    if len(set(names + validation + test)) != len(names + validation + test):
        raise ValueError("overlapping fire partitions")
    cfg.update(features=bundle["f1"], damage=DAMAGE, unet_widths=[32, 44],
               calibration="monotone Platt per target on standard validation only",
               uncertainty="per-fire min/max and sample SD, paired leave-one-fire-out margin range")
    result["caveat"] += " Synthetic metrics only in models and damage. CAL01 is isolated in cal01_check."
    inputs = frames(tables, truth[truth.scenario_id.isin(names)], names, bundle, device)
    nets = train_networks(inputs, cfg)
    print("Fitting calibration on validation fires", flush=True)
    validation_truth = truth[truth.scenario_id.isin(validation)]
    val_preds = predictions(tables, validation, bundle, {"m7": nets["m7"]}, device)
    params = {tag: fit_platt(val_preds[tag], validation_truth, validation, test) for tag in CALIBRATE}
    result["calibration"] = dict(fitted_on=validation, parameters=params)
    test_truth = truth[truth.scenario_id.isin(test)]
    result["damage"], result["training_seed_variance"] = {}, {}
    result["standard_calibration_gate"] = {}
    variants = damage_tables(tables, test_truth, test, cfg["seed"])
    for level, batch in {"standard": tables, **variants}.items():
        print(f"Scoring {level} damage on {len(test)} held-out fires", flush=True)
        seed_check = (test_truth, cfg["seeds"], result["training_seed_variance"])
        preds = predictions(batch, test, bundle, nets, device, seed_check if level == "standard" else None)
        for tag in CALIBRATE:
            preds[tag + "_platt"] = calibrate(preds[tag], params[tag], tables["terrain"])
        scores = {tag: summarize(pred, test_truth, test) for tag, pred in preds.items()}
        compare(scores)
        for tag in CALIBRATE:
            for key in (tag, tag + "_platt"):
                scores[key]["reliability"] = reliability(preds[key], test_truth)
            if level == "standard":
                result["standard_calibration_gate"][tag] = calibration_gate(scores[tag], scores[tag + "_platt"])
        if level == "standard":
            result["models"] = scores
        else:
            result["damage"][level] = scores
    if cal01:
        print("Scoring frozen M7 once on CAL01", flush=True)
        result["cal01_check"] = cal01_check(data, tables, bundle, nets, device)
