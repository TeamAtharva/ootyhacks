"""One bounded M7 experiment: full 64x64 training windows instead of 40x40 crops.

Synthetic simulator fires only. CAL01 is never read. Comparator per-fire scores are
reused from the existing follow-up JSON (same run/fire seeds and standard packets).
"""
import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .evaluate import (BOOT_SEED, BOOTSTRAPS, FOLLOWUP, bootstrap_weights, frames,
                       generate, summarize)
from .fit import BATCH, LR
from .improve import (FOLLOWUP_JSON, PACKAGES, ROOT, compare_runs, feature_bundle,
                      predict_ensemble, select_milestone, selection_score)
from .metrics import reliability
from .model import TARGETS, ResNet18UNet

STEPS = 600
MILESTONES = (300, 450, 600)
PAD = 8
OUTPUT = ROOT / "docs/ps1_blackout/outputs/neural_spread_full_grid.json"


def train_member_full_grid(x, y, burnable, seed, steps, milestones, factory=ResNet18UNet):
    """Same crop/flip/rot90/optimizer loop on 64x64 reflect-pad shifted windows."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = factory(x.shape[1]).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    tiles = torch.cat((x, y, burnable[:, None]), dim=1)
    tiles = F.pad(tiles, (PAD, PAD, PAD, PAD), mode="reflect")
    size = x.shape[-1]
    offsets = torch.arange(size, device=x.device)
    limit = tiles.shape[-1] - size + 1
    wanted = set(milestones)
    if not wanted or max(wanted) > steps:
        raise ValueError("milestones must lie within [1, steps]")
    snapshots = {}
    for step in range(1, steps + 1):
        ids, rows, cols = torch.as_tensor(
            rng.integers([len(x), limit, limit], size=(BATCH, 3)),
            device=x.device).T
        batch = tiles[ids[:, None, None], :, rows[:, None, None] + offsets[:, None],
                      cols[:, None, None] + offsets].permute(0, 3, 1, 2)
        if rng.random() < .5:
            batch = batch.flip(3)
        batch = torch.rot90(batch, int(rng.integers(4)), (2, 3))
        image, label, mask = batch.split((x.shape[1], y.shape[1], 1), dim=1)
        logits = net(image.contiguous())
        loss = F.binary_cross_entropy_with_logits(logits, label, reduction="none")
        loss = (loss * mask).sum() / (mask.sum().clamp_min(1) * y.shape[1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in wanted:
            snapshots[step] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return snapshots


def run_once(data, device, seed, steps, members, existing_run):
    started = time.perf_counter()
    train_ids, val_ids, test_ids = map(list, FOLLOWUP)
    init = seed * max(members, 5, 5)
    seeds = list(range(init, init + members))
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    import clean
    tables = clean.read_tables(data)
    names, other, truth, _ = generate(tables, train_ids, val_ids + test_ids, seed)
    validation, held = other[:len(val_ids)], other[len(val_ids):]
    fire_seeds = {name: 1000 * seed + int(name[3:]) for name in names + other}
    if seed != existing_run["config"]["seed"] or seeds != existing_run["config"]["seeds"]:
        raise ValueError(f"run {seed}: seed block differs from existing follow-up")
    if fire_seeds != existing_run["config"]["fire_seeds"]:
        raise ValueError(f"run {seed}: fire seeds differ from existing follow-up")
    positives = (truth[truth.burnable == 1].groupby("scenario_id")[list(TARGETS)]
                 .sum().astype(int).to_dict("index"))
    if positives != existing_run["positives"]:
        raise ValueError(f"run {seed}: regenerated labels differ from existing follow-up")
    training = truth[truth.scenario_id.isin(names)]
    bundle = feature_bundle(tables, truth, names)
    x, mask, labels, _ = frames(tables, training, names, bundle, device)
    val_inputs = frames(tables, None, validation, bundle, device)
    snapshots = []
    for member_seed in seeds:
        snapshots.append(train_member_full_grid(
            x, labels, mask, member_seed, steps, MILESTONES))
        print(f"run {seed} M7 full-grid member seed {member_seed} complete", flush=True)
    validation_truth = truth[truth.scenario_id.isin(validation)]
    validation_summaries = {}
    for step in MILESTONES:
        pred = predict_ensemble([snap[step] for snap in snapshots], x.shape[1],
                                val_inputs, device)
        summary = summarize(pred, validation_truth, validation)
        validation_summaries[step] = {
            "selection_metric": selection_score(summary),
            "mean_pr_auc": summary["mean_pr_auc"],
            "mean_brier": summary["mean_brier"],
        }
    selected, best_val = select_milestone(validation_summaries)
    print(f"run {seed} selected full-grid step {selected} "
          f"(validation spread PR-AUC {best_val:.6f})", flush=True)
    test_inputs = frames(tables, None, held, bundle, device)
    test_pred = predict_ensemble([snap[selected] for snap in snapshots], x.shape[1],
                                 test_inputs, device)
    test_truth = truth[truth.scenario_id.isin(held)]
    test_summary = summarize(test_pred, test_truth, held)
    bins = reliability(test_pred, test_truth)
    ece = {target: bins[target]["ece"] for target in TARGETS}
    return dict(
        seed=seed, seeds=seeds, selected_milestone=selected,
        validation_selection={str(step): row for step, row in validation_summaries.items()},
        test_summary=test_summary, reliability_ece=ece,
        positives={name: positives[name] for name in held},
        fire_seeds={name: fire_seeds[name] for name in names + other},
        runtime_seconds=round(time.perf_counter() - started, 3),
    )


def run_full_grid(data, device, seed, steps, members, comparator_path=FOLLOWUP_JSON):
    started = time.perf_counter()
    existing = json.loads(Path(comparator_path).read_text(encoding="utf-8"))
    existing_runs = {r["config"]["seed"]: r for r in existing["runs"]}
    if list(map(len, FOLLOWUP)) != [10, 4, 10]:
        raise ValueError("unexpected follow-up partitions")
    if steps != STEPS:
        raise ValueError(f"predeclared full-grid experiment uses {STEPS} steps")
    runs = []
    for s in range(seed, seed + 3):
        print(f"Synthetic-only full-grid run {s}", flush=True)
        run = run_once(data, device, s, steps, members, existing_runs[s])
        runs.append(run)
        print(f"Run {s} runtime_seconds={run['runtime_seconds']}", flush=True)
    groups = [[f"{run['seed']}:{name}" for name in sorted(existing_runs[run['seed']]["config"]["test"])]
              for run in runs]
    weights = bootstrap_weights(groups)
    combined, comparison, decision = compare_runs(runs, existing, weights)
    config = dict(
        run_seeds=[r["seed"] for r in runs], member_seeds={str(r["seed"]): r["seeds"] for r in runs},
        train=list(FOLLOWUP[0]), validation=list(FOLLOWUP[1]), test=list(FOLLOWUP[2]),
        fire_rules="1000 * run_seed + numeric suffix", milestones=list(MILESTONES),
        steps_per_seed=steps, members=members, batch=BATCH, train_window=64,
        reflect_pad=PAD, learning_rate=LR,
        model_class="ResNet18UNet", width=16,
        selection_metric="mean of new_affected_3 and new_affected_6 fire-mean PR-AUC on validation fires",
        tie_break="earlier step",
        comparator_source=str(Path(comparator_path).resolve().relative_to(ROOT))
        if Path(comparator_path).resolve().is_relative_to(ROOT) else str(comparator_path),
        bootstrap_draws=BOOTSTRAPS, bootstrap_seed=BOOT_SEED,
        ci95="paired percentile bootstrap of runs then whole fires",
        device=str(device), cuda_available=torch.cuda.is_available(),
        device_name=torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        python=platform.python_version(),
        versions={p: version(p) for p in PACKAGES},
    )
    result = dict(
        synthetic_only=True,
        experiment="Rank 3: full 64x64 training windows with reflect-pad random shift",
        caveat="Synthetic simulator fires on one terrain share spread assumptions. No real-fire "
               "evidence. CAL01 was not used for fitting, selection or scoring. M7 remains outside replay.",
        hypothesis="Full 64x64 training windows with reflect-pad random shift remove 40x40 crop "
                   "context truncation and match inference geometry under the same validation-selected "
                   "checkpoint protocol.",
        success_rule="Mean PR-AUC gain >= +0.020 over the highest mean non-M7 comparator at 30 or "
                     "60 min AND strict wins on more than half of eligible fires in every run.",
        command="python -m app.ps1.neural_spread.full_grid " + " ".join(sys.argv[1:]),
        config=config,
        runs=runs,
        models={tag: combined[tag] for tag in ("m7", "trained_blend", "unet_w44",
                                               "small_unet_4head") if tag in combined},
        comparison=comparison,
        decision=decision,
    )
    result["runtime_seconds"] = round(time.perf_counter() - started, 3)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/ps1")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--comparator-json", type=Path, default=FOLLOWUP_JSON)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--members", type=int, default=5)
    args = parser.parse_args()
    if min(args.steps, args.members) <= 0:
        parser.error("steps and members must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.out.expanduser().resolve()
    result = run_full_grid(args.data, device, args.seed, args.steps, args.members,
                           args.comparator_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for target in TARGETS[2:]:
        item = result["comparison"][target]
        print(target, item["new_mean_pr_auc"], item["best_comparator"],
              item["comparator_mean_pr_auc"], "gain", item["mean_gain"],
              "passed", result["decision"]["spread"][target]["passed"])
    print(f"{out.name} runtime_seconds={result['runtime_seconds']}")
