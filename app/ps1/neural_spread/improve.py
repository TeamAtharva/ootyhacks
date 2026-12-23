"""One bounded M7 improvement attempt: validation-selected checkpoints at 300/450/600.

Synthetic simulator fires only. CAL01 is never read. Comparator per-fire scores are
reused from the existing follow-up JSON (same run/fire seeds and standard packets).
"""
import argparse
import copy
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .evaluate import (BOOT_SEED, BOOTSTRAPS, FOLLOWUP, bootstrap_weights, frames,
                       generate, interval, summarize)
from .fit import BATCH, CROP, LR
from .metrics import METRICS, compare, reliability
from .model import TARGETS, ResNet18UNet, constrain

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clean
import features
import models
from baseline import N
from pipeline import feats_of

ROOT = Path(__file__).resolve().parents[3]
FOLLOWUP_JSON = ROOT / "docs/ps1_blackout/outputs/neural_spread_followup.json"
OUTPUT = ROOT / "docs/ps1_blackout/outputs/neural_spread_improvement.json"
MILESTONES = (300, 450, 600)
MIN_GAIN = .02
PACKAGES = ("numpy", "pandas", "lightgbm", "scikit-learn", "scipy")


def feature_bundle(tables, truth, names):
    """Feature scaler and ignition model from train.fit, without fitting unused models."""
    training = truth[truth.scenario_id.isin(names)]
    keys = sorted({(s, int(c)) for s, c in zip(training.scenario_id, training.cutoff_step)})
    ign = features.fit_ignition(tables["historical_transitions"])
    parts = []
    for scenario, cutoff in keys:
        snap = clean.build_snapshot(tables, scenario, cutoff)
        frame, _ = features.build(snap, ign)
        parts.append(frame)
    f1 = feats_of(parts[0])
    stacked = pd.concat(parts, ignore_index=True)
    z = np.nan_to_num(stacked[f1].to_numpy(np.float32))
    return {"ignition": ign, "f1": f1, "cnn_scale": models.quantile().fit(z)}


def train_member_milestones(x, y, burnable, seed, steps, milestones, factory=ResNet18UNet):
    """Mirror fit.train_member, saving CPU state snapshots at the requested steps."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = factory(x.shape[1]).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    tiles = torch.cat((x, y, burnable[:, None]), dim=1)
    offsets = torch.arange(CROP, device=x.device)
    wanted = set(milestones)
    if max(wanted) != steps:
        raise ValueError("last milestone must equal steps")
    snapshots = {}
    for step in range(1, steps + 1):
        ids, rows, cols = torch.as_tensor(
            rng.integers([len(x), 65 - CROP, 65 - CROP], size=(BATCH, 3)),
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


@torch.inference_mode()
def predict_ensemble(members, cin, inputs, device, factory=ResNet18UNet):
    """Average member probabilities at one milestone and apply PS1 constraints."""
    x, mask, _, keys = inputs
    outputs = []
    for snapshot in members:
        net = factory(cin).to(device)
        net.load_state_dict(snapshot)
        net.eval()
        outputs.append(torch.cat([net(batch).sigmoid() for batch in x.split(8)]))
    mean = torch.stack(outputs).mean(0)
    scores = constrain(mean, mask).cpu().numpy()
    pred = keys.copy()
    pred[list(TARGETS)] = scores.transpose(0, 2, 3, 1).reshape(-1, len(TARGETS))
    return pred


def selection_score(summary):
    values = [summary["mean_pr_auc"][target] for target in TARGETS[2:]]
    if any(v is None for v in values):
        raise ValueError("validation spread PR-AUC is undefined")
    return float(np.mean(values))


def select_milestone(summaries):
    """Pick the highest validation spread score; ties go to the earlier milestone."""
    best_step, best = None, None
    for step in sorted(summaries):
        score = selection_score(summaries[step])
        if best is None or score > best:
            best_step, best = step, score
    return best_step, best


def run_once(data, device, seed, steps, members, existing_run):
    started = time.perf_counter()
    train_ids, val_ids, test_ids = map(list, FOLLOWUP)
    init = seed * max(members, models.FULL["cnn_seeds"], models.FULL["bag"])
    seeds = list(range(init, init + members))
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    np.random.seed(seed)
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
        snapshots.append(train_member_milestones(x, labels, mask, member_seed, steps, MILESTONES))
        print(f"run {seed} M7 member seed {member_seed} complete", flush=True)
    validation_truth = truth[truth.scenario_id.isin(validation)]
    validation_summaries = {}
    for step in MILESTONES:
        members_at = [snap[step] for snap in snapshots]
        pred = predict_ensemble(members_at, x.shape[1], val_inputs, device)
        summary = summarize(pred, validation_truth, validation)
        validation_summaries[step] = {
            "selection_metric": selection_score(summary),
            "mean_pr_auc": summary["mean_pr_auc"],
            "mean_brier": summary["mean_brier"],
        }
    selected, best_val = select_milestone(validation_summaries)
    print(f"run {seed} selected milestone {selected} (validation spread PR-AUC {best_val:.6f})",
          flush=True)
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


def best_comparator(models_by_tag, target):
    ranking = {tag: row["mean_pr_auc"][target] for tag, row in models_by_tag.items()
               if tag not in ("m7", "m7_platt") and row["mean_pr_auc"][target] is not None}
    if not ranking:
        raise ValueError(f"no comparator with defined PR-AUC for {target}")
    return max(ranking, key=ranking.get)


def compare_runs(runs, existing, weights):
    """Pool improved M7 per-fire scores, compare against existing follow-up comparators."""
    improved = {"fires": {}, "mean_run_ece": {}}
    for run in runs:
        seed = run["seed"]
        names = sorted(key.split(":", 1)[1] for key in existing["models"]["m7"]["fires"]
                       if key.startswith(f"{seed}:"))
        for name in names:
            improved["fires"][f"{seed}:{name}"] = run["test_summary"]["fires"][name]
        for target in TARGETS:
            improved["mean_run_ece"].setdefault(target, []).append(run["reliability_ece"][target])
    improved["mean_run_ece"] = {t: float(np.mean(v)) for t, v in improved["mean_run_ece"].items()}

    combined = {"m7": improved}
    for tag, row in existing["models"].items():
        if tag not in ("m7", "m7_platt"):
            combined[tag] = copy.deepcopy(row)
    compare(combined)
    ref_keys = list(combined["m7"]["fires"].keys())
    for tag, row in combined.items():
        for metric in METRICS:
            row["mean_" + metric] = {}
            for target in TARGETS:
                stats = row["across_fires"][target][metric]
                row["mean_" + metric][target] = stats["mean"]
                values = np.array([row["fires"][key][target][metric] for key in ref_keys], float)
                stats["ci95"] = interval(weights, values)
                if tag != "m7":
                    ref = np.array([combined["m7"]["fires"][key][target][metric]
                                    for key in ref_keys], float)
                    good = ref - values if metric == "pr_auc" else values - ref
                    stats["m7_margin"]["ci95"] = interval(weights, good)

    comparison = {}
    for target in TARGETS:
        best = best_comparator(combined, target)
        row = combined[best]["across_fires"][target]
        ref_fires = combined["m7"]["fires"]
        comp_fires = combined[best]["fires"]
        wins_by_run, eligible_by_run, ties_by_run = {}, {}, {}
        for run in runs:
            seed = run["seed"]
            keys = [key for key in comp_fires if key.startswith(f"{seed}:")]
            pairs = [(ref_fires[key][target]["pr_auc"], comp_fires[key][target]["pr_auc"])
                     for key in keys]
            eligible = [(a, b) for a, b in pairs if a is not None and b is not None]
            wins_by_run[str(seed)] = sum(a > b for a, b in eligible)
            ties_by_run[str(seed)] = sum(a == b for a, b in eligible)
            eligible_by_run[str(seed)] = len(eligible)
        consistent = all(wins_by_run[r] * 2 > eligible_by_run[r]
                         for r in eligible_by_run if eligible_by_run[r] > 0)
        comparison[target] = {
            "best_comparator": best,
            "new_mean_pr_auc": combined["m7"]["mean_pr_auc"][target],
            "comparator_mean_pr_auc": combined[best]["mean_pr_auc"][target],
            "mean_gain": row["pr_auc"]["m7_margin"]["mean"],
            "gain_ci95": row["pr_auc"]["m7_margin"]["ci95"],
            "wins": row["pr_auc"]["m7_wins"],
            "ties": row["pr_auc"]["ties"],
            "eligible": row["pr_auc"]["n"],
            "wins_by_run": wins_by_run,
            "ties_by_run": ties_by_run,
            "eligible_by_run": eligible_by_run,
            "strict_majority_each_run": consistent,
            "leave_one_fire_out_margin_range": row["pr_auc"]["leave_one_fire_out_margin_range"],
            "new_brier": combined["m7"]["mean_brier"][target],
            "comparator_brier": combined[best]["mean_brier"][target],
            "brier_reduction": row["brier"]["m7_margin"]["mean"],
            "brier_reduction_ci95": row["brier"]["m7_margin"]["ci95"],
            "new_ece": improved["mean_run_ece"][target],
            "comparator_ece": existing["models"][best].get("mean_run_ece", {}).get(target),
            "trained_blend_ece": existing["models"].get("trained_blend", {})
            .get("mean_run_ece", {}).get(target),
        }
    decision = {}
    for target in TARGETS[2:]:
        item = comparison[target]
        decision[target] = {
            "best_comparator": item["best_comparator"],
            "gain": item["mean_gain"],
            "strict_majority_each_run": item["strict_majority_each_run"],
            "passed": item["mean_gain"] >= MIN_GAIN and item["strict_majority_each_run"],
        }
    return combined, comparison, dict(
        minimum_gain=MIN_GAIN, spread=decision,
        passed=any(item["passed"] for item in decision.values()),
        review_only=any(item["passed"] for item in decision.values()),
    )


def run_improvement(data, device, seed, steps, members, comparator_path=FOLLOWUP_JSON):
    started = time.perf_counter()
    existing = json.loads(Path(comparator_path).read_text(encoding="utf-8"))
    existing_runs = {r["config"]["seed"]: r for r in existing["runs"]}
    if list(map(len, FOLLOWUP)) != [10, 4, 10]:
        raise ValueError("unexpected follow-up partitions")
    runs = []
    for s in range(seed, seed + 3):
        print(f"Synthetic-only improvement run {s}", flush=True)
        run = run_once(data, device, s, steps, members, existing_runs[s])
        runs.append(run)
        print(f"Run {s} runtime_seconds={run['runtime_seconds']}", flush=True)
    # Build weights in the same sorted run/fire order as the pooled fire keys.
    groups = [[f"{run['seed']}:{name}" for name in sorted(existing_runs[run['seed']]["config"]["test"])]
              for run in runs]
    weights = bootstrap_weights(groups)
    combined, comparison, decision = compare_runs(runs, existing, weights)
    config = dict(
        run_seeds=[r["seed"] for r in runs], member_seeds={str(r["seed"]): r["seeds"] for r in runs},
        train=list(FOLLOWUP[0]), validation=list(FOLLOWUP[1]), test=list(FOLLOWUP[2]),
        fire_rules="1000 * run_seed + numeric suffix", milestones=list(MILESTONES),
        steps_per_seed=steps, members=members, batch=BATCH, crop=CROP, learning_rate=LR,
        model_class="ResNet18UNet", width=16,
        selection_metric="mean of new_affected_3 and new_affected_6 fire-mean PR-AUC on validation fires",
        tie_break="earlier milestone",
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
        caveat="Synthetic simulator fires on one terrain share spread assumptions. No real-fire "
               "evidence. CAL01 was not used for fitting, selection or scoring. M7 remains outside replay.",
        hypothesis="Validation-selected M7 checkpoints at steps 300/450/600 improve spread ranking "
                   "over fixed final 600-step weights under the same budget.",
        success_rule="Mean PR-AUC gain >= +0.020 over the highest mean non-M7 comparator at 30 or "
                     "60 min AND strict wins on more than half of eligible fires in every run.",
        command="python -m app.ps1.neural_spread.improve " + " ".join(sys.argv[1:]),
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
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--members", type=int, default=5)
    args = parser.parse_args()
    if min(args.steps, args.members) <= 0:
        parser.error("steps and members must be positive")
    if args.steps not in MILESTONES:
        parser.error("steps must be one of the predeclared milestones 300, 450, 600")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.out.expanduser().resolve()
    result = run_improvement(args.data, device, args.seed, args.steps, args.members,
                             args.comparator_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for target in TARGETS[2:]:
        item = result["comparison"][target]
        print(target, item["new_mean_pr_auc"], item["best_comparator"],
              item["comparator_mean_pr_auc"], "gain", item["mean_gain"],
              "passed", result["decision"]["spread"][target]["passed"])
    print(f"{out.name} runtime_seconds={result['runtime_seconds']}")
