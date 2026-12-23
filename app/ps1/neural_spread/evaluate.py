"""Run from the repository root with python -m app.ps1.neural_spread.evaluate."""
import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .fit import BATCH, CROP, LR, ensemble
from .metrics import METRICS, calibration_gate, compare
from .model import ResNet18UNet, TARGETS, small_unet

# Legacy PS1 modules import one another by bare name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clean
import features
import forecast
import forecast_eval
import models
import replay
import synthetic
import train

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "docs/ps1_blackout/outputs/neural_spread.json"
FOLLOWUP = (range(30, 40), range(40, 44), range(44, 54))
BOOTSTRAPS = 10000
BOOT_SEED = 25
MIN_GAIN = .02


def output_path(out=None):
    return OUTPUT if out is None else Path(out).expanduser().resolve()


def split(train_ids, test_ids):
    ids = [*train_ids, *test_ids]
    if not train_ids or not test_ids or len(set(ids)) != len(ids):
        raise ValueError("fire lists must be nonempty, unique and disjoint")
    return [[f"SYN{i:03d}" for i in group] for group in (train_ids, test_ids)]


def generate(tables, train_ids, test_ids, seed):
    names, held = split(train_ids, test_ids)
    history = tables["historical_transitions"]
    rule = synthetic.fit_spread_rule(history, sorted(history.scenario_id.unique())[::5])
    rows = []
    for i, name in zip([*train_ids, *test_ids], names + held):
        synthetic.add_fire(tables, rows, rule, name, 1000 * seed + i, cutoffs=synthetic.CUTOFFS)
    truth = pd.concat(rows, ignore_index=True)
    return names, held, truth, {k: v for k, v in rule.items() if k != "model"}


def frames(tables, truth, names, bundle, device, baselines=None, simple=False):
    grids, masks, labels, keys = [], [], [], []
    for name in names:
        for step in synthetic.CUTOFFS:
            snap = clean.build_snapshot(tables, name, step)
            f, _ = features.build(snap, bundle["ignition"])
            raw = np.nan_to_num(f[bundle["f1"]].to_numpy(np.float32))
            grid = bundle["cnn_scale"].transform(raw).reshape(64, 64, -1).transpose(2, 0, 1)
            grids.append(grid)
            masks.append(features.burnable(snap["terrain"]).reshape(64, 64))
            keys.append(f[["cell_id", "cutoff_step"]].assign(scenario_id=name))
            if truth is not None:
                t = truth[(truth.scenario_id == name) & (truth.cutoff_step == step)].sort_values("cell_id")
                if not np.array_equal(t.cell_id, f.cell_id):
                    raise ValueError("training cell order mismatch")
                labels.append(t[list(TARGETS)].to_numpy().T.reshape(4, 64, 64))
            if baselines is not None:
                if simple:
                    from .controls import sensor_baselines
                    controls = sensor_baselines(f, masks[-1])
                    for tag, df in controls.items():
                        baselines.setdefault(tag, []).append(df.assign(scenario_id=name))
                blend = forecast.predict_snapshot(snap, bundle)
                physics = replay.physics_forecast(snap, bundle["ignition"])
                # Native 3-head CNN needs an external affected estimate for unconditional spread.
                cnn = models.predict_cnn(bundle["cnn"], grid)
                native = blend[["cell_id", "cutoff_step", "affected_now"]].copy()
                for target, values in zip(models.HEADS, cnn):
                    native[target] = values.ravel()
                    if target.startswith("new_"):
                        native[target] *= 1 - native.affected_now
                native = forecast.apply_constraints(native, snap["terrain"])
                for tag, df in (("trained_blend", blend), ("physics_baseline", physics),
                                ("native_cnn_with_blend_affected", native)):
                    baselines.setdefault(tag, []).append(df.assign(scenario_id=name))

    def tensor(items):
        return torch.as_tensor(np.stack(items), device=device, dtype=torch.float32)
    return tensor(grids), tensor(masks), tensor(labels) if labels else None, pd.concat(keys, ignore_index=True)


def summarize(pred, truth, held):
    scores = {}
    for name in held:
        p = pred[pred.scenario_id == name]
        if not np.isfinite(p[list(TARGETS)]).all().all():
            raise ValueError(f"non-finite predictions on {name}")
        scores[name] = forecast_eval.score(p, truth[truth.scenario_id == name])
    summary = {"fires": scores}
    for metric in ("pr_auc", "brier"):
        means = {}
        for target in TARGETS:
            valid = [s[target][metric] for s in scores.values() if s[target][metric] is not None]
            means[target] = float(np.mean(valid)) if valid else None
        summary["mean_" + metric] = means
    return summary


def run(data, device, seed, steps, members, *, expanded=False, cal01=False, followup=False):
    started = time.perf_counter()
    if followup:
        expanded = True
        train_ids, val_ids, test_ids = map(list, FOLLOWUP)
    elif expanded:
        train_ids, val_ids, test_ids = list(range(10)), list(range(10, 14)), list(range(14, 22))
    else:
        train_ids, val_ids, test_ids = list(range(6)), [], list(range(6, 10))
    init = seed * max(members, models.FULL["cnn_seeds"], models.FULL["bag"]) if followup else seed
    seeds = list(range(init, init + members))
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    tables = clean.read_tables(data)
    names, other, truth, rule = generate(tables, train_ids, val_ids + test_ids, seed)
    validation, held = other[:len(val_ids)], other[len(val_ids):]
    config = dict(train=names, validation=validation, test=held, seed=seed, seeds=seeds,
                  blend_seed=init, fire_seeds={s: 1000 * seed + int(s[3:]) for s in names + other},
                  cutoffs=list(synthetic.CUTOFFS),
                  steps_per_seed=steps, batch=BATCH, crop=CROP, learning_rate=LR,
                  model_class="ResNet18UNet", width=16, comparator="models.make_unet (four heads)",
                  blend_config=models.FULL, device=str(device), cuda_available=torch.cuda.is_available(),
                  device_name=torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                  torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                  python=platform.python_version(),
                  versions={p: version(p) for p in ("numpy", "pandas", "lightgbm", "scikit-learn", "scipy")})
    print(json.dumps(config), flush=True)
    pos = truth[truth.burnable == 1].groupby("scenario_id")[list(TARGETS)].sum().astype(int)
    result = dict(synthetic_only=True, config=config, spread_rule=rule, positives=pos.to_dict("index"),
                  caveat="Simulator-generated fires share spread assumptions. No real-fire evidence. "
                         "CAL01 is one tuned fire. Native CNN borrows affected_now from the synthetic blend.",
                  command="python -m app.ps1.neural_spread.evaluate " + " ".join(sys.argv[1:]),
                  models={})
    training = truth[truth.scenario_id.isin(names)]
    bundle = train.fit(tables, training, names, init)
    if expanded:
        from .expanded import evaluate_expanded
        print("Full blend fitted. Building paired grids.", flush=True)
        evaluate_expanded(result, tables, truth, bundle, device, data, cal01)
        result["runtime_seconds"] = round(time.perf_counter() - started, 3)
        return result
    x, mask, y, _ = frames(tables, training, names, bundle, device)
    baselines = {}
    tx, tm, _, keys = frames(tables, None, held, bundle, device, baselines)
    config["features"] = bundle["f1"]
    for tag, rows in baselines.items():
        result["models"][tag] = summarize(pd.concat(rows, ignore_index=True), truth, held)
    for tag, factory in (("small_unet_4head", small_unet), ("m7", ResNet18UNet)):
        pred = ensemble(factory, x, y, mask, tx, tm, seeds, steps)
        frame = keys.copy()
        frame[list(TARGETS)] = pred.transpose(0, 2, 3, 1).reshape(-1, 4)
        result["models"][tag] = summarize(frame, truth, held)
    result["runtime_seconds"] = round(time.perf_counter() - started, 3)
    return result


def bootstrap_weights(groups):
    """Counts for paired draws. Sample all fires before masking undefined AP."""
    rng = np.random.default_rng(BOOT_SEED)
    n_runs, n_fires = len(groups), len(groups[0])
    runs = rng.integers(n_runs, size=(BOOTSTRAPS, n_runs, 1))
    indices = runs * n_fires + rng.integers(n_fires, size=(BOOTSTRAPS, n_runs, n_fires))
    return np.stack([np.bincount(draw.ravel(), minlength=n_runs * n_fires) for draw in indices])


def interval(weights, values):
    available = np.isfinite(values)
    if not available.any():
        return None
    total = weights @ np.nan_to_num(values)
    count = weights @ available
    valid = count > 0
    return np.quantile(total[valid] / count[valid], [.025, .975]).tolist()


def pool(groups, weights):
    """Keep the run ID in each fire key, including when names repeat across runs."""
    combined = {}
    for tag in groups[0][1]:
        fires = {f"{seed}:{name}": rows[tag]["fires"][name]
                 for seed, rows in groups for name in rows["m7"]["fires"]}
        combined[tag] = {"fires": fires}
        if "reliability" in groups[0][1][tag]:
            combined[tag]["mean_run_ece"] = {
                t: float(np.mean([rows[tag]["reliability"][t]["ece"] for _, rows in groups]))
                for t in TARGETS}
    compare(combined)
    for tag, row in combined.items():
        for metric in METRICS:
            means = row["mean_" + metric] = {}
            for target in TARGETS:
                stats = row["across_fires"][target][metric]
                means[target] = stats["mean"]
                values = np.array([fire[target][metric] for fire in row["fires"].values()], float)
                stats["ci95"] = interval(weights, values)
                if tag != "m7":
                    ref = np.array([fire[target][metric] for fire in combined["m7"]["fires"].values()], float)
                    gain = ref - values if metric == "pr_auc" else values - ref
                    stats["m7_margin"]["ci95"] = interval(weights, gain)
    return combined


def decisions(models_by_tag, runs):
    calibration = {}
    for tag in ("m7", "trained_blend"):
        raw, fitted = models_by_tag[tag], models_by_tag[tag + "_platt"]
        gate = calibration_gate(raw, fitted)
        for t in TARGETS:
            gate["per_target"][t] &= fitted["mean_run_ece"][t] < raw["mean_run_ece"][t]
        gate["all_targets"] = all(gate["per_target"].values())
        calibration[tag] = gate
    spread = {}
    for t in TARGETS[2:]:
        ranking = {k: v["mean_pr_auc"][t] for k, v in models_by_tag.items()
                   if k not in ("m7", "m7_platt") and v["mean_pr_auc"][t] is not None}
        if not ranking:
            spread[t] = dict(passed=False, reason="no positive fires")
            continue
        best = max(ranking, key=ranking.get)
        stats = models_by_tag[best]["across_fires"][t]["pr_auc"]
        by_run = [r["models"][best]["across_fires"][t]["pr_auc"] for r in runs]
        consistent = all(s["m7_wins"] * 2 > s["n"] for s in by_run)
        gain = stats["m7_margin"]["mean"]
        spread[t] = dict(best=best, gain=gain, strict_majority_each_run=consistent,
                         passed=gain >= MIN_GAIN and consistent)
    return dict(calibration=calibration, spread=spread, minimum_gain=MIN_GAIN,
                review_only=any(s["passed"] for s in spread.values()))


def followup_report(runs):
    seeds = [r["config"]["seed"] for r in runs]
    tests = [r["config"]["test"] for r in runs]
    fire_ids = [i for r in runs for i in r["config"]["fire_seeds"].values()]
    if len(set(fire_ids)) != len(fire_ids) or len(set(seeds)) != len(runs):
        raise ValueError("repeated fire or run seed")
    if len({len(group) for group in tests}) != 1:
        raise ValueError("expected equal test sizes")
    weights = bootstrap_weights(tests)
    standard = pool([(s, r["models"]) for s, r in zip(seeds, runs)], weights)
    damage = {level: pool([(s, r["damage"][level]) for s, r in zip(seeds, runs)], weights)
              for level in ("light", "heavy")}
    gates = decisions(standard, runs)
    # Keep each per-fire observation once, in the pooled tables. Retain per-run bins and wins.
    for r in runs:
        del r["standard_calibration_gate"]
        for group in (r["models"], *r["damage"].values()):
            for row in group.values():
                del row["fires"]
    return dict(synthetic_only=True, caveat=runs[0]["caveat"], command=runs[0]["command"],
                config=dict(run_seeds=seeds, bootstrap_draws=BOOTSTRAPS, bootstrap_seed=BOOT_SEED,
                            ci95="paired percentile bootstrap of runs then whole fires",
                            weighting="equal fire weights, omit undefined PR-AUC only",
                            positive_margin="higher M7 PR-AUC or lower M7 Brier"),
                runs=runs, models=standard, damage=damage, decisions=gates)


def run_followup(data, device, seed, steps, members):
    started = time.perf_counter()
    runs = []
    for s in range(seed, seed + 3):
        print(f"Synthetic-only run {s}", flush=True)
        runs.append(run(data, device, s, steps, members, followup=True))
        print(f"Run {s} runtime_seconds={runs[-1]['runtime_seconds']}", flush=True)
    result = followup_report(runs)
    result["runtime_seconds"] = round(time.perf_counter() - started, 3)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/ps1")
    parser.add_argument("--out", type=Path, help="Report path (default relative to repository root)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--legacy", action="store_true", help="Original 6/4 split instead of three runs")
    mode.add_argument("--expanded", action="store_true", help="Single 10/4/8 split instead of three runs")
    parser.add_argument("--cal01", action="store_true", help="Separate one-off CAL01 check in expanded mode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--members", type=int, default=5)
    args = parser.parse_args()
    if min(args.steps, args.members) <= 0:
        parser.error("steps and members must be positive")
    if args.cal01 and not args.expanded:
        parser.error("--cal01 requires --expanded")
    out = output_path(args.out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.legacy or args.expanded:
        result = run(args.data, device, args.seed, args.steps, args.members,
                     expanded=args.expanded, cal01=args.cal01)
    else:
        result = run_followup(args.data, device, args.seed, args.steps, args.members)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for tag, row in result["models"].items():
        print(tag, row["mean_pr_auc"], row["mean_brier"])
    print(f"{out.name} runtime_seconds={result['runtime_seconds']}")
