"""Crew plan for PS1: which unit goes where at each checkpoint.

A unit keeps its position between checkpoints and rests for `cooldown_min` after it arrives.
Our own operational rule, which the organizers allow (22 December 2026): a unit travels in a straight line,
must arrive within ARRIVE_WITHIN_MIN, and then treats the `capacity_cells` cells nearest its target.

All constants below are explicit modelling assumptions, not measured organizer rules:
- CELL_M / STEP_MIN / N: 100 m cells, 10-minute steps, 64x64 grid.
- ARRIVE_WITHIN_MIN: 36 minutes, i.e. 60% of the 60-minute forecast horizon.
- MIN_P: forecast cells at or below 1% probability are not worth a target.
- CVAR_*: the uncertainty-aware policy samples independent Bernoulli fire futures from the
  forecast probabilities (`new_affected_6`) and maximises a mix of mean saved cells and
  lower-tail CVaR (average over the worst `1 - CVAR_ALPHA` share of sampled futures).

The crew-plan score is also our assumption: a cell is "reached" if a unit treats it at a checkpoint
and the truth shows it newly affected within 6 steps (60 min) at that same checkpoint. Treated cells
are never credited twice, and every policy uses the same units, travel rules, capacity and cooldown.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

N = 64
CELL_M = 100.0
STEP_MIN = 10
ARRIVE_WITHIN_MIN = 36.0  # assumption: 60% of the 60-minute forecast window
MIN_P = 0.01
CVAR_SCENARIOS = 200  # sampled fire futures per checkpoint (assumption)
CVAR_ALPHA = 0.9  # worst 1 - alpha = 10% lower tail in the CVaR objective
CVAR_RISK_WEIGHT = 0.5  # weight on lower-tail CVaR; 1 - weight on mean saved cells
RR, CC = np.divmod(np.arange(N * N), N)


@dataclass(frozen=True)
class UnitState:
    unit_id: str
    cell_id: str
    ready_at_min: float


def index(cell_id):
    return int(cell_id[1:])


def start_state(resources):
    return [UnitState(r.unit_id, r.start_cell, 0) for r in resources.itertuples()]


def footprint(target, capacity):
    """The `capacity` cells nearest the target, including the target itself."""
    d = np.hypot(RR - RR[target], CC - CC[target])
    return np.argsort(d, kind="stable")[: int(capacity)]


def arrival_times(unit, speed, now_min):
    """Minute at which the unit could reach every cell, after any remaining cooldown."""
    here = index(unit.cell_id)
    metres = np.hypot(RR - RR[here], CC - CC[here]) * CELL_M
    return max(now_min, unit.ready_at_min) + metres / speed


def _grid(forecast):
    p = np.zeros(N * N)
    p[[index(c) for c in forecast.cell_id]] = forecast.new_affected_6.to_numpy()
    return p


def _futures(p, rng, n_scenarios=CVAR_SCENARIOS):
    """Sample `n_scenarios` independent Bernoulli fire-future grids from forecast probabilities.

    Returns a (N*N, n_scenarios) boolean array. Same rng state -> same sampled futures.
    """
    if rng is None:
        raise ValueError("choose='cvar' needs rng")
    return rng.random((N * N, int(n_scenarios))) < p[:, None]


def risk_score(gains, alpha=CVAR_ALPHA, risk_weight=CVAR_RISK_WEIGHT):
    """Risk-averse score for scenario gains (saved cells per sampled fire future).

    Mixes the mean saved cells with the lower-tail CVaR: the average of the worst
    `max(ceil((1 - alpha) * n), 1)` sampled futures. This penalises targets that look good on
    average but often miss, mirroring the mean/CVaR mix in `app/crew/plan.py`.
    """
    gains = np.asarray(gains, dtype=float)
    if not len(gains):
        return 0.0
    k = max(int(np.ceil(len(gains) * (1.0 - alpha))), 1)
    lower_tail = float(np.sort(gains)[:k].mean())
    return float((1.0 - risk_weight) * gains.mean() + risk_weight * lower_tail)


def plan_checkpoint(forecast, resources, state, now_min, choose="greedy", rng=None):
    """Return (dispatches, new_state). `choose` is greedy, nearest, random or cvar.

    `new_affected_6` already excludes affected cells, so it is used as it is.
    `greedy` maximises the expected probability mass over the treated footprint; `nearest` picks
    the reachable positive cell with the earliest arrival; `random` samples one reachable target;
    `cvar` samples Bernoulli fire futures from `new_affected_6` and maximises `risk_score`
    (mean + lower-tail CVaR of treated cells that catch fire). All policies share the same
    arrival window, capacity, cooldown and no-double-treatment rule.
    """
    if choose not in ("greedy", "nearest", "random", "cvar"):
        raise ValueError(f"unknown choose: {choose}")
    if choose in ("random", "cvar") and rng is None:
        raise ValueError(f"choose={choose!r} needs rng")
    p = _grid(forecast)
    futures = _futures(p, rng) if choose == "cvar" else None
    units = {u.unit_id: u for u in state}
    dispatches = []
    for r in resources.sort_values(["capacity_cells", "unit_id"], ascending=[False, True]).itertuples():
        if int(r.capacity_cells) <= 0:
            continue
        unit = units[r.unit_id]
        arrive = arrival_times(unit, r.speed_m_per_min, now_min)
        targets = np.flatnonzero((arrive <= now_min + ARRIVE_WITHIN_MIN) & (p > MIN_P))
        if not len(targets):
            continue
        if choose == "greedy":
            gains = [p[footprint(t, r.capacity_cells)].sum() for t in targets]
            target = targets[int(np.argmax(gains))]
        elif choose == "nearest":
            target = targets[int(np.argmin(arrive[targets]))]
        elif choose == "random":
            target = rng.choice(targets)
        elif choose == "cvar":
            best_score, target = -np.inf, None
            for t in targets:
                cells = footprint(t, r.capacity_cells)
                cells = cells[p[cells] > 0]
                if not len(cells):
                    continue
                score = risk_score(futures[cells].sum(axis=0))
                if score > best_score:
                    best_score, target = score, t
            if target is None:
                continue
        cells = footprint(target, r.capacity_cells)
        cells = cells[p[cells] > 0]
        dispatches.append({
            "unit_id": r.unit_id, "from_cell": unit.cell_id, "target_cell": f"C{int(target):04d}",
            "depart_min": float(max(now_min, unit.ready_at_min)), "arrive_min": float(arrive[target]),
            "expected_cells": float(p[cells].sum()), "treated_cells": [f"C{i:04d}" for i in cells],
        })
        p[cells] = 0.0  # no two units get credit for the same cell
        units[r.unit_id] = replace(unit, cell_id=f"C{int(target):04d}",
                                   ready_at_min=float(arrive[target] + r.cooldown_min))
    return dispatches, [units[u.unit_id] for u in state]


POLICIES = {  # name: (how a target is chosen, uses the newest forecast at each checkpoint)
    "No Action": (None, False), "Random": ("random", True), "Nearest": ("nearest", True),
    "Greedy": ("greedy", False), "Adaptive": ("greedy", True), "CVaR": ("cvar", True),
}


def compare_policies(forecasts, truth, resources, seed=0):
    """One scenario, one row per policy, all under the same unit limits and same seed.

    Greedy keeps the first checkpoint's forecast; Adaptive replans on each new forecast;
    CVaR replans each checkpoint on 200 Bernoulli futures sampled from `new_affected_6`
    (mean + lower-tail CVaR, alpha 0.9, risk weight 0.5).
    `cells_reached` counts distinct treated cells that truly became affected within 6 steps;
    a cell treated at several checkpoints is still counted once.
    """
    steps = sorted(forecasts.cutoff_step.unique())
    hits = {s: set(g.cell_id[g.new_affected_6 == 1]) for s, g in truth.groupby("cutoff_step")}
    rows = []
    for name, (choose, newest) in POLICIES.items():
        state, rng, reached, trips = start_state(resources), np.random.default_rng(seed), set(), 0
        for s in steps if choose else []:
            f = forecasts[forecasts.cutoff_step == (s if newest else steps[0])]
            sent, state = plan_checkpoint(f, resources, state, s * STEP_MIN, choose, rng)
            trips += len(sent)
            for d in sent:
                reached |= set(d["treated_cells"]) & hits.get(s, set())
        rows.append({"policy": name, "dispatches": trips, "cells_reached": len(reached)})
    return pd.DataFrame(rows)


def evaluate_policies(forecasts, truth, resources, seeds=range(10)):
    """Run `compare_policies` once per seed and summarise per policy.

    Returns {policy: {by_seed: [{seed, dispatches, cells_reached}, ...], seed_0, mean/min/max}}.
    Deterministic policies repeat the same numbers for every seed; stochastic policies
    (Random, CVaR) use the same seed list for a matched comparison.
    """
    seeds = list(seeds)
    per_policy = {name: [] for name in POLICIES}
    for seed in seeds:
        got = compare_policies(forecasts, truth, resources, seed=seed).set_index("policy")
        for name in POLICIES:
            per_policy[name].append({"seed": int(seed),
                                     "dispatches": int(got.loc[name, "dispatches"]),
                                     "cells_reached": int(got.loc[name, "cells_reached"])})
    out = {}
    for name, rows in per_policy.items():
        reached = [r["cells_reached"] for r in rows]
        trips = [r["dispatches"] for r in rows]
        out[name] = {
            "by_seed": rows,
            "seed_0": rows[0] if rows else None,
            "cells_reached_mean": float(np.mean(reached)),
            "cells_reached_min": int(min(reached)),
            "cells_reached_max": int(max(reached)),
            "dispatches_mean": float(np.mean(trips)),
            "dispatches_min": int(min(trips)),
            "dispatches_max": int(max(trips)),
        }
    return out


def _summarise_fire_seeds(per_seed, seeds):
    """Summarise {policy: [(dispatches, cells_reached), ...]} over seeds and fires."""
    out = {}
    for name in POLICIES:
        rows = [{"seed": int(seed), "dispatches": int(d), "cells_reached": int(c)}
                for seed, d, c in zip(seeds, *per_seed[name])]
        reached = [r["cells_reached"] for r in rows]
        trips = [r["dispatches"] for r in rows]
        out[name] = {
            "by_seed": rows,
            "seed_0": rows[0] if rows else None,
            "cells_reached_mean": float(np.mean(reached)) if reached else 0.0,
            "cells_reached_min": int(min(reached)) if reached else 0,
            "cells_reached_max": int(max(reached)) if reached else 0,
            "dispatches_mean": float(np.mean(trips)) if trips else 0.0,
            "dispatches_min": int(min(trips)) if trips else 0,
            "dispatches_max": int(max(trips)) if trips else 0,
        }
    return out


def evaluate_synthetic_fires(data_dir, n_fires=4, seed=0, seeds=range(10), tables=None, weights_dir=None):
    """Generate held-out synthetic fires from ``historical_transitions`` and score every crew policy.

    Synthetic fires use the simulator in ``synthetic.py`` (same terrain/weather bank and a spread rule
    fitted on held-out historical transitions).  They are not real-fire evidence; they give an unseen-fire
    sanity check for the crew planner and the saved forecast model, separate from CAL01.
    """
    from pathlib import Path

    import clean
    import features
    import forecast as FC
    import replay
    import synthetic
    import train

    clean.DATA = Path(data_dir)
    tables = dict(tables or clean.read_tables(data_dir))
    history = tables["historical_transitions"]
    ids = sorted(history.scenario_id.unique())
    rule = synthetic.fit_spread_rule(history, ids[::5])
    # Same held-out synthetic test fires as `forecast_eval.py --train 6 --test 4`.
    fire_ids = list(range(6, 6 + int(n_fires)))
    fire_names = [f"SYN{i:03d}" for i in fire_ids]
    rows = []
    for i, name in zip(fire_ids, fire_names):
        synthetic.add_fire(tables, rows, rule, name, 1000 * int(seed) + i, synthetic.CUTOFFS)
    truth = pd.concat(rows, ignore_index=True)
    truth_by_fire = {n: truth[truth.scenario_id == n] for n in fire_names}
    resources = tables["resources"]
    seed_list = list(seeds)
    steps = list(synthetic.CUTOFFS)
    snaps = {n: {c: clean.build_snapshot(tables, n, int(c)) for c in steps} for n in fire_names}
    ign = features.fit_ignition(history)

    def predictions(predict_one):
        return {n: pd.concat([predict_one(snaps[n][int(c)]) for c in steps], ignore_index=True)
                for n in fire_names}

    sources = {}
    physics = predictions(lambda s: replay.physics_forecast(s, ign))
    sources["physics_only"] = {
        "status": "ok",
        "description": "replay.physics_forecast on synthetic fires (no learned weights)",
        "forecasts": physics,
    }
    try:
        bundle = train.load(Path(weights_dir) if weights_dir else train.WEIGHTS_DIR)
        saved = predictions(lambda s: FC.predict_snapshot(s, bundle))
        sources["saved_model"] = {
            "status": "ok",
            "description": "forecast.predict_snapshot with saved weights in app/ps1/weights (Blend + 30% CNN)",
            "forecasts": saved,
        }
    except Exception as e:
        sources["saved_model"] = {"status": "unavailable", "error": f"{type(e).__name__}: {e}"}

    result = {
        "scenario": "SYNTHETIC",
        "synthetic": True,
        "date": __import__("datetime").date.today().isoformat(),
        "command": ("python app/ps1/tactical.py --data data/ps1 --synthetic 4 "
                    "--out docs/ps1_blackout/outputs/crew_policies_synthetic.json"),
        "caveat": ("Synthetic fires from app/ps1/synthetic.py on the organizer terrain/weather bank; "
                   "the spread rule is fitted on held-out historical_transitions. Synthetic-only sanity "
                   "check, not real-fire evidence. Saved-model weights were trained/tuned on CAL01. "
                   "Crew travel/capacity/cooldown/window rules are our assumptions; advice only."),
        "assumptions": {
            "cell_m": CELL_M, "step_min": STEP_MIN, "arrive_within_min": ARRIVE_WITHIN_MIN,
            "min_p": MIN_P, "cvar_scenarios": CVAR_SCENARIOS, "cvar_alpha": CVAR_ALPHA,
            "cvar_risk_weight": CVAR_RISK_WEIGHT,
            "reached": "distinct treated cells truly newly affected within 6 steps at the same checkpoint",
        },
        "steps": steps,
        "seeds": seed_list,
        "fires": fire_names,
        "fire_ids": fire_ids,
        "fire_seed_base": int(seed),
        "spread_rule": {k: v for k, v in rule.items() if k != "model"},
        "truth_new_affected_6_cells": int(truth.new_affected_6.sum()),
        "truth_by_fire": {n: int(truth_by_fire[n].new_affected_6.sum()) for n in fire_names},
        "resources": resources.to_dict(orient="records"),
        "policies": list(POLICIES),
        "forecasts": {},
    }
    for source in ("physics_only", "saved_model"):
        block = sources[source]
        entry = {"status": block["status"]}
        if block["status"] == "ok":
            entry["description"] = block["description"]
            per_seed = {name: ([], []) for name in POLICIES}
            by_fire = {n: {name: [] for name in POLICIES} for n in fire_names}
            for seed_value in seed_list:
                totals = {name: [0, 0] for name in POLICIES}
                for n in fire_names:
                    got = compare_policies(block["forecasts"][n], truth_by_fire[n], resources,
                                           seed=seed_value).set_index("policy")
                    for name in POLICIES:
                        d, c = int(got.loc[name, "dispatches"]), int(got.loc[name, "cells_reached"])
                        totals[name][0] += d
                        totals[name][1] += c
                        by_fire[n][name].append(c)
                for name in POLICIES:
                    per_seed[name][0].append(totals[name][0])
                    per_seed[name][1].append(totals[name][1])
            entry["policies"] = _summarise_fire_seeds(per_seed, seed_list)
            entry["by_fire_cells_reached_mean"] = {
                n: {name: float(np.mean(by_fire[n][name])) for name in POLICIES} for n in fire_names}
        else:
            entry["error"] = block["error"]
        result["forecasts"][source] = entry
    return result


def _forecast_frames(data_dir, scenario, steps, tables=None, weights_dir=None):
    """Build forecasts for one scenario. Temporarily sets clean.DATA so truth lookup matches."""
    from pathlib import Path

    import clean
    import features
    import forecast as FC
    import replay
    import train

    clean.DATA = Path(data_dir)
    tables = tables or clean.read_tables(data_dir)
    snaps = {c: clean.build_snapshot(tables, scenario, int(c)) for c in steps}
    frames = {}

    # Physics-only forecasts: same fallback path as replay.py.
    ign = features.fit_ignition(tables["historical_transitions"])
    frames["physics_only"] = {
        "status": "ok",
        "description": "replay.physics_forecast (features.build + apply_constraints, no learned weights)",
        "forecasts": pd.concat([replay.physics_forecast(snaps[int(c)], ign) for c in steps], ignore_index=True),
    }

    # Saved-model forecasts: replay's trained_blend path (Blend + 30% CNN, constraints).
    try:
        bundle = train.load(Path(weights_dir) if weights_dir else train.WEIGHTS_DIR)
        pred = [FC.predict_snapshot(snaps[int(c)], bundle) for c in steps]
        frames["saved_model"] = {
            "status": "ok",
            "description": "forecast.predict_snapshot with saved weights in app/ps1/weights (Blend + 30% CNN)",
            "forecasts": pd.concat(pred, ignore_index=True),
        }
    except Exception as e:  # keep physics result when optional deps/weights are unavailable
        frames["saved_model"] = {"status": "unavailable", "error": f"{type(e).__name__}: {e}"}
    truth = clean.load("calibration_truth")
    truth = truth[(truth.scenario_id == scenario) & (truth.cutoff_step.isin(steps))]
    return frames, tables, truth


def _main():
    import argparse
    import json
    from datetime import date
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Evaluate PS1 crew policies on one calibration scenario.")
    ap.add_argument("--data", default="data/ps1", help="folder with organizer CSVs")
    ap.add_argument("--out", default="docs/ps1_blackout/outputs/crew_policies.json")
    ap.add_argument("--scenario", default="CAL01")
    ap.add_argument("--seeds", type=int, default=10, help="evaluate seeds 0..N-1")
    ap.add_argument("--weights", default=None, help="optional weights folder")
    ap.add_argument("--synthetic", type=int, default=0,
                    help="evaluate this many held-out synthetic fires instead of CAL01")
    ap.add_argument("--synthetic-seed", type=int, default=0, help="base seed for synthetic fires")
    a = ap.parse_args()

    import clean
    clean.DATA = Path(a.data)
    tables = clean.read_tables(a.data)
    seeds = list(range(a.seeds))
    if a.synthetic:
        result = evaluate_synthetic_fires(a.data, a.synthetic, seed=a.synthetic_seed, seeds=seeds,
                                          tables=tables, weights_dir=a.weights)
    else:
        cp = tables["checkpoints"]
        steps = sorted(int(c) for c in cp.loc[cp.scenario_id == a.scenario, "cutoff_step"].unique())
        frames, tables, truth = _forecast_frames(a.data, a.scenario, steps, tables=tables, weights_dir=a.weights)
        resources = tables["resources"]
        total_truth = int(truth.new_affected_6.sum())
        result = {
            "scenario": a.scenario,
            "date": date.today().isoformat(),
            "command": "python app/ps1/tactical.py --data data/ps1 --out docs/ps1_blackout/outputs/crew_policies.json",
            "caveat": ("CAL01 is the only fire with truth and was also used to train/tune the saved model; "
                       "saved-model forecasts on CAL01 are in-sample and optimistic. Crew travel, capacity, "
                       "cooldown and arrival-window rules are our own assumptions (organizers allow own crew "
                       "logic); plans are advice only, not operational dispatch."),
            "assumptions": {
                "cell_m": CELL_M, "step_min": STEP_MIN, "arrive_within_min": ARRIVE_WITHIN_MIN,
                "min_p": MIN_P, "cvar_scenarios": CVAR_SCENARIOS, "cvar_alpha": CVAR_ALPHA,
                "cvar_risk_weight": CVAR_RISK_WEIGHT,
                "reached": "distinct treated cells truly newly affected within 6 steps at the same checkpoint",
            },
            "steps": steps,
            "seeds": seeds,
            "truth_new_affected_6_cells": total_truth,
            "truth_by_cutoff": {str(int(s)): int(g.new_affected_6.sum()) for s, g in truth.groupby("cutoff_step")},
            "resources": resources.to_dict(orient="records"),
            "policies": list(POLICIES),
            "forecasts": {},
        }
        for source in ("physics_only", "saved_model"):
            block = frames[source]
            entry = {"status": block["status"]}
            if block["status"] == "ok":
                entry["description"] = block["description"]
                entry["new_affected_6_sum_by_cutoff"] = {
                    str(int(s)): float(g.new_affected_6.sum()) for s, g in block["forecasts"].groupby("cutoff_step")}
                entry["policies"] = evaluate_policies(block["forecasts"], truth, resources, seeds=seeds)
            else:
                entry["error"] = block["error"]
            result["forecasts"][source] = entry
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    for source, entry in result["forecasts"].items():
        print(f"\n{source}: {entry['status']}")
        if entry["status"] != "ok":
            print(" ", entry["error"])
            continue
        for name in result["policies"]:
            p = entry["policies"][name]
            print(f"  {name:10s} seed0={p['seed_0']['cells_reached']:4d} cells / {p['seed_0']['dispatches']:2d} trips"
                  f"  mean={p['cells_reached_mean']:.1f} range={p['cells_reached_min']}-{p['cells_reached_max']}")


if __name__ == "__main__":
    _main()
