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
Outputs also report treated cells, units used, straight-line travel distance, and (on synthetic fires)
controlled-fire burned cells/area and containment time. Experimental policies Adaptive+Stage and
Adaptive+Urgency test two reasoned improvements; they are kept separate from the six standard policies.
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


def plan_checkpoint(forecast, resources, state, now_min, choose="greedy", rng=None,
                    arrive_within_min=ARRIVE_WITHIN_MIN, urgency=False, stage=False, trace=None):
    """Return (dispatches, new_state). `choose` is greedy, nearest, random or cvar.

    `new_affected_6` already excludes affected cells, so it is used as it is.
    `greedy` maximises the expected probability mass over the treated footprint; `nearest` picks
    the reachable positive cell with the earliest arrival; `random` samples one reachable target;
    `cvar` samples Bernoulli fire futures from `new_affected_6` and maximises `risk_score`
    (mean + lower-tail CVaR of treated cells that catch fire). All policies share the same
    arrival window, capacity, cooldown and no-double-treatment rule.

    Experimental policy options (off by default, so standard policies are unchanged):
    - `urgency=True` (greedy only): discount a footprint's probability mass by
      `exp(-wait / (arrive_within_min / 2))`, where wait = arrival minute - now_min.
    - `stage=True`: if no target is reachable within the window, move up to the window toward
      the highest-probability cell (no treatment, no cooldown; travel still counts), so the
      unit can start closer at the next checkpoint. Staging dispatches have `action="stage"`
      and an empty `treated_cells` list.

    A list passed as `trace` receives one record per unit: what it could reach and why it moved or stayed.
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
        targets = np.flatnonzero((arrive <= now_min + arrive_within_min) & (p > MIN_P))
        if trace is not None:
            trace.append({"unit": r.unit_id, "ready_at": float(unit.ready_at_min),
                          "in_reach": int((arrive <= now_min + arrive_within_min).sum()), "worth_it": len(targets),
                          "why": "" if len(targets) else "still resting" if unit.ready_at_min > now_min + arrive_within_min
                          else "no cell above 1% risk within reach"})
        if not len(targets):
            if stage and p.max() > MIN_P:
                reach = arrive <= now_min + arrive_within_min
                if reach.any():
                    top = int(np.argmax(p))
                    d_top = np.hypot(RR - RR[top], CC - CC[top])
                    d_top[~reach] = np.inf
                    staging = int(np.argmin(d_top))
                    if staging != index(unit.cell_id):
                        dispatches.append({
                            "unit_id": r.unit_id, "from_cell": unit.cell_id,
                            "target_cell": f"C{staging:04d}",
                            "depart_min": float(max(now_min, unit.ready_at_min)),
                            "arrive_min": float(arrive[staging]), "expected_cells": 0.0,
                            "treated_cells": [], "action": "stage",
                        })
                        units[r.unit_id] = replace(unit, cell_id=f"C{staging:04d}",
                                                   ready_at_min=float(arrive[staging]))
            continue
        if choose == "greedy":
            gains = np.array([p[footprint(t, r.capacity_cells)].sum() for t in targets])
            if trace is not None:
                trace[-1].update(best=round(float(gains.max()), 3), typical=round(float(np.median(gains)), 3))
            if urgency:
                wait = np.maximum(arrive[targets] - now_min, 0.0)
                gains = gains * np.exp(-wait / (arrive_within_min / 2.0))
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
# Experimental variants tested for the low-reach investigation; kept separate from POLICIES.
EXPERIMENTAL_POLICIES = {
    "Adaptive+Stage": ("greedy", True, {"stage": True}),
    "Adaptive+Urgency": ("greedy", True, {"urgency": True}),
}
ALL_POLICIES = {**POLICIES, **EXPERIMENTAL_POLICIES}
COUNT_METRICS = ("dispatches", "treatment_dispatches", "units_used", "cells_treated",
                 "cell_treatments", "cells_reached")
FLOAT_METRICS = ("travel_distance_m",)
POLICY_METRICS = COUNT_METRICS + FLOAT_METRICS


def _spec(name):
    if name not in ALL_POLICIES:
        raise ValueError(f"unknown policy: {name}")
    spec = ALL_POLICIES[name]
    if len(spec) == 2:
        return spec[0], spec[1], {}
    return spec[0], spec[1], dict(spec[2])


def _travel_m(dispatch):
    a, b = index(dispatch["from_cell"]), index(dispatch["target_cell"])
    return float(np.hypot(RR[a] - RR[b], CC[a] - CC[b]) * CELL_M)


def _policy_actions(forecasts, resources, name, seed=0):
    """Run one policy over all checkpoints and return its action list (dispatches with step)."""
    choose, newest, options = _spec(name)
    steps = sorted(forecasts.cutoff_step.unique())
    state, rng = start_state(resources), np.random.default_rng(seed)
    actions = []
    for s in steps if choose else []:
        f = forecasts[forecasts.cutoff_step == (s if newest else steps[0])]
        sent, state = plan_checkpoint(f, resources, state, s * STEP_MIN, choose, rng, **options)
        for d in sent:
            actions.append({**d, "cutoff_step": int(s), "action": d.get("action", "treat")})
    return actions


def _action_metrics(actions, hits, seed=0):
    reached, treated, units = set(), set(), set()
    travel, cell_treatments, treatment_dispatches = 0.0, 0, 0
    for d in actions:
        units.add(d["unit_id"])
        travel += _travel_m(d)
        cells = d.get("treated_cells") or []
        if cells:
            treatment_dispatches += 1
        treated |= set(cells)
        cell_treatments += len(cells)
        reached |= set(cells) & hits.get(int(d["cutoff_step"]), set())
    return {
        "policy": None, "seed": int(seed),
        "dispatches": int(len(actions)),
        "treatment_dispatches": int(treatment_dispatches),
        "units_used": int(len(units)),
        "cells_treated": int(len(treated)),
        "cell_treatments": int(cell_treatments),
        "travel_distance_m": float(travel),
        "cells_reached": int(len(reached)),
    }


def compare_policies(forecasts, truth, resources, seed=0, policies=None, return_actions=False):
    """One scenario, one row per policy, all under the same unit limits and same seed.

    Greedy keeps the first checkpoint's forecast; Adaptive replans on each new forecast;
    CVaR replans each checkpoint on 200 Bernoulli futures sampled from `new_affected_6`
    (mean + lower-tail CVaR, alpha 0.9, risk weight 0.5).
    `cells_reached` counts distinct treated cells that truly became affected within 6 steps;
    a cell treated at several checkpoints is still counted once. Additional metrics:
    `treatment_dispatches` (actions with at least one treated cell), `units_used` (distinct units
    that took any action), `cells_treated` (distinct cells treated at least once),
    `cell_treatments` (sum of cells treated per dispatch), `travel_distance_m` (sum of
    straight-line from_cell->target_cell distances). `dispatches` is the number of actions
    (trips; for standard policies every action treats cells).
    """
    steps = sorted(forecasts.cutoff_step.unique())
    hits = {int(s): set(g.cell_id[g.new_affected_6 == 1]) for s, g in truth.groupby("cutoff_step")}
    names = list(policies) if policies is not None else list(POLICIES)
    rows, actions_by = [], {}
    for name in names:
        actions = _policy_actions(forecasts, resources, name, seed=seed)
        m = _action_metrics(actions, hits, seed=seed)
        m["policy"] = name
        rows.append(m)
        if return_actions:
            actions_by[name] = actions
    cols = ["policy", *POLICY_METRICS]
    out = pd.DataFrame(rows)[cols]
    return (out, actions_by) if return_actions else out


def _summarise_rows(rows, fields):
    out = {}
    integer_fields = set(COUNT_METRICS) | {
        "burned_cells", "saved_cells_vs_no_action", "fires_contained", "still_burning_fires"}
    for f in fields:
        vals = [r[f] for r in rows]
        if not vals:
            continue
        if f in integer_fields:
            out[f"{f}_mean"] = float(np.mean(vals))
            out[f"{f}_min"] = int(min(vals))
            out[f"{f}_max"] = int(max(vals))
            out[f"{f}_std"] = float(np.std(vals))
        else:
            out[f"{f}_mean"] = float(np.mean(vals))
            out[f"{f}_min"] = float(min(vals))
            out[f"{f}_max"] = float(max(vals))
            out[f"{f}_std"] = float(np.std(vals))
    return out


def evaluate_policies(forecasts, truth, resources, seeds=range(10), policies=None):
    """Run `compare_policies` once per seed and summarise per policy.

    Returns {policy: {by_seed: [{seed, ...metrics}, ...], seed_0, mean/min/max/std}}.
    Deterministic policies repeat the same numbers for every seed; stochastic policies
    (Random, CVaR) use the same seed list for a matched comparison.
    """
    seeds = list(seeds)
    names = list(policies) if policies is not None else list(POLICIES)
    per_policy = {name: [] for name in names}
    for seed in seeds:
        got = compare_policies(forecasts, truth, resources, seed=seed,
                               policies=names).set_index("policy")
        for name in names:
            row = {"seed": int(seed)}
            for f in POLICY_METRICS:
                row[f] = float(got.loc[name, f]) if f in FLOAT_METRICS else int(got.loc[name, f])
            per_policy[name].append(row)
    truth_total = int(truth.new_affected_6.sum())
    out = {}
    for name, rows in per_policy.items():
        entry = {"by_seed": rows, "seed_0": rows[0] if rows else None}
        entry.update(_summarise_rows(rows, POLICY_METRICS))
        if truth_total:
            entry["cells_reached_fraction_mean"] = (
                float(np.mean([r["cells_reached"] for r in rows])) / truth_total)
        out[name] = entry
    return out


def _summarise_fire_seeds(per_seed, seeds):
    """Summarise {policy: rows} over seeds and fires.

    Each row may be a dict of metrics or the older `(dispatches, cells_reached)` pair.
    """
    out = {}
    for name, entries in per_seed.items():
        rows = []
        if len(entries) == 2 and all(isinstance(x, list) for x in entries):
            for seed, d, c in zip(seeds, entries[0], entries[1]):
                rows.append({"seed": int(seed), "dispatches": int(d), "cells_reached": int(c)})
        else:
            for seed, item in zip(seeds, entries):
                if isinstance(item, dict):
                    rows.append({"seed": int(seed), **item})
                else:
                    d, c = item
                    rows.append({"seed": int(seed), "dispatches": int(d), "cells_reached": int(c)})
        fields = [f for f in POLICY_METRICS if rows and f in rows[0]]
        entry = {"by_seed": rows, "seed_0": rows[0] if rows else None}
        entry.update(_summarise_rows(rows, fields))
        out[name] = entry
    return out


def _truth_total(truth):
    return int(truth.new_affected_6.sum())


def evaluate_synthetic_fires(data_dir, n_fires=4, seed=0, seeds=range(10), tables=None, weights_dir=None):
    """Generate held-out synthetic fires from ``historical_transitions`` and score every crew policy.

    Synthetic fires use the simulator in ``synthetic.py`` (same terrain/weather bank and a spread rule
    fitted on held-out historical transitions).  They are not real-fire evidence; they give an unseen-fire
    sanity check for the crew planner and the saved forecast model, separate from CAL01.

    In addition to the original planning metrics, each policy's treatment times are fed back into
    `synthetic.simulate_fire` (Option A: treated cells cannot ignite after treatment, best case) on the
    same fire seed and same evaluation seed. Plans are still made from the baseline forecasts (one-pass
    counterfactual, not replanned on the mitigated fire); this is a synthetic best-case check.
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
    sim_steps = max(synthetic.CUTOFFS) + 6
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

    # Reconstruct the exact simulation inputs of each synthetic fire for the controlled re-run.
    terrain = clean.clean_terrain(tables["terrain"]).sort_values("cell_id").reset_index(drop=True)
    fire_inputs = {}
    for i, name in zip(fire_ids, fire_names):
        wx = tables["weather_packets"]
        wx = wx[wx.scenario_id == name]
        cat = tables["scenario_catalog"]
        ignition_cell = cat.loc[cat.scenario_id == name, "initial_ignition_cell"].iloc[0]
        fire_inputs[name] = (terrain, clean.clean_weather(wx), ignition_cell, 1000 * int(seed) + i)
    baseline_traces = {}
    for name in fire_names:
        ter_n, wx_n, ign_n, fire_seed = fire_inputs[name]
        _, trace = synthetic.simulate_fire(rule, ter_n, wx_n, ign_n, sim_steps, fire_seed,
                                           return_trace=True)
        baseline_traces[name] = trace

    truth_total = _truth_total(truth)
    result = {
        "scenario": "SYNTHETIC",
        "synthetic": True,
        "date": __import__("datetime").date.today().isoformat(),
        "command": ("python app/ps1/tactical.py --data data/ps1 --synthetic 4 "
                    "--out docs/ps1_blackout/outputs/crew_policies_synthetic.json"),
        "caveat": ("Synthetic fires from app/ps1/synthetic.py on the organizer terrain/weather bank; "
                   "the spread rule is fitted on held-out historical_transitions. Synthetic-only sanity "
                   "check, not real-fire evidence. Saved-model weights were trained/tuned on CAL01. "
                   "Crew travel/capacity/cooldown/window rules are our assumptions; advice only. "
                   "Controlled-fire results are a one-pass best-case counterfactual (plans from baseline "
                   "forecasts, then Option A treated cells cannot ignite)."),
        "assumptions": {
            "cell_m": CELL_M, "step_min": STEP_MIN, "arrive_within_min": ARRIVE_WITHIN_MIN,
            "min_p": MIN_P, "cvar_scenarios": CVAR_SCENARIOS, "cvar_alpha": CVAR_ALPHA,
            "cvar_risk_weight": CVAR_RISK_WEIGHT,
            "reached": "distinct treated cells truly newly affected within 6 steps at the same checkpoint",
            "burned_cells": "cells with affected=1 at the end of the synthetic simulation horizon",
            "burned_area_ha": "burned_cells * 1 ha (100 m x 100 m cell)",
            "containment_time_min": ("first simulated step with zero burning cells in the controlled "
                                     "re-run, multiplied by 10 minutes; null if still burning at horizon"),
            "travel_distance_m": "sum of straight-line from_cell->target_cell distances over actions",
            "controlled_fire": ("Option A best case: treated cells cannot ignite in steps ending after "
                                "their treatment time; one-pass plans from baseline forecasts"),
        },
        "metric_definitions": {
            "reach": "cells_reached / truth_new_affected_6_cells",
            "units_used": "distinct unit ids that took at least one action (summed over fires per seed)",
            "travel_distance": ("straight-line distance only; road network/routing data are not in the "
                                "organizer inputs, so road travel distance cannot be computed"),
            "unavailable": ("no fuel/water/cost or crew injury data in the organizer inputs; no second "
                            "real fire for re-simulation"),
        },
        "steps": steps,
        "seeds": seed_list,
        "fires": fire_names,
        "fire_ids": fire_ids,
        "fire_seed_base": int(seed),
        "spread_rule": {k: v for k, v in rule.items() if k != "model"},
        "truth_new_affected_6_cells": truth_total,
        "truth_by_fire": {n: int(truth_by_fire[n].new_affected_6.sum()) for n in fire_names},
        "resources": resources.to_dict(orient="records"),
        "policies": list(POLICIES),
        "experimental_policies": list(EXPERIMENTAL_POLICIES),
        "forecasts": {},
    }
    names = list(ALL_POLICIES)
    canonical = list(POLICIES)
    experiments = list(EXPERIMENTAL_POLICIES)
    for source in ("physics_only", "saved_model"):
        block = sources[source]
        entry = {"status": block["status"]}
        if block["status"] != "ok":
            entry["error"] = block["error"]
            result["forecasts"][source] = entry
            continue
        entry["description"] = block["description"]
        per_seed = {name: [] for name in names}
        by_fire = {n: {name: [] for name in names} for n in fire_names}
        ctrl_seed = {name: [] for name in names}
        ctrl_by_fire = {n: {name: [] for name in names} for n in fire_names}
        cache = {(n, ()): baseline_traces[n] for n in fire_names}
        for seed_value in seed_list:
            totals = {name: {m: 0 if m in COUNT_METRICS else 0.0 for m in POLICY_METRICS}
                      for name in names}
            ctrl_totals = {name: {
                "burned_cells": 0, "burned_area_ha": 0.0, "saved_cells_vs_no_action": 0,
                "saved_area_ha": 0.0, "fires_contained": 0, "still_burning_fires": 0}
                for name in names}
            ctrl_contain = {name: [] for name in names}
            for n in fire_names:
                got_df, actions_by = compare_policies(
                    block["forecasts"][n], truth_by_fire[n], resources, seed=seed_value,
                    policies=names, return_actions=True)
                got = got_df.set_index("policy")
                ter_n, wx_n, ign_n, fire_seed = fire_inputs[n]
                base = baseline_traces[n]
                for name in names:
                    for m in POLICY_METRICS:
                        totals[name][m] += (float(got.loc[name, m]) if m in FLOAT_METRICS
                                            else int(got.loc[name, m]))
                    by_fire[n][name].append(int(got.loc[name, "cells_reached"]))
                    treated = {}
                    for d in actions_by[name]:
                        for cid in d.get("treated_cells") or []:
                            at = float(d["arrive_min"])
                            if cid not in treated or at < treated[cid]:
                                treated[cid] = at
                    key = (n, tuple(sorted(treated.items())))
                    if key not in cache:
                        _, trace = synthetic.simulate_fire(
                            rule, ter_n, wx_n, ign_n, sim_steps, fire_seed,
                            treated=treated, return_trace=True)
                        cache[key] = trace
                    trace = cache[key]
                    saved = int(base["burned_cells"] - trace["burned_cells"])
                    ctrl = {
                        "burned_cells": int(trace["burned_cells"]),
                        "burned_area_ha": float(trace["burned_area_ha"]),
                        "saved_cells_vs_no_action": saved,
                        "saved_area_ha": float(saved * synthetic.CELL_HA),
                        "containment_time_min": trace["containment_time_min"],
                        "still_burning_at_horizon": bool(trace["still_burning_at_horizon"]),
                    }
                    for f in ("burned_cells", "burned_area_ha", "saved_cells_vs_no_action",
                              "saved_area_ha"):
                        ctrl_totals[name][f] += ctrl[f]
                    if trace["containment_time_min"] is not None:
                        ctrl_contain[name].append(trace["containment_time_min"])
                        ctrl_totals[name]["fires_contained"] += 1
                    else:
                        ctrl_totals[name]["still_burning_fires"] += 1
                    ctrl_by_fire[n][name].append(ctrl)
            for name in names:
                per_seed[name].append({
                    "seed": int(seed_value),
                    **{m: (float(totals[name][m]) if m in FLOAT_METRICS else int(totals[name][m]))
                       for m in POLICY_METRICS}})
                row = {"seed": int(seed_value), **ctrl_totals[name]}
                ct = ctrl_contain[name]
                if row["still_burning_fires"] == 0 and ct:
                    row["containment_time_min"] = int(max(ct))
                else:
                    row["containment_time_min"] = None
                ctrl_seed[name].append(row)

        def summarise(subset):
            main, controlled = {}, {}
            for name in subset:
                rows = [{"seed": int(s), **per_seed[name][i]} for i, s in enumerate(seed_list)]
                pentry = {"by_seed": rows, "seed_0": rows[0] if rows else None}
                pentry.update(_summarise_rows(rows, POLICY_METRICS))
                if truth_total:
                    pentry["cells_reached_fraction_mean"] = (
                        float(np.mean([r["cells_reached"] for r in rows])) / truth_total)
                pentry["by_fire_cells_reached_mean"] = {
                    n: float(np.mean(by_fire[n][name])) for n in fire_names}
                main[name] = pentry
                crows = [{"seed": int(s), **ctrl_seed[name][i]} for i, s in enumerate(seed_list)]
                centry = {"by_seed": crows, "seed_0": crows[0] if crows else None}
                cfields = ["burned_cells", "burned_area_ha", "saved_cells_vs_no_action",
                           "saved_area_ha", "fires_contained", "still_burning_fires"]
                centry.update(_summarise_rows(crows, cfields))
                ct = [r["containment_time_min"] for r in crows
                      if r["containment_time_min"] is not None]
                if ct:
                    centry.update({
                        "containment_time_min_mean": float(np.mean(ct)),
                        "containment_time_min_min": int(min(ct)),
                        "containment_time_min_max": int(max(ct)),
                        "containment_time_min_std": float(np.std(ct)),
                        "containment_time_seeds_measured": int(len(ct)),
                    })
                else:
                    centry.update({
                        "containment_time_min_mean": None, "containment_time_min_min": None,
                        "containment_time_min_max": None, "containment_time_min_std": None,
                        "containment_time_seeds_measured": 0,
                    })
                centry["by_fire_burned_cells_mean"] = {
                    n: float(np.mean([x["burned_cells"] for x in ctrl_by_fire[n][name]]))
                    for n in fire_names}
                centry["by_fire_saved_cells_mean"] = {
                    n: float(np.mean([x["saved_cells_vs_no_action"] for x in ctrl_by_fire[n][name]]))
                    for n in fire_names}
                controlled[name] = centry
            return main, controlled

        main_all, ctrl_all = summarise(names)
        entry["policies"] = {name: main_all[name] for name in canonical}
        entry["by_fire_cells_reached_mean"] = {
            n: {name: float(np.mean(by_fire[n][name])) for name in canonical} for n in fire_names}
        entry["policy_improvements"] = {name: main_all[name] for name in experiments}
        entry["policy_improvements_by_fire_cells_reached_mean"] = {
            n: {name: float(np.mean(by_fire[n][name])) for name in experiments} for n in fire_names}
        entry["controlled_fire"] = {
            "status": "ok",
            "description": ("Same costs for every policy: baseline forecasts -> plans -> treatment times "
                            "(arrive_min) fed into synthetic.simulate_fire with Option A; same fire seed "
                            "and same evaluation seed for all policies."),
            "caveat": ("Best-case, synthetic-only one-pass counterfactual: plans are not re-forecast on "
                       "the mitigated fire; treated cells cannot ignite after treatment (no partial "
                       "effectiveness); containment is natural burn-out with zero burning cells."),
            "simulation_horizon_min": int(sim_steps * synthetic.MIN_PER_STEP),
            "baseline_no_action_by_fire": {
                n: {k: baseline_traces[n][k] for k in (
                    "burned_cells", "burned_area_ha", "burned_area_km2", "containment_time_min",
                    "still_burning_at_horizon")} for n in fire_names},
            "policies": {name: ctrl_all[name] for name in canonical},
            "by_fire_burned_cells_mean": {
                n: {name: float(np.mean([x["burned_cells"] for x in ctrl_by_fire[n][name]]))
                    for name in canonical} for n in fire_names},
            "policy_improvements": {name: ctrl_all[name] for name in experiments},
            "policy_improvements_by_fire_burned_cells_mean": {
                n: {name: float(np.mean([x["burned_cells"] for x in ctrl_by_fire[n][name]]))
                    for name in experiments} for n in fire_names},
        }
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
        last_step = max(steps)
        last_truth = truth[truth.cutoff_step == last_step]
        affected_last = int(last_truth.affected_now.sum())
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
                "travel_distance_m": "sum of straight-line from_cell->target_cell distances over actions",
            },
            "metric_definitions": {
                "reach": "cells_reached / truth_new_affected_6_cells",
                "units_used": "distinct unit ids that took at least one action",
                "travel_distance": ("straight-line distance only; road network/routing data are not in the "
                                    "organizer inputs, so road travel distance cannot be computed"),
                "unavailable": ("no fuel/water/cost or crew injury data in the organizer inputs; CAL01 has "
                                "only five checkpoint truth snapshots, so it cannot be re-simulated"),
            },
            "observed_truth": {
                "last_cutoff_step": last_step,
                "affected_cells_at_last_cutoff": affected_last,
                "affected_area_ha_at_last_cutoff": float(affected_last * 1.0),
                "note": ("observed CAL01 state, not a policy counterfactual; includes cells affected before "
                         "the first checkpoint"),
            },
            "controlled_fire": {
                "status": "unavailable",
                "reason": ("CAL01 truth has only five checkpoint snapshots, not a full burn-out trajectory "
                           "or a counterfactual spread model, so policy-specific burned cells, burned area "
                           "and containment time cannot be defined on CAL01 without inventing them. "
                           "Controlled-fire results are in crew_policies_synthetic.json."),
            },
            "steps": steps,
            "seeds": seeds,
            "truth_new_affected_6_cells": total_truth,
            "truth_by_cutoff": {str(int(s)): int(g.new_affected_6.sum()) for s, g in truth.groupby("cutoff_step")},
            "resources": resources.to_dict(orient="records"),
            "policies": list(POLICIES),
            "experimental_policies": list(EXPERIMENTAL_POLICIES),
            "forecasts": {},
        }
        for source in ("physics_only", "saved_model"):
            block = frames[source]
            entry = {"status": block["status"]}
            if block["status"] == "ok":
                entry["description"] = block["description"]
                entry["new_affected_6_sum_by_cutoff"] = {
                    str(int(s)): float(g.new_affected_6.sum()) for s, g in block["forecasts"].groupby("cutoff_step")}
                summary = evaluate_policies(block["forecasts"], truth, resources, seeds=seeds,
                                            policies=list(ALL_POLICIES))
                entry["policies"] = {name: summary[name] for name in POLICIES}
                entry["policy_improvements"] = {
                    name: summary[name] for name in EXPERIMENTAL_POLICIES}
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
        for name, p in entry.get("policy_improvements", {}).items():
            print(f"  {name:18s} mean={p['cells_reached_mean']:.1f}"
                  f" range={p['cells_reached_min']}-{p['cells_reached_max']}")


if __name__ == "__main__":
    _main()
