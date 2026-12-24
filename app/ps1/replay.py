"""Run the whole PS1 chain offline: readings in, forecasts and crew plan out.

    python app/ps1/replay.py --data data/ps1 --out out

Writes forecasts.csv, crew_plan.csv, top_risk.csv, run_info.json and trace.json (what each model and planner
step answered, for the demo page). If the trained weights are
missing or fail, a physics-only forecast is used, and every output row says so in its `model` column.
Add --require-trained to exit with code 2 when that happened (the results are still written).
"""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

import analysis
import clean
import explain
import features
import forecast as FC
import tactical
import train

TRAINED, FALLBACK = "trained_blend", "physics_fallback"
TRACKER = "sensor_tracker"  # used on a fire the saved model does not recognise
PLAN_COLS = ["scenario_id", "cutoff_step", "unit_id", "from_cell", "target_cell", "depart_min",
             "arrive_min", "expected_cells", "treated_cells", "model"]
TOP_RISK_COLS = ["scenario_id", "cutoff_step", "rank", "cell_id", "row", "col", "burning_now", "affected_now",
                 "new_affected_3", "new_affected_6", "model", "assigned_unit"]
TOP_N = 20


def read_requests(data_dir, tables=None):
    """(scenario_id, cutoff_step) pairs asked for by checkpoints.csv, in time order."""
    c = (tables or clean.read_tables(data_dir))["checkpoints"]
    c = c[["scenario_id", "cutoff_step"]].drop_duplicates().sort_values(["scenario_id", "cutoff_step"])
    return [(s, int(k)) for s, k in c.itertuples(index=False)]


def physics_forecast(snapshot, ignition):
    """Fire-spread simulation from the sensed state. Needs no trained weights."""
    F, _ = features.build(snapshot, ignition)
    out = pd.DataFrame({
        "cell_id": [f"C{i:04d}" for i in range(len(F))], "cutoff_step": snapshot["cutoff_step"],
        "burning_now": F.asm_b.to_numpy(), "affected_now": F.asm_a.to_numpy(),
        "new_affected_3": F.asm_new3.to_numpy(), "new_affected_6": F.asm_new6.to_numpy()})
    return FC.apply_constraints(out, snapshot["terrain"])


def dropped(report):
    """Plain-language lines for what `clean.build_snapshot` had to drop or found in conflict."""
    out = [f"{n} {what} readings in unknown unit '{unit}' ignored"
           for what in ("thermal", "speed", "elevation") for unit, n in report[f"unknown_{what}_units"].items()]
    clash = len(report["conflicting_terrain_cells"])
    return out + ([f"{clash} terrain cells have conflicting heights, first one used"] if clash else [])


def run(data_dir, out_dir, weights_dir=None):
    """Write the results to out_dir and return what run_info.json holds."""
    audit = {}
    tables = clean.read_tables(data_dir, audit=audit)
    names = tables["cell_names"]
    for w in tables["warnings"]:
        print("WARNING:", w, flush=True)
    try:
        bundle, problem = train.load(weights_dir or train.WEIGHTS_DIR), None
    except Exception as e:  # any load problem must still leave a usable, labelled run
        bundle, problem = None, f"{type(e).__name__}: {e}"
    load_warnings = bundle["warnings"] if bundle else []
    for w in load_warnings:
        print("WARNING:", w, flush=True)
    if len(tables["historical_transitions"]):
        ignition = features.fit_ignition(tables["historical_transitions"])
    elif bundle:
        ignition = bundle["ignition"]
    else:
        raise ValueError(f"no usable historical_transitions and no saved weights ({problem}): nothing can forecast")

    forecasts, plan, info, top_risk, traces, state, current = [], [], [], [], [], [], None
    for scenario, cutoff in read_requests(data_dir, tables):
        started = perf_counter()
        snap = clean.build_snapshot(tables, scenario, cutoff)
        model, reason, pred, steps, crew_steps = TRAINED, None, None, {}, []
        if bundle is None:
            model, reason = FALLBACK, problem
        else:
            try:
                pred = FC.predict_snapshot(snap, bundle, trace=steps)
                if steps.get("tracker", {}).get("used"):
                    model = TRACKER
            except Exception as e:
                model, reason = FALLBACK, f"{type(e).__name__}: {e}"
        if pred is None:
            pred = physics_forecast(snap, ignition)
        if scenario != current:
            state, current = tactical.start_state(snap["resources"]), scenario
        sent, state = tactical.plan_checkpoint(pred, snap["resources"], state, cutoff * tactical.STEP_MIN,
                                               trace=crew_steps)
        traces.append(explain.checkpoint(scenario, cutoff, steps if model == TRAINED else {}, crew_steps))
        pred = pred.assign(grid_id=pred["cell_id"])
        if names:  # back to the input's own cell ids; empty grid places are left out
            pred = pred[pred.cell_id.isin(names)].assign(cell_id=lambda d: d.cell_id.map(names))
            sent = [{**d, "from_cell": names[d["from_cell"]], "target_cell": names[d["target_cell"]],
                     "treated_cells": [names[c] for c in d["treated_cells"]]} for d in sent]
        unit_by_cell = {}
        for d in sent:
            for c in d.get("treated_cells", []):
                unit_by_cell.setdefault(c, d["unit_id"])
        ranked = pred.sort_values(["new_affected_6", "cell_id"], ascending=[False, True], kind="mergesort").head(TOP_N).copy()
        grid_num = ranked["grid_id"].str[1:].astype(int)
        ranked["rank"] = range(1, len(ranked) + 1)
        ranked["row"] = grid_num // 64
        ranked["col"] = grid_num % 64
        ranked["assigned_unit"] = ranked["cell_id"].map(unit_by_cell).fillna("")
        ranked["scenario_id"] = scenario
        ranked["model"] = model
        top_risk.append(ranked[TOP_RISK_COLS])
        forecasts.append(pred.assign(scenario_id=scenario, model=model))
        plan += [{**d, "scenario_id": scenario, "cutoff_step": cutoff, "model": model,
                  "treated_cells": " ".join(d["treated_cells"])} for d in sent]
        info.append({"scenario_id": scenario, "cutoff_step": cutoff, "model": model,
                     "fallback_reason": reason, "units_sent": len(sent),
                     "elapsed_seconds": perf_counter() - started,
                     "warnings": load_warnings + tables["warnings"] + dropped(snap["report"])})
        print(f"{scenario} step {cutoff}: {model}, {len(sent)} units sent"
              + (f" (FALLBACK: {reason})" if reason else ""), flush=True)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(forecasts)[["scenario_id", "cutoff_step", "cell_id", *FC.OUT_COLS, "model"]].to_csv(
        out / "forecasts.csv", index=False)
    pd.DataFrame(plan, columns=PLAN_COLS).to_csv(out / "crew_plan.csv", index=False)
    pd.concat(top_risk)[TOP_RISK_COLS].to_csv(out / "top_risk.csv", index=False)
    cells = out / "cells.csv"  # lets the map place renamed cells
    cells.unlink(missing_ok=True)
    if names:
        pd.DataFrame({"cell_id": names.values(), "grid_id": names.keys()}).to_csv(cells, index=False)
    (out / "trace.json").write_text(json.dumps({"feature_gain": explain.feature_gain(bundle), "checkpoints": traces},
                                               separators=(",", ":")), encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (out / "analysis.json").write_text(json.dumps(analysis.build(tables, audit, info), indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with the organizer CSVs")
    ap.add_argument("--out", required=True, help="folder for the results")
    ap.add_argument("--require-trained", action="store_true",
                    help="exit with code 2 if any checkpoint was not answered by the saved model")
    a = ap.parse_args()
    results = run(a.data, a.out)
    if a.require_trained and any(i["model"] != TRAINED for i in results):
        sys.exit(2)
