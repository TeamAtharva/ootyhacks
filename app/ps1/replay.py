"""Run the whole PS1 chain offline: readings in, forecasts and crew plan out.

    python app/ps1/replay.py --data data/ps1 --out out

Writes forecasts.csv, crew_plan.csv and run_info.json. If the trained weights are missing or fail,
a physics-only forecast is used, and every output row says so in its `model` column.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import clean
import features
import forecast as FC
import tactical
import train

TRAINED, FALLBACK = "trained_blend", "physics_fallback"
PLAN_COLS = ["scenario_id", "cutoff_step", "unit_id", "from_cell", "target_cell", "depart_min",
             "arrive_min", "expected_cells", "treated_cells", "model"]


def read_requests(data_dir):
    """(scenario_id, cutoff_step) pairs asked for by checkpoints.csv, in time order."""
    c = clean.read_tables(data_dir)["checkpoints"]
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


def run(data_dir, out_dir, weights_dir=None):
    tables = clean.read_tables(data_dir)
    try:
        bundle, problem = train.load(weights_dir or train.WEIGHTS_DIR), None
    except Exception as e:  # any load problem must still leave a usable, labelled run
        bundle, problem = None, f"{type(e).__name__}: {e}"
    ignition = features.fit_ignition(tables["historical_transitions"])

    forecasts, plan, info, state, current = [], [], [], [], None
    for scenario, cutoff in read_requests(data_dir):
        snap = clean.build_snapshot(tables, scenario, cutoff)
        model, reason, pred = TRAINED, None, None
        if bundle is None:
            model, reason = FALLBACK, problem
        else:
            try:
                pred = FC.predict_snapshot(snap, bundle)
            except Exception as e:
                model, reason = FALLBACK, f"{type(e).__name__}: {e}"
        if pred is None:
            pred = physics_forecast(snap, ignition)
        if scenario != current:
            state, current = tactical.start_state(snap["resources"]), scenario
        sent, state = tactical.plan_checkpoint(pred, snap["resources"], state, cutoff * tactical.STEP_MIN)
        forecasts.append(pred.assign(scenario_id=scenario, model=model))
        plan += [{**d, "scenario_id": scenario, "cutoff_step": cutoff, "model": model,
                  "treated_cells": " ".join(d["treated_cells"])} for d in sent]
        info.append({"scenario_id": scenario, "cutoff_step": cutoff, "model": model,
                     "fallback_reason": reason, "units_sent": len(sent)})
        print(f"{scenario} step {cutoff}: {model}, {len(sent)} units sent"
              + (f" (FALLBACK: {reason})" if reason else ""), flush=True)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(forecasts)[["scenario_id", "cutoff_step", "cell_id", *FC.OUT_COLS, "model"]].to_csv(
        out / "forecasts.csv", index=False)
    pd.DataFrame(plan, columns=PLAN_COLS).to_csv(out / "crew_plan.csv", index=False)
    (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with the organizer CSVs")
    ap.add_argument("--out", required=True, help="folder for the results")
    a = ap.parse_args()
    run(a.data, a.out)
