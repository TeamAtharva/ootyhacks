"""EXPERIMENT RECORD, not the supported command: use app/ps1/replay.py, which runs the saved weights.
Earlier entry point for PS1 "The Blackout" (blend v2 + 30% U-Net CNN, isotonic-calibrated).
Run: cd app/ps1 && python predict.py [--data DIR] [--out FILE] [--crew FILE] --mode cached|live|fallback
Called by nothing. predict_blind3.py is the training script (no CLI, fixed output name, no fallback);
this wraps it with a CLI, the detector (any input format), the router (M1 fallback + honest banner) and the crew plan (crew.py).
Reads from --data (default ../../data/ps1): thermal_packets, weather_packets, scenario_catalog (+ core_reference/terrain, resources).
Writes --out: scenario_id, cutoff_step, cell_id, bel_burning_now, bel_affected_now, p_new_affected_3, p_new_affected_6
and --crew: scenario_id, cutoff_step, unit_id, target_cell, treated_cells.
Modes (you must pick one): cached = look up stored rows in blind_predictions_v3.csv via the router, NOT a model run (seconds); live = retrain on CAL01 then predict (slow), falls back to M1 on error;
fallback = M1 physics only (CAL01 new3 .29 / new6 .42).
Blind scenarios and fixed cutoffs only. The scoring metric is unknown: `TODO: confirm`.
"""
import argparse, json, os, random, shutil, sys, tempfile, traceback
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "docs" / "ps1_blackout" / "m2_ml_blend"))
random.seed(0); np.random.seed(0)
N = 64
CACHED_LABEL = "stored predictions, not a model run"
CUTOFFS = [18, 30, 42, 54, 66]  # TODO confirm: taken from calibration_truth.csv and blind_predictions_v3.csv


def run_live(out):
    import predict_blind3 as P3
    P3.main()
    shutil.copy(HERE / "blind_predictions_v3.csv", out)
    return "full pool (live retrain)"


def run_via_router(out, mode, data):
    if mode == "cached": print(CACHED_LABEL, flush=True)
    import clean
    from mm import detector, router
    clean.DATA = Path(data)
    D = Path(data); core = D / "core_reference"
    files = [D / "thermal_packets.csv", D / "weather_packets.csv", core / "terrain.csv" if (core / "terrain.csv").exists() else D / "terrain.csv"]
    L = detector.load_inputs(files); tables = L["tables"]
    missing = {"thermal", "weather", "terrain"} - set(tables)
    if missing: raise SystemExit(f"detector could not identify tables {missing}: {L['report']}")
    cat = pd.read_csv(D / "scenario_catalog.csv").set_index("scenario_id")
    reg = json.loads(router.REG.read_text())
    if mode == "fallback":
        for m in reg["models"]: m["status"] = "active" if m.get("fallback") else "skip"
    tmp = Path(tempfile.mkdtemp()) / "registry.json"; tmp.write_text(json.dumps(reg))
    rows, banner = [], ""
    for scn in cat.index[cat.split == "blind"]:
        for c in CUTOFFS:  # same cutoffs as calibration_truth / blind_predictions_v3.csv
            o, info = router.run(tables, scn, int(c), cat.loc[scn, "initial_ignition_cell"], registry=tmp)
            banner = info["banner"]
            rows.append(pd.DataFrame({"scenario_id": scn, "cutoff_step": int(c), "cell_id": o.cell_id, "bel_burning_now": o.burning_now,
                                      "bel_affected_now": o.affected_now, "p_new_affected_3": o.new_affected_3, "p_new_affected_6": o.new_affected_6}))
            print(scn, c, info["used"], banner, flush=True)
    pd.concat(rows).to_csv(out, index=False)
    return f"{CACHED_LABEL} | {banner}" if mode == "cached" else banner


def write_crew(pred_csv, crew_out, data):
    import crew
    D = Path(data); rp = D / "core_reference" / "resources.csv"
    res = pd.read_csv(rp if rp.exists() else D / "resources.csv"); P = pd.read_csv(pred_csv); rows = []
    for (scn, c), g in P.groupby(["scenario_id", "cutoff_step"]):
        g = g.sort_values("cell_id")
        p = g.p_new_affected_6.to_numpy().reshape(N, N)  # already excludes affected cells
        for unit, target, idx in crew.plan(p, res):
            rows.append({"scenario_id": scn, "cutoff_step": c, "unit_id": unit, "target_cell": target,
                         "treated_cells": " ".join(f"C{i:04d}" for i in idx)})
    pd.DataFrame(rows).to_csv(crew_out, index=False)
    print(f"crew plan: {len(rows)} dispatches -> {crew_out}")


def main():
    a = argparse.ArgumentParser(description="PS1 Blackout: predictions + crew plan")
    a.add_argument("--data", default=str(HERE.parents[1] / "data" / "ps1"))
    a.add_argument("--out", default=str(HERE / "predictions.csv"))
    a.add_argument("--crew", default=str(HERE / "crew_plan.csv"))
    a.add_argument("--mode", choices=["cached", "live", "fallback"], required=True)
    a = a.parse_args()
    banner = ""
    if a.mode == "live":
        try: banner = run_live(a.out)
        except Exception:
            traceback.print_exc(); print("LIVE FAILED -> falling back to M1 physics model"); a.mode = "fallback"
    if a.mode in ("cached", "fallback"):
        banner = run_via_router(a.out, a.mode, a.data)
    print("BANNER:", banner, "| predictions:", a.out)
    write_crew(a.out, a.crew, a.data)


if __name__ == "__main__":
    main()
