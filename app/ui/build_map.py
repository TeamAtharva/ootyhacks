"""Turn one PS1 replay run into a single offline HTML map. Issue #17.

    python app/ui/build_map.py --run out --html out/map.html [--data data/ps1] [--scores scores.json]

--data adds the sensor readings that were visible at each checkpoint. --scores adds measured scores written by
app/ps1/forecast_eval.py. Nothing is invented: what was not supplied is shown as not available.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

LAYERS = ["burning_now", "affected_now", "new_affected_3", "new_affected_6"]
WEIGHTS_NOTE = ("Blend 0.5 LightGBM, 0.3 neural net, 0.2 ExtraTrees, then 0.3 CNN. Chosen on CAL01, one fire that was "
                "also used for tuning. No independently validated weight exists.")

SATELLITE = Path(__file__).resolve().parents[2] / "docs" / "vision" / "demo_tiles.json"


def satellite():
    """Saved satellite evidence (app/vision/demo_tiles.py), or None. Display only: never an input to a forecast."""
    return json.loads(SATELLITE.read_text(encoding="utf-8")) if SATELLITE.exists() else None


def readings(data_dir, checkpoints):
    """Mean of each cell's cleaned readings from the last 3 steps visible at the checkpoint."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ps1"))
    import clean
    tables, out = clean.read_tables(Path(data_dir)), {}
    for s, c in checkpoints:
        t = clean.build_snapshot(tables, s, c)["thermal"]
        m = t[t.event_step > c - 3].groupby("cell_id").thermal_value.mean()
        out[s, c] = {int(k[1:]): round(float(v), 2) for k, v in m.items()}
    return out


def _number(value, digits):
    """Rounded float, or None when the run did not record the value."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(value) else round(value, digits)


def _dispatch(d, grid=None) -> dict:
    """One crew move as the map shows it. Optional columns missing from older runs stay None or []."""
    treated = getattr(d, "treated_cells", "")
    treated = [] if not isinstance(treated, str) else treated.split()
    if grid:
        treated = [grid.get(t, t) for t in treated]
    return {"unit": d.unit_id, "from": int(d.from_cell[1:]), "to": int(d.target_cell[1:]),
            "depart": _number(getattr(d, "depart_min", None), 0), "arrive": round(d.arrive_min),
            "cells": round(d.expected_cells, 1), "treated": treated}


def collect(run_dir, data_dir=None, scores=None) -> dict:
    run = Path(run_dir)
    forecasts = pd.read_csv(run / "forecasts.csv")
    plan = pd.read_csv(run / "crew_plan.csv", dtype={"unit_id": str, "from_cell": str, "target_cell": str,
                                                    "treated_cells": str})
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    top_path = run / "top_risk.csv"
    top = None
    if top_path.exists():
        top = pd.read_csv(top_path, dtype={"scenario_id": str, "cell_id": str, "assigned_unit": str, "model": str})
        top["assigned_unit"] = top["assigned_unit"].fillna("")
    grid = None
    if (run / "cells.csv").exists():  # the input used other cell ids: draw on the 64x64 grid
        cells = pd.read_csv(run / "cells.csv", dtype=str)
        grid = dict(zip(cells.cell_id, cells.grid_id))
        forecasts["cell_id"] = forecasts.cell_id.astype(str).map(grid)
        plan[["from_cell", "target_cell"]] = plan[["from_cell", "target_cell"]].apply(lambda c: c.astype(str).map(grid))
    seen = readings(data_dir, [(i["scenario_id"], i["cutoff_step"]) for i in info]) if data_dir else {}
    views = []
    for i in info:
        key = i["scenario_id"], i["cutoff_step"]
        f = forecasts[(forecasts.scenario_id == key[0]) & (forecasts.cutoff_step == key[1])]
        f = f.set_index("cell_id").reindex([f"C{n:04d}" for n in range(4096)], fill_value=0)
        p = plan[(plan.scenario_id == key[0]) & (plan.cutoff_step == key[1])]
        if top is None:
            top_rows = []
            top_note = ("Top risk list not available: top_risk.csv is missing; "
                        "re-run app/ps1/replay.py to write it.")
        else:
            t = top[(top.scenario_id == key[0]) & (top.cutoff_step == key[1])].sort_values("rank").head(20)
            top_rows = [{"rank": int(x.rank), "cell_id": x.cell_id, "row": int(x.row), "col": int(x.col),
                         "burning_now": float(x.burning_now), "affected_now": float(x.affected_now),
                         "new_affected_3": float(x.new_affected_3), "new_affected_6": float(x.new_affected_6),
                         "model": x.model, "assigned_unit": x.assigned_unit}
                        for x in t.itertuples()]
            top_note = "" if top_rows else ("Top risk list not available for this checkpoint; "
                                            "re-run app/ps1/replay.py.")
        views.append({"scenario": key[0], "step": key[1], "model": i["model"],
                      # first part only: the full message can hold local file paths
                      "fallback": (i.get("fallback_reason") or "").split(":")[0],
                      "seconds": _number(i.get("elapsed_seconds"), 1), "units_sent": i.get("units_sent"),
                      "layers": {k: f[k].round(3).tolist() for k in LAYERS}, "readings": seen.get(key),
                      "crew": [_dispatch(d, grid) for d in p.itertuples()],
                      "top_risk": top_rows, "top_risk_note": top_note})
    measured = json.loads(Path(scores).read_text(encoding="utf-8"))["mean_pr_auc"] if scores else None
    return {"views": views, "scores": measured, "weights_note": WEIGHTS_NOTE, "satellite": satellite()}


def build(run_dir, html, data_dir=None, scores=None):
    data = json.dumps(collect(run_dir, data_dir, scores), separators=(",", ":")).replace("<", "\\u003c")
    page = (Path(__file__).parent / "map.html").read_text(encoding="utf-8").replace("/*DATA*/null", data)
    Path(html).write_text(page, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the --out folder of replay.py")
    ap.add_argument("--html", required=True)
    ap.add_argument("--data", help="folder with the organizer CSVs")
    ap.add_argument("--scores", help="JSON written by forecast_eval.py --out")
    a = ap.parse_args()
    build(a.run, a.html, a.data, a.scores)
    print("wrote", a.html)
