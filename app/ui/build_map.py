"""Turn one PS1 replay run into a single offline HTML map. Issue #17.

    python app/ui/build_map.py --run out --html out/map.html [--data data/ps1] [--scores scores.json]

--data adds what the sensors sent and what cleaning kept at each checkpoint, the terrain, and for CAL01 what really
happened. --scores adds measured scores written by app/ps1/forecast_eval.py. The measured results of our tests come from
evidence.py. Nothing is invented: what was not supplied is shown as not available.
"""
import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app" / "ps1"))
import analysis  # noqa: E402

LAYERS = ["burning_now", "affected_now", "new_affected_3", "new_affected_6"]
WEIGHTS_NOTE = ("0.5 LightGBM + 0.3 MLP + 0.2 ExtraTrees, then a U-Net re-ranker at 0.3. Chosen on CAL01, one fire that was "
                "also used for tuning. No independently validated weight exists.")

LEFT_OUT = ROOT / "docs" / "ps1_blackout" / "outputs" / "cal01_left_out.json"
MANIFEST = ROOT / "app" / "ps1" / "weights" / "MANIFEST.json"
COVERS = ["unknown", "grass", "shrub", "forest", "rock"]
HOT = 0.5  # same limit as source_trust.HOT

SATELLITE = Path(__file__).resolve().parents[2] / "docs" / "vision" / "demo_tiles.json"


def satellite():
    """Saved satellite evidence (app/vision/demo_tiles.py), or None. Display only: never an input to a forecast."""
    return json.loads(SATELLITE.read_text(encoding="utf-8")) if SATELLITE.exists() else None


def pack(values) -> str:
    """0..255 whole numbers as base64, one byte per cell."""
    return base64.b64encode(np.asarray(values).astype(np.uint8).tobytes()).decode()


def readings(thermal, cutoff):
    """Mean of each cell's cleaned readings from the last 3 steps visible at the checkpoint."""
    m = thermal[thermal.event_step > cutoff - 3].groupby("cell_id").thermal_value.mean()
    return {int(k[1:]): round(float(v), 2) for k, v in m.items()}


def intake(tables, snap):
    """What arrived, what was still on its way, and what cleaning did with it, at one checkpoint."""
    import source_trust
    s, c, kept = snap["scenario_id"], snap["cutoff_step"], snap["thermal"]
    sent = tables["thermal_packets"]
    sent = sent[(sent.scenario_id == s) & (sent.event_step <= c)]
    here = sent[sent.available_step <= c]
    value, pct = pd.to_numeric(here.thermal_value, errors="coerce"), here.thermal_unit.eq("pct")
    known = here.thermal_unit.isin(["pct", "fraction"])
    good = known & value.where(~pct, value / 100).between(0, 1)
    trust = source_trust.source_scores(kept, snap["sources"], c).set_index("source_id")
    kinds = snap["sources"].set_index("source_id")["sensor_type"].astype(str) if len(snap["sources"]) else {}
    rows = []
    for src in trust.index:
        mine = here.source_id.eq(src)
        delay = (here.available_step - here.event_step)[mine]
        rows.append({"id": src, "kind": kinds.get(src, "unknown"), "sent": int(sent.source_id.eq(src).sum()),
                     "arrived": int(mine.sum()), "broken": int((mine & ~good).sum()), "kept": int(kept.source_id.eq(src).sum()),
                     "delay": round(float(delay.mean()) * 10, 1) if len(delay) else None,
                     "agree": round(float(trust.score[src]), 3), "why": trust.reason[src]})
    hot = kept.assign(hot=kept.thermal_value > HOT).groupby(["cell_id", "event_step", "source_id"]).hot.max()
    pair = hot.groupby(level=[0, 1]).agg(["size", "sum"])
    shared = pair[pair["size"] > 1]
    steps = np.arange(c + 1)
    wx = snap["weather"]
    now = wx[wx.event_step >= c - 6]
    u, v = 0.0, 0.0
    if len(now):
        import stages
        u, v = stages.wind_now(wx.assign(scenario_id=s), s, c)
    return {"sent": len(sent), "arrived": len(here), "waiting": len(sent) - len(here),
            "broken": int((~good).sum()), "repeats": int(good.sum()) - len(kept), "kept": len(kept),
            "converted": int((pct & good).sum()), "sources": rows,
            "shared": len(shared), "conflicts": int(((shared["sum"] > 0) & (shared["sum"] < shared["size"])).sum()),
            "cells_seen": int(kept[kept.event_step > c - 3].cell_id.nunique()),
            "cells_ever": int(kept.cell_id.nunique()),
            "by_step": [np.bincount(d.event_step.astype(int).clip(0, c), minlength=c + 1)[steps].tolist()
                        for d in (here, sent[sent.available_step > c])],
            "wind": {"u": round(u, 2), "v": round(v, 2), "stations": int(now.station_id.nunique()), "packets": len(wx),
                     "temp": _number(now.temp_c.mean(), 1) if "temp_c" in now and len(now) else None,
                     "humidity": _number(now.humidity_pct.mean(), 0) if "humidity_pct" in now and len(now) else None}}


def terrain_layers(terrain):
    """Height, fuel and land cover for drawing the ground. Terrain rows are in cell order."""
    h = terrain.elevation.astype(float)
    low, high = float(h.min()), float(h.max())
    cover = terrain.land_cover.map({k: i for i, k in enumerate(COVERS)}).fillna(0)
    return {"low": round(low), "high": round(high), "height": pack(((h - low) / ((high - low) or 1) * 255).round()),
            "fuel": pack((terrain.fuel_density.fillna(0).clip(0, 1) * 255).round()), "cover": pack(cover), "covers": COVERS}


def _is_organizer_file(data_dir, name):
    want = json.loads(MANIFEST.read_text(encoding="utf-8")).get("data_sha256", {}).get(name) if MANIFEST.exists() else None
    path = Path(data_dir) / name
    return bool(want) and path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == want


def held_out(data_dir):
    """CAL01 truth beside forecasts from models that never saw that checkpoint, or None.

    Only for the exact organizer files: other data under the same scenario name would not match the saved forecasts.
    """
    names = ("calibration_truth.csv", "thermal_packets.csv")
    if not LEFT_OUT.exists() or not all(_is_organizer_file(data_dir, n) for n in names):
        return None
    saved = json.loads(LEFT_OUT.read_text(encoding="utf-8"))
    truth = pd.read_csv(Path(data_dir) / names[0])
    truth = truth[truth.scenario_id == saved["scenario"]]
    out = []
    for c in saved["checkpoints"]:
        t = truth[truth.cutoff_step == c["cutoff_step"]].sort_values("cell_id")
        bits = sum(t[k].to_numpy().astype(int) << i for i, k in enumerate(LAYERS + ["burnable"]))
        out.append({"step": c["cutoff_step"], "pr_auc": c["pr_auc"], "layers": c["layers"], "truth": pack(bits)})
    return {"scenario": saved["scenario"], "mean_pr_auc": saved["mean_pr_auc"], "checkpoints": out}


def from_input(data_dir, checkpoints):
    """Everything the page shows that comes from the input tables instead of the replay output."""
    sys.path.insert(0, str(ROOT / "app" / "ps1"))
    import clean
    audit = {}
    tables, views, ground = clean.read_tables(Path(data_dir), audit=audit), {}, None
    for s, c in checkpoints:
        snap = clean.build_snapshot(tables, s, c)
        views[s, c] = {"readings": readings(snap["thermal"], c), "intake": intake(tables, snap)}
        ground = ground or terrain_layers(snap["terrain"])
    units = [{"unit": str(r.unit_id), "start": int(r.start_cell[1:]), "speed": _number(r.speed_m_per_min, 0),
              "capacity": int(r.capacity_cells), "rest": _number(r.cooldown_min, 0)} for r in tables["resources"].itertuples()]
    ignition = {str(r.scenario_id): int(r.initial_ignition_cell[1:]) for r in tables["scenario_catalog"].itertuples()
                if isinstance(r.initial_ignition_cell, str)}
    return {"views": views, "terrain": ground, "units": units, "ignition": ignition, "held_out": held_out(data_dir),
            "analysis": analysis.build(tables, audit)}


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
    given = from_input(data_dir, [(i["scenario_id"], i["cutoff_step"]) for i in info]) if data_dir else {}
    seen = given.get("views", {})
    traced = json.loads((run / "trace.json").read_text(encoding="utf-8")) if (run / "trace.json").exists() else {}
    steps = {(t["scenario_id"], t["cutoff_step"]): {k: t[k] for k in ("layers", "inputs", "guard", "crew")}
             for t in traced.get("checkpoints", [])}
    views = []
    for i in info:
        key = i["scenario_id"], i["cutoff_step"]
        f = forecasts[(forecasts.scenario_id == key[0]) & (forecasts.cutoff_step == key[1])]
        f = f.set_index("cell_id")[list(LAYERS)].reindex([f"C{n:04d}" for n in range(4096)], fill_value=0)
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
                      "layers": {k: f[k].round(3).tolist() for k in LAYERS}, "readings": seen.get(key, {}).get("readings"),
                      "intake": seen.get(key, {}).get("intake"), "trace": steps.get(key),
                      "crew": [_dispatch(d, grid) for d in p.itertuples()],
                      "top_risk": top_rows, "top_risk_note": top_note})
    measured = json.loads(Path(scores).read_text(encoding="utf-8"))["mean_pr_auc"] if scores else None
    analysis_file = run / "analysis.json"
    processing = (json.loads(analysis_file.read_text(encoding="utf-8")) if analysis_file.is_file()
                  else given.get("analysis"))
    if processing:
        processing = {**processing, "routing": analysis.routing(info)}
    return {"views": views, "scores": measured, "weights_note": WEIGHTS_NOTE, "satellite": satellite(),
            "feature_gain": traced.get("feature_gain") or None, "analysis": processing,
            **{k: given.get(k) for k in ("terrain", "units", "ignition", "held_out")}}


def build(run_dir, html, data_dir=None, scores=None, *, uploaded=False):
    payload = collect(run_dir, data_dir, scores)
    payload["uploaded"] = uploaded
    data = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    routing = json.dumps(analysis.routing(), separators=(",", ":")).replace("<", "\\u003c")
    page = (Path(__file__).parent / "map.html").read_text(encoding="utf-8")
    page = page.replace("/*EVIDENCE*/null", evidence.as_script_json()).replace("/*DATA*/null", data)
    page = page.replace("/*ROUTING*/null", routing)
    Path(html).write_text(page, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the --out folder of replay.py")
    ap.add_argument("--html", required=True)
    ap.add_argument("--data", help="folder with the organizer CSVs")
    ap.add_argument("--scores", help="JSON written by forecast_eval.py --out")
    ap.add_argument("--uploaded", action="store_true", help="identify this recording as user-supplied even when opened offline")
    a = ap.parse_args()
    build(a.run, a.html, a.data, a.scores, uploaded=a.uploaded)
    print("wrote", a.html)
