"""Measured results for the demo page, read from the committed result files. Issue #26.

Nothing is computed or invented here. A result whose file is missing becomes None and the page says so.
`JOURNEY` and the `TESTED` scores exist only in reports, so they are typed here; tests/test_ui/test_page_evidence.py checks them
against those reports.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "docs" / "ps1_blackout" / "outputs"
SYNTHETIC = ROOT / "docs" / "ps1_blackout" / "synthetic_scores.json"
R5 = ROOT / "docs" / "vision" / "r5_eval.json"
TARGETS = ("burning_now", "affected_now", "new_affected_3", "new_affected_6")

# docs/ps1_blackout/README.md, "Headline numbers": mean PR-AUC for burning now / new in 30 / new in 60 min.
JOURNEY = [
    ["Naive guess", "Hot reading nearby means fire", 0.177, 0.166, 0.259],
    ["Physics only", "Wind, slope and fuel decide the spread", 0.321, 0.434, 0.602],
    ["LightGBM", "Decision trees learn from sensors and physics together", 0.417, 0.448, 0.632],
    ["+ heat history", "How strong, how recent and how near each hot reading was", 0.443, 0.496, 0.648],
    ["Three-model blend", "LightGBM, a neural net and ExtraTrees vote", 0.450, 0.522, 0.666],
    ["+ 30% CNN", "An image model re-orders the cells by fire shape", 0.448, 0.554, 0.696],
]

TESTED = [
    {"name": "Wildfire-FM", "what": "Pretrained wildfire foundation model, used without retraining",
     "result": "At a 10% weight, the 60-minute score fell from .650 to .608. Alone it scored .216.", "verdict": "Rejected",
     "source": "docs/ps1_blackout/README.md"},
    {"name": "Sensor trust weights", "what": "Weight each sensor by how often it agrees with the others",
     "result": "Mean score .5195 to .5215 on CAL01. Our rule asks for at least +.02.", "verdict": "Left out",
     "source": "docs/ps1_blackout/outputs/feature_ablation.json"},
    {"name": "Local wind", "what": "Wind for each cell instead of one average",
     "result": "Mean score .5195 to .5285 on CAL01, but .3291 to .3183 on synthetic fires.", "verdict": "Left out",
     "source": "docs/ps1_blackout/outputs/feature_ablation.json"},
    {"name": "Extra calibration", "what": "Rescale the two current-state outputs",
     "result": "Changes were tiny, and affected now did not improve on synthetic fires.", "verdict": "Left out",
     "source": "docs/ps1_blackout/outputs/calibration_ablation.json"},
    {"name": "Physics in the blend", "what": "Let the spread simulation vote as a fourth model",
     "result": "At most +.013 and +.014. Our rule asks for at least +.02.", "verdict": "Fallback only",
     "source": "docs/ps1_blackout/m2_ml_blend/RESULTS.md"},
    {"name": "M7 ResNet18 U-Net", "what": "A larger image model, trained on synthetic fires",
     "result": "60-minute score .178 against .200 for the blend, over three synthetic runs.", "verdict": "Not connected",
     "source": "docs/ps1_blackout/neural_spread/RESULTS.md"},
    {"name": "CVaR crew planner", "what": "Plan for the worst 10% of 200 sampled fires",
     "result": "Reached 120.8 cells against 125 for Adaptive on CAL01, physics forecast.", "verdict": "Left out",
     "source": "docs/ps1_blackout/outputs/crew_policies.json"},
    {"name": "ASUFM, eitanlebras U-Net", "what": "Published fire-spread networks",
     "result": "No downloadable weights were found, so they were never run.", "verdict": "Not used",
     "source": "app/ps1/mm/registry.json"},
    {"name": "FirePFN", "what": "Pretrained fire model",
     "result": "It expects 12-hour steps and 16 fixed inputs. Our data has 10-minute steps.", "verdict": "Not used",
     "source": "app/ps1/mm/registry.json"},
]


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def _damage():
    d = _read(OUTPUTS / "damaged_sensors.json")
    if not d:
        return None
    return {"levels": d["levels_lost_repeated_random"],
            "pr_auc": {lv: {"trained": m["left_out"], "physics": m["physics"]} for lv, m in d["pr_auc"].items()}}


def _reliability():
    d = _read(OUTPUTS / "damaged_sensors.json")
    rows = (d or {}).get("reliability", {}).get("left_out")
    return [{"target": r["target"], "count": r["count"], "predicted": r["mean_predicted"], "observed": r["observed"]}
            for r in rows] if rows else None


def _synthetic():
    d = _read(SYNTHETIC)
    if not d:
        return None
    base = {}
    for t in TARGETS:  # fires with no positive cell have no PR-AUC, so they are left out of the base rate too
        rows = [f["trained_blend"][t] for f in d["fires"].values() if f["trained_blend"][t]["pr_auc"] is not None]
        base[t] = sum(r["baseline_pr_auc"] for r in rows) / len(rows)
    return {"trained": d["mean_pr_auc"]["trained_blend"], "physics": d["mean_pr_auc"]["physics_baseline"], "no_skill": base,
            "train_fires": len(d["train"]), "test_fires": len(d["fires"])}


def _crew():
    out = []
    for name, file in (("CAL01", "crew_policies.json"), ("Synthetic", "crew_policies_synthetic.json")):
        d = _read(OUTPUTS / file)
        if not d:
            continue
        for key, forecast in (("physics_only", "physics"), ("saved_model", "trained")):
            p = d["forecasts"][key]["policies"]
            out.append({"test": name, "forecast": forecast, "cells": d["truth_new_affected_6_cells"],
                        "policies": [[k, round(p[k]["cells_reached_mean"], 1), p[k]["cells_reached_min"],
                                      p[k]["cells_reached_max"]] for k in d["policies"]]})
    return out or None


def _satellite():
    d = _read(R5)
    if not d:
        return None
    m = d["metrics"]
    return {"tiles": d["tiles_evaluated"], "model": m["average_of_five"]["pr_auc_spread"],
            "fire_stays_put": m["persistence"]["pr_auc_spread"]}


def collect() -> dict:
    return {"journey": JOURNEY, "tested": TESTED, "damage": _damage(), "reliability": _reliability(),
            "synthetic": _synthetic(), "crew": _crew(), "satellite": _satellite()}


def as_script_json() -> str:
    """JSON that is safe inside a <script> element."""
    return json.dumps(collect(), separators=(",", ":")).replace("<", "\\u003c")
