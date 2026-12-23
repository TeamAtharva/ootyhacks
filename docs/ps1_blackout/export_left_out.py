"""Save the CAL01 forecasts of models that never saw the checkpoint they forecast, for the demo page.

    python docs/ps1_blackout/export_left_out.py --data data/ps1 --out docs/ps1_blackout/outputs/cal01_left_out.json

Same protocol as `left_out` on clean readings in score_damaged_sensors.py: fit on four checkpoints, forecast the
fifth. The file holds forecasts and scores only, never the truth. Layers are bytes in base64: value / 255, 4,096
cells in cell_id order. CAL01 is one fire and was also used for tuning.
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app" / "ps1"))
import clean  # noqa: E402
import train  # noqa: E402
from forecast import OUT_COLS, predict_snapshot  # noqa: E402
from forecast_eval import score  # noqa: E402


def main(data, seed=0):
    clean.DATA = data
    tables, truth = clean.read_tables(data), clean.load("calibration_truth")
    truth = truth[truth.scenario_id == "CAL01"]
    out = {"what": "CAL01 forecasts, each checkpoint forecast by models fitted without it", "scenario": "CAL01",
           "seed": seed, "encoding": "base64 bytes, value / 255, 4096 cells in cell_id order",
           "caveat": "One fire, also used for tuning. Not evidence about a new fire.", "checkpoints": []}
    for c in sorted(truth.cutoff_step.unique()):
        bundle = train.fit(tables, truth[truth.cutoff_step != c], ["CAL01"], seed)
        p = predict_snapshot(clean.build_snapshot(tables, "CAL01", int(c)), bundle)
        out["versions"] = bundle["meta"]["versions"]
        s = score(p, truth[truth.cutoff_step == c])
        out["checkpoints"].append({
            "cutoff_step": int(c), "pr_auc": {k: round(float(s[k]["pr_auc"]), 4) for k in OUT_COLS},
            "layers": {k: base64.b64encode(np.round(p[k].to_numpy() * 255).astype(np.uint8).tobytes()).decode()
                       for k in OUT_COLS}})
        print("checkpoint", c, out["checkpoints"][-1]["pr_auc"], flush=True)
    out["mean_pr_auc"] = {k: round(float(np.mean([r["pr_auc"][k] for r in out["checkpoints"]])), 4) for k in OUT_COLS}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=clean.DATA)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    result = main(a.data, a.seed)
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(result["mean_pr_auc"])
