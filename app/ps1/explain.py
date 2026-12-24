"""Record what each step of one replay answered, so the demo page can show it. Display only: nothing reads it back.

Layers are written as base64 bytes (value = byte / 255, 4,096 cells in grid order), which keeps the page small.
"""
import base64

import numpy as np

LAYERS = {
    "burning_now": ("physics", "lightgbm", "neural_net", "extra_trees"),
    "affected_now": ("lightgbm", "neural_net", "extra_trees"),
    "new_affected_3": ("physics", "lightgbm", "neural_net", "extra_trees", "calibrated", "cnn", "reranked"),
    "new_affected_6": ("physics", "lightgbm", "neural_net", "extra_trees", "calibrated", "cnn", "reranked"),
}
TOP_INPUTS = 12


def pack(values) -> str:
    v = np.nan_to_num(np.asarray(values, float))
    return base64.b64encode(np.round(np.clip(v, 0, 1) * 255).astype(np.uint8).tobytes()).decode()


def checkpoint(scenario, cutoff, steps, crew) -> dict:
    """`steps` is what forecast.predict_snapshot traced, or {} when the physics fallback made the forecast."""
    layers = {t: {k: pack(steps[t][k]) for k in names if k in steps[t]} for t, names in LAYERS.items() if t in steps}
    return {"scenario_id": scenario, "cutoff_step": cutoff, "layers": layers, "inputs": steps.get("inputs"),
            "guard": steps.get("guard"), "tracker": steps.get("tracker"), "crew": crew}


def feature_gain(bundle) -> dict:
    """Share of LightGBM's total split gain per input, largest first. {} without trained weights."""
    out = {}
    for t, models in (("burning_now", "now"), ("new_affected_6", "later")):
        lgbs = getattr((bundle or {}).get(models, {}).get(t), "lgbs", None)
        if not lgbs:
            continue
        gain = np.mean([m.booster_.feature_importance("gain") for m in lgbs], axis=0)
        names, total = lgbs[0].booster_.feature_name(), gain.sum() or 1.0
        out[t] = [[names[i], round(float(gain[i] / total), 4)] for i in np.argsort(-gain)[:TOP_INPUTS]]
    return out
