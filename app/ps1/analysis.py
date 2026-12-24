"""Plain-language audit of how uploaded files were handled and weighted, for display only."""
import math

ROLE_LABELS = {
    "checkpoints": "Forecast times",
    "thermal_packets": "Thermal readings",
    "weather_packets": "Weather observations",
    "terrain": "Terrain",
    "resources": "Crew resources",
    "historical_transitions": "Historical spread transitions",
    "sensor_sources": "Sensor metadata",
    "scenario_catalog": "Fire catalog",
    "mapping": "Column name mapping",
}

routing_rows = [
    {"model": "Physics spread model", "weight": "Input and fallback",
     "why": "Simulates spread to 8 neighbouring cells from wind, slope, fuel and moisture. Its output is a feature for the ensemble."},
    {"model": "LightGBM", "weight": "50% of ensemble",
     "why": "Five gradient-boosted tree classifiers, averaged for each target."},
    {"model": "Multilayer perceptron (MLP)", "weight": "30% of ensemble",
     "why": "Five two-hidden-layer neural networks, averaged for each target."},
    {"model": "ExtraTrees", "weight": "20% of ensemble",
     "why": "300 randomized decision trees, averaged for each target."},
    {"model": "Isotonic calibration", "weight": "30- and 60-minute outputs",
     "why": "Maps future-spread scores to probabilities using out-of-fold calibration data."},
    {"model": "U-Net re-ranker", "weight": "30% of cell order",
     "why": "Mixes 30% U-Net ordering with 70% calibrated probabilities for 30- and 60-minute spread. The total probability is unchanged."},
    {"model": "Sensor tracker", "weight": "Unfamiliar-fire fallback",
     "why": "A cell-state tracker updates with sensor readings at each step. It answers the checkpoint when its map overlap with the saved ensemble falls below 0.48."},
    {"model": "Rule guard", "weight": "No weight",
     "why": "Zeros rock cells, clips probabilities to 0-1 and keeps burning no greater than affected, and 30-minute risk no greater than 60-minute risk."},
]


def _dataset(tables):
    data = []

    def add(label, value):
        data.append({"label": label, "value": str(value)})

    cp = tables.get("checkpoints")
    if cp is not None and {"scenario_id", "cutoff_step"} <= set(cp.columns):
        add("Scenarios", cp["scenario_id"].nunique())
        add("Checkpoints", len(cp[["scenario_id", "cutoff_step"]].drop_duplicates()))
    thermal = tables.get("thermal_packets")
    if thermal is not None and len(thermal):
        add("Thermal readings", len(thermal))
        if "source_id" in thermal:
            add("Sensor sources", thermal["source_id"].nunique())
    weather = tables.get("weather_packets")
    if weather is not None and len(weather):
        add("Weather observations", len(weather))
        if "station_id" in weather:
            add("Weather stations", weather["station_id"].nunique())
    resources = tables.get("resources")
    if resources is not None and len(resources):
        add("Crew resources", len(resources))
    terrain = tables.get("terrain")
    if terrain is not None and len(terrain) and "cell_id" in terrain:
        cells = int(terrain["cell_id"].nunique())
        side = int(math.isqrt(cells))
        add("Grid", f"{side} x {side} cells" if side * side == cells else f"{cells} cells")
    return data


def _used(info):
    models = {str(item.get("model")) for item in (info or []) if isinstance(item, dict)}
    parts = []
    if "trained_blend" in models:
        parts += ["Physics spread model (input features)", "LightGBM + MLP + ExtraTrees ensemble", "Isotonic calibration",
                  "U-Net re-ranker", "Rule guard"]
    if "sensor_tracker" in models:
        parts.append("Sensor tracker (unfamiliar fire)")
    if "physics_fallback" in models:
        parts.append("Physics spread model (checkpoint fallback)" if "trained_blend" in models or "sensor_tracker" in models
                     else "Physics spread model (fallback)")
    return " + ".join(parts)


def routing(info=None):
    return {
        "selection": "Fixed weighting: every dataset uses the same saved models. There is no dataset-adaptive model router.",
        "fallback": "The sensor tracker answers a checkpoint when the saved ensemble does not recognise the fire. If the ensemble cannot load or fails, the physics spread model produces all four outputs for that checkpoint.",
        "used": _used(info),
        "rows": routing_rows,
    }


def build(tables, audit, info=None):
    """Files read, input profile, and model weighting for one run. No scores are invented."""
    files = [{"file": item["file"], "role": ROLE_LABELS.get(item.get("table") or "", "Not used"),
              "method": item.get("method", ""), "reason": item.get("reason", "")}
             for item in (audit or {}).get("files", [])]
    return {
        "files": files,
        "files_note": "Recognition uses file names, sheet names and column signatures, not a learned classifier.",
        "dataset": _dataset(tables),
        "routing": routing(info),
    }
