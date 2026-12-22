"""Detector + mapper (doc box B). One job: sniff an input file, say which table it is, rename columns to our schema.
Unknown / image inputs are reported, never silently guessed. Images go through m5_image (M5) and come back as thermal packets."""
from pathlib import Path
import json, pandas as pd

SIGNATURES = {  # kind -> required canonical columns
    "thermal": {"cell_id", "event_step", "available_step", "thermal_value", "thermal_unit"},
    "weather": {"station_id", "event_step", "available_step", "wind_speed", "speed_unit", "wind_from_deg"},
    "terrain": {"cell_id", "elevation", "elevation_unit", "fuel_density", "fuel_moisture", "land_cover"},
}
SYNONYMS = {  # alias (lowercase) -> canonical
    "cell": "cell_id", "cellid": "cell_id", "step": "event_step", "t": "event_step", "avail_step": "available_step",
    "available_at": "available_step", "value": "thermal_value", "temp_norm": "thermal_value", "unit": "thermal_unit",
    "wind_speed_ms": "wind_speed", "ws": "wind_speed", "wind_dir": "wind_from_deg", "wdir": "wind_from_deg",
    "station": "station_id", "elev": "elevation", "elev_unit": "elevation_unit", "fuel": "fuel_density",
    "moisture": "fuel_moisture", "landcover": "land_cover", "lc": "land_cover",
}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _read(p: Path) -> pd.DataFrame:
    s = p.suffix.lower()
    if s == ".csv": return pd.read_csv(p)
    if s == ".parquet": return pd.read_parquet(p)
    if s in (".json", ".jsonl"):
        txt = p.read_text(encoding="utf-8")
        return pd.read_json(p, lines=True) if s == ".jsonl" else pd.json_normalize(json.loads(txt))
    raise ValueError(f"unsupported extension {s}")


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={c: SYNONYMS.get(c.strip().lower(), c.strip().lower()) for c in df.columns})


def detect(path) -> dict:
    """Return {path, kind, df|None, note}. kind in thermal/weather/terrain/image/unknown."""
    p = Path(path)
    if p.suffix.lower() in IMAGE_EXT:
        try:
            from .m5_image import image_to_grid, grid_to_packets
            g = image_to_grid(p)
            return {"path": str(p), "kind": "thermal", "df": grid_to_packets(g, step=0), "note": "image via M5 (brighter=hotter, step=0 TODO confirm)"}
        except Exception as e: return {"path": str(p), "kind": "unknown", "df": None, "note": f"image unreadable: {e}"}
    try: df = map_columns(_read(p))
    except Exception as e: return {"path": str(p), "kind": "unknown", "df": None, "note": f"unreadable: {e}"}
    best, miss = None, None
    for k, req in SIGNATURES.items():
        m = req - set(df.columns)
        if not m: best = k; break
        if miss is None or len(m) < len(miss[1]): miss = (k, m)
    if best: return {"path": str(p), "kind": best, "df": df, "note": "ok"}
    return {"path": str(p), "kind": "unknown", "df": None, "note": f"closest {miss[0]}, missing {sorted(miss[1])}"}


def load_inputs(paths) -> dict:
    """Detect many files -> {kind: concatenated df}, plus report list. Missing kinds are simply absent (router decides fallback)."""
    rep, tabs = [], {}
    for p in paths:
        r = detect(p); rep.append({k: r[k] for k in ("path", "kind", "note")})
        if r["df"] is not None: tabs.setdefault(r["kind"], []).append(r["df"])
    return {"tables": {k: pd.concat(v, ignore_index=True) for k, v in tabs.items()}, "report": rep}
