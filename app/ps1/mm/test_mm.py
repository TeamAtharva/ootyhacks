"""Run: cd app/ps1 && PS1_DATA=<organizer data folder> python -m mm.test_mm. Checks detector on real + messy inputs, contract, router with and without M2."""
import json, os, tempfile
from pathlib import Path
import pandas as pd
from . import detector, contract, router
D = Path(os.environ.get("PS1_DATA") or Path(__file__).resolve().parents[3] / "data" / "ps1")
import clean; clean.DATA = D  # M1 reads its history table through clean.load
files = [D / "thermal_packets.csv", D / "weather_packets.csv", D / "core_reference" / "terrain.csv", D / "scenario_catalog.csv"]
L = detector.load_inputs(files); print(L["report"])
assert set(L["tables"]) == {"thermal", "weather", "terrain"}, L["report"]
# messy: renamed columns + json + image
tmp = Path(tempfile.mkdtemp()); t = pd.read_csv(files[0]).rename(columns={"cell_id": "Cell", "thermal_value": "value", "thermal_unit": "unit"})
(tmp / "x.json").write_text(t.head(50).to_json(orient="records")); import numpy as np; from PIL import Image
a = np.zeros((128, 128), np.uint8); a[40:60, 70:90] = 255; Image.fromarray(a).save(tmp / "p.png")
(tmp / "bad.png").write_bytes(b"x")
R = detector.load_inputs([tmp / "x.json", tmp / "p.png", tmp / "bad.png"]); print(R["report"])
assert R["report"][0]["kind"] == "thermal" and R["report"][1]["kind"] == "thermal" and R["report"][2]["kind"] == "unknown"
from mm.m5_image import image_to_grid; g = image_to_grid(tmp / "p.png"); assert g.shape == (64, 64) and g.max() == 1.0 and 0 < (g > .6).sum() < 4096
tb = L["tables"]; cat = pd.read_csv(files[3]).set_index("scenario_id"); scn = cat.index[cat.split == "blind"][0]; ign = cat.loc[scn, "initial_ignition_cell"]
cuts = sorted(tb["thermal"].query("scenario_id==@scn").available_step.unique()); c = 30
out, info = router.run(tb, scn, c, ign); print(info)
assert info["used"] == ["M2"], info
reg = json.loads(router.REG.read_text()); reg["models"][1]["status"] = "skip"; p = tmp / "r.json"; p.write_text(json.dumps(reg))
o2, i2 = router.run(tb, scn, c, ign, registry=p); print(i2["banner"]); assert i2["used"] == ["M1"] and "FALLBACK" in i2["banner"]
try: contract.validate(out.assign(burning_now=2.0)); raise SystemExit("contract failed to reject")
except ValueError as e: print("contract rejects:", e)
print("ALL OK")
