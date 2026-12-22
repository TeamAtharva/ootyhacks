"""Router + ensemble (doc boxes G-K, E). One job: read registry.json, run each active model whose inputs exist,
validate with contract, average survivors, clip. If every model fails, fall back to M1; if M1 fails, raise. Always returns a banner."""
import json
from pathlib import Path
import pandas as pd
from . import contract
from .plugins import PLUGINS

REG = Path(__file__).with_name("registry.json")


def run(tables: dict, scn: str, cutoff: int, ign_cell: str, registry=REG):
    reg = json.loads(Path(registry).read_text())
    ok, log = {}, []
    for m in reg["models"]:
        if m["status"] != "active" or m["plugin"] not in PLUGINS: log.append(f'{m["id"]}: {m["status"]} {m.get("reason","")}'.strip()); continue
        gap = [k for k in m["needs"] if k not in tables]
        if gap: log.append(f'{m["id"]}: missing inputs {gap}'); continue
        try: ok[m["id"]] = contract.validate(PLUGINS[m["plugin"]](tables, scn, cutoff, ign_cell)); log.append(f'{m["id"]}: ok')
        except Exception as e: log.append(f'{m["id"]}: FAILED {type(e).__name__}: {e}')
    if not ok: raise RuntimeError("no model produced valid output: " + " | ".join(log))
    wt = {m["id"]: float(m.get("weight", 1.0)) for m in reg["models"]}
    use = {k: v for k, v in ok.items() if wt.get(k, 1.0) > 0} or ok  # all weights zero/failed -> fallback models
    tot = sum(wt.get(k, 1.0) if wt.get(k, 1.0) > 0 else 1.0 for k in use)
    out = sum(d[contract.OUT_COLS] * (wt.get(k, 1.0) if wt.get(k, 1.0) > 0 else 1.0) for k, d in use.items()) / tot
    out.insert(0, "cell_id", next(iter(ok.values())).cell_id)
    fb = [m["id"] for m in reg["models"] if m.get("fallback")]
    banner = "FALLBACK: physics model only" if set(use) <= set(fb) else "full pool"
    return contract.validate(out), {"used": list(use), "banner": banner, "log": log}
