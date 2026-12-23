"""Read-only, offline API over a finished PS1 replay run. Issue #22.

    python app/ps1/replay.py --data data/ps1 --out out
    uvicorn app.api.main:app        (docs at http://127.0.0.1:8000/docs, that page needs the internet)

Results are read from the folder in PS1_RUN_DIR, default `out`. The API serves the files replay.py wrote and
never runs a model or reads truth. There is no endpoint that dispatches crews: every crew plan is advice for
a person to accept or reject.
"""
import json
import os
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"
FILES = ("forecasts.csv", "crew_plan.csv", "run_info.json")


class Provenance(BaseModel):
    schema_version: str = SCHEMA_VERSION
    scenario_id: str
    cutoff_step: int
    model: str = Field(description="The model that really ran: trained_blend or physics_fallback")
    fallback_reason: str | None = None


class StateCell(BaseModel):
    cell_id: str
    burning_now: float = Field(ge=0, le=1)
    affected_now: float = Field(ge=0, le=1)


class ForecastCell(BaseModel):
    cell_id: str
    new_affected_3: float = Field(ge=0, le=1, description="Chance of being newly affected within 30 minutes")
    new_affected_6: float = Field(ge=0, le=1, description="Chance of being newly affected within 60 minutes")


class Dispatch(BaseModel):
    unit_id: str
    from_cell: str
    target_cell: str
    depart_min: float
    arrive_min: float
    expected_cells: float
    treated_cells: list[str]


class StateResponse(BaseModel):
    provenance: Provenance
    cells: list[StateCell]


class ForecastResponse(BaseModel):
    provenance: Provenance
    cells: list[ForecastCell]


class CrewPlanResponse(BaseModel):
    provenance: Provenance
    advisory_only: Literal[True] = True
    needs_human_confirmation: Literal[True] = True
    dispatches: list[Dispatch]


class Stage(BaseModel):
    name: str
    available: bool
    note: str


def create_app(run_dir=None) -> FastAPI:
    app = FastAPI(title="The Blackout: replay results", version=SCHEMA_VERSION, description=__doc__)
    folder = Path(run_dir or os.environ.get("PS1_RUN_DIR", "out"))
    cache = {}

    def results():
        """Loaded on first use, so the service starts (and explains itself) before a replay exists."""
        if not cache:
            missing = [f for f in FILES if not (folder / f).is_file()]
            if missing:
                raise HTTPException(503, f"No replay results: {', '.join(missing)} missing. Run app/ps1/replay.py, "
                                         "then set PS1_RUN_DIR to its --out folder.")
            try:
                text = {c: str for c in ("scenario_id", "unit_id", "cell_id", "from_cell", "target_cell", "treated_cells")}
                loaded = dict(forecasts=pd.read_csv(folder / FILES[0], dtype=text),
                              plan=pd.read_csv(folder / FILES[1], dtype=text),
                              info={(i["scenario_id"], i["cutoff_step"]): i
                                    for i in json.loads((folder / FILES[2]).read_text(encoding="utf-8"))})
            except (ValueError, KeyError, TypeError) as e:
                raise HTTPException(500, f"Replay results cannot be read ({type(e).__name__})") from e
            cache.update(loaded)
        return cache

    def checkpoint(scenario_id, cutoff_step):
        r = results()
        info = r["info"].get((scenario_id, cutoff_step))
        if info is None:
            steps = sorted(c for s, c in r["info"] if s == scenario_id)
            raise HTTPException(404, f"No step {cutoff_step} in {scenario_id}. Steps: {steps}" if steps else
                                f"Unknown scenario. Scenarios: {sorted({s for s, _ in r['info']})}")
        return r, Provenance(**{k: info.get(k) for k in ("scenario_id", "cutoff_step", "model")},
                             # the first part only: the full message can hold local file paths
                             fallback_reason=(info.get("fallback_reason") or "").split(":")[0] or None)

    def cells(scenario_id, cutoff_step, columns):
        r, source = checkpoint(scenario_id, cutoff_step)
        f = r["forecasts"]
        f = f[(f.scenario_id == scenario_id) & (f.cutoff_step == cutoff_step)]
        return source, f[["cell_id", *columns]].to_dict("records")

    @app.get("/v1/stages", response_model=list[Stage])
    def stages():
        ready = all((folder / f).is_file() for f in FILES)
        note = "from the replay run" if ready else "run app/ps1/replay.py first"
        return [Stage(name=n, available=ready, note=note) for n in ("state", "forecast", "crew-plan")] + [
            Stage(name="trust", available=False, note="not served: Mission 01 trust layer (#21) is not integrated into this PS1 API")]

    @app.get("/v1/checkpoints", response_model=list[Provenance])
    def checkpoints():
        return [checkpoint(s, c)[1] for s, c in sorted(results()["info"])]

    @app.get("/v1/state/{scenario_id}/{cutoff_step}", response_model=StateResponse)
    def state(scenario_id: str, cutoff_step: int):
        source, rows = cells(scenario_id, cutoff_step, ["burning_now", "affected_now"])
        return {"provenance": source, "cells": rows}

    @app.get("/v1/forecast/{scenario_id}/{cutoff_step}", response_model=ForecastResponse)
    def forecast(scenario_id: str, cutoff_step: int):
        source, rows = cells(scenario_id, cutoff_step, ["new_affected_3", "new_affected_6"])
        return {"provenance": source, "cells": rows}

    @app.get("/v1/crew-plan/{scenario_id}/{cutoff_step}", response_model=CrewPlanResponse)
    def crew_plan(scenario_id: str, cutoff_step: int):
        r, source = checkpoint(scenario_id, cutoff_step)
        p = r["plan"]
        p = p[(p.scenario_id == scenario_id) & (p.cutoff_step == cutoff_step)]
        return {"provenance": source,
                "dispatches": [{**d, "treated_cells": str(d["treated_cells"]).split()} for d in p.to_dict("records")]}

    return app


app = create_app()
