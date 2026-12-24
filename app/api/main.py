"""Offline API over PS1 replay runs: read-only results plus a bounded upload/run interface. Issues #17, #22.

    python app/ps1/replay.py --data data/ps1 --out out
    uvicorn app.api.main:app        (docs at http://127.0.0.1:8000/docs, that page needs the internet)

Default-run results are read from the folder in PS1_RUN_DIR, default `out`. The upload endpoint accepts
organizer files, stores them under PS1_RUNS_DIR (default: a temp folder), runs replay.py in the background in a
child process without a shell, builds the offline map, and reports status/results per run_id. There is no
endpoint that dispatches crews: every crew plan is advice for a person to accept or reject.
"""
import json
import os
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field

from app.api.runs import RunManager, parse_upload
from app.ps1 import analysis as pipeline
from app.ui import evidence
from app.vision.upload import router as satellite_router

SCHEMA_VERSION = "1.0"
FILES = ("forecasts.csv", "crew_plan.csv", "run_info.json")
TOP_RISK = "top_risk.csv"
MAP_TEMPLATE = Path(__file__).resolve().parents[1] / "ui" / "map.html"
ONE_PAGE = 'id="runanalysis"'  # require the current dashboard template, not an earlier layout
NO_STORE = {"Cache-Control": "no-store"}  # a browser must never show an old page or status as current


class Provenance(BaseModel):
    schema_version: str = SCHEMA_VERSION
    scenario_id: str
    cutoff_step: int
    model: str = Field(description="The model that really ran: trained_blend, sensor_tracker or physics_fallback")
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


class TopRiskCell(BaseModel):
    rank: int
    cell_id: str
    row: int
    col: int
    burning_now: float = Field(ge=0, le=1)
    affected_now: float = Field(ge=0, le=1)
    new_affected_3: float = Field(ge=0, le=1, description="Chance of being newly affected within 30 minutes")
    new_affected_6: float = Field(ge=0, le=1, description="Chance of being newly affected within 60 minutes")
    assigned_unit: str


class TopRiskResponse(BaseModel):
    provenance: Provenance
    advisory_only: Literal[True] = True
    needs_human_confirmation: Literal[True] = True
    cells: list[TopRiskCell]


class Stage(BaseModel):
    name: str
    available: bool
    note: str


def create_app(run_dir=None, runs_dir=None, runner=None, builder=None, max_concurrent=None) -> FastAPI:
    app = FastAPI(title="The Blackout: replay results", version=SCHEMA_VERSION, description=__doc__)
    folder = Path(run_dir or os.environ.get("PS1_RUN_DIR", "out"))
    cache = {}
    runs = RunManager(base_dir=runs_dir, runner=runner, builder=builder, max_concurrent=max_concurrent)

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
                                    for i in json.loads((folder / FILES[2]).read_text(encoding="utf-8"))},
                              top_risk=None)
                if (folder / TOP_RISK).is_file():
                    top = pd.read_csv(folder / TOP_RISK, dtype={"scenario_id": str, "cell_id": str,
                                                                 "assigned_unit": str, "model": str})
                    top["assigned_unit"] = top["assigned_unit"].fillna("")
                    loaded["top_risk"] = top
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
        has_top = (folder / TOP_RISK).is_file()
        top_note = ("from the replay run" if has_top else
                    f"{TOP_RISK} missing: re-run app/ps1/replay.py" if ready else "run app/ps1/replay.py first")
        return [Stage(name=n, available=ready, note=note) for n in ("state", "forecast", "crew-plan")] + [
            Stage(name="top-risk", available=ready and has_top, note=top_note),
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

    @app.get("/v1/top-risk/{scenario_id}/{cutoff_step}", response_model=TopRiskResponse)
    def top_risk(scenario_id: str, cutoff_step: int):
        r, source = checkpoint(scenario_id, cutoff_step)
        if r.get("top_risk") is None:
            raise HTTPException(503, f"{TOP_RISK} is missing from this older replay run. "
                                     "Re-run app/ps1/replay.py to write it.")
        t = r["top_risk"]
        t = t[(t.scenario_id == scenario_id) & (t.cutoff_step == cutoff_step)]
        if t.empty:
            raise HTTPException(500, f"{TOP_RISK} has no rows for {scenario_id} step {cutoff_step}. "
                                     "Re-run app/ps1/replay.py.")
        t = t.sort_values("rank")
        t = t[["rank", "cell_id", "row", "col", "burning_now", "affected_now",
               "new_affected_3", "new_affected_6", "assigned_unit"]].copy()
        t[["rank", "row", "col"]] = t[["rank", "row", "col"]].astype(int)
        return {"provenance": source, "cells": t.to_dict("records")}

    @app.get("/", response_class=HTMLResponse)
    def one_page(run: str | None = None):
        """Fire map and technical reference. `?run=` opens a finished upload."""
        if run is not None:
            try:
                return FileResponse(runs.map_file(run), media_type="text/html", headers=NO_STORE)
            except HTTPException:  # an old link, or a run that is not finished: the page itself still opens
                return RedirectResponse("/", headers=NO_STORE)
        page = folder / "map.html"
        if page.is_file():
            text = page.read_text(encoding="utf-8")
            if ONE_PAGE in text:
                return HTMLResponse(text, headers=NO_STORE)
        page = MAP_TEMPLATE.read_text(encoding="utf-8").replace("/*EVIDENCE*/null", evidence.as_script_json())
        page = page.replace("/*ROUTING*/null", json.dumps(pipeline.routing(), separators=(",", ":")).replace("<", "\\u003c"))
        # The saved CAL01 checkpoints support a forecast-only example when there is no local replay.
        example = evidence.OUTPUTS / "cal01_left_out.json"
        if example.is_file():
            page = page.replace("/*EXAMPLE*/null", example.read_text(encoding="utf-8").replace("<", "\\u003c"))
        return HTMLResponse(page, headers=NO_STORE)

    @app.get("/mission", include_in_schema=False)
    def old_fire_link():
        return RedirectResponse("/", headers=NO_STORE)

    @app.get("/photo", include_in_schema=False)
    def photo_page():
        return FileResponse(Path(__file__).resolve().parents[1] / "ui" / "photo.html", headers=NO_STORE)

    @app.get("/satellite", include_in_schema=False)
    def old_satellite_link():
        return RedirectResponse("/#satellite", headers=NO_STORE)

    @app.post("/v1/runs", status_code=202)
    async def start_run(request: Request, response: Response):
        body = await request.body()
        files = parse_upload(request.headers.get("content-type", ""), body)
        response.headers.update(NO_STORE)
        return runs.start(files)

    @app.get("/v1/runs/{run_id}")
    def run_status(run_id: str, response: Response):
        """Polled once per second by the page at `/`: state, phase, progress, elapsed time, warnings, error tail."""
        response.headers.update(NO_STORE)
        return runs.status(run_id)

    @app.get("/v1/runs/{run_id}/results")
    def run_results(run_id: str, response: Response):
        response.headers.update(NO_STORE)
        return runs.results(run_id)

    @app.get("/v1/runs/{run_id}/map")
    def run_map(run_id: str):
        return FileResponse(runs.map_file(run_id), media_type="text/html", headers=NO_STORE)

    app.include_router(satellite_router)  # separate next-day satellite evidence, never part of a PS1 run
    return app


app = create_app()
