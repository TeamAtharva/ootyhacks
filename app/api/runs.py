"""Bounded uploads and background replay runs for the local PS1 API.

Each upload gets its own new folder under PS1_RUNS_DIR (default: a `ps1-runs` folder in the system temp
directory). The replay runs as a child process (argument list, never a shell) in a small worker pool; the
request returns at once with a run_id and the caller polls the status endpoint. Nothing here dispatches
crews or performs any real-world action.
"""
import base64
import binascii
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import time

import pandas as pd
from fastapi import HTTPException

from app.ps1.safe_parquet import read_parquet

ROOT = Path(__file__).resolve().parents[2]
REPLAY = ROOT / "app" / "ps1" / "replay.py"
BUILD_MAP = ROOT / "app" / "ui" / "build_map.py"

ALLOWED_EXTENSIONS = {".csv", ".tsv", ".txt", ".json", ".jsonl", ".parquet", ".xlsx", ".zip",
                      ".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024
MAX_FILES = 200
MAX_CONCURRENT_RUNS = 2
ERROR_TAIL_CHARS = 2000
REQUIRED_OUTPUTS = ("forecasts.csv", "crew_plan.csv", "top_risk.csv", "run_info.json", "map.html")


class RunFailed(RuntimeError):
    """A child command failed; `tail` holds the last lines of its output."""

    def __init__(self, message, tail=""):
        super().__init__(message)
        self.tail = tail or message


def _safe_name(name) -> str:
    if not isinstance(name, str) or not name.strip():
        raise HTTPException(400, "Every uploaded file needs a filename.")
    if len(name) > 255:
        raise HTTPException(400, "Filename is too long (maximum 255 characters).")
    if any(ord(ch) < 32 for ch in name):
        raise HTTPException(400, "Filename contains control characters.")
    if "/" in name or "\\" in name or ":" in name or ".." in name:
        raise HTTPException(400, f"Filename '{name}' must be a plain basename without path separators or '..'.")
    if name in (".", "..") or Path(name).is_absolute() or Path(name).name != name:
        raise HTTPException(400, f"Filename '{name}' must be a plain basename, not a path.")
    return name


def validate_files(files) -> list[tuple[str, bytes]]:
    """Check count, names, extensions and sizes before anything is written to disk."""
    if not files:
        raise HTTPException(400, "No files uploaded. Add at least one .csv, .tsv, .txt, .json, .jsonl, .parquet, .xlsx, .pdf, .png, .jpg, .jpeg, .bmp, .tif, .tiff or .zip file.")
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"Too many files: {len(files)} uploaded, the maximum is {MAX_FILES}.")
    seen, total = set(), 0
    for name, data in files:
        safe = _safe_name(name)
        if safe in seen:
            raise HTTPException(400, f"Duplicate filename: '{safe}'.")
        seen.add(safe)
        ext = Path(safe).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(415, f"Unsupported file type for '{safe}'. Accepted formats: "
                                     ".csv, .tsv, .txt, .json, .jsonl, .parquet, .xlsx, .pdf, .png, .jpg, .jpeg, .bmp, .tif, .tiff, .zip.")
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, f"'{safe}' is {len(data)} bytes; the per-file limit is "
                                     f"{MAX_FILE_BYTES} bytes (50 MB).")
        total += len(data)
        if total > MAX_TOTAL_BYTES:
            raise HTTPException(413, f"Uploads total more than {MAX_TOTAL_BYTES} bytes (100 MB).")
    return files


def _parse_multipart(body: bytes, content_type: str) -> list[tuple[str, bytes]]:
    m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.I)
    if not m:
        raise HTTPException(400, "Multipart upload is missing its boundary.")
    delimiter = b"--" + (m.group(1) or m.group(2)).encode("latin-1")
    files = []
    for chunk in body.split(delimiter)[1:]:
        if chunk.startswith(b"--"):
            break
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        elif chunk.startswith(b"\n"):
            chunk = chunk[1:]
        head, sep, data = chunk.partition(b"\r\n\r\n")
        if not sep:
            head, sep, data = chunk.partition(b"\n\n")
            if not sep:
                continue
        if data.endswith(b"\r\n"):
            data = data[:-2]
        elif data.endswith(b"\n"):
            data = data[:-1]
        headers = head.decode("latin-1", "replace")
        disposition = next((line for line in headers.splitlines()
                            if line.lower().startswith("content-disposition:")), "")
        fm = re.search(r'filename="([^"]*)"', disposition) or re.search(r"filename=([^;\s]+)", disposition)
        if not fm:
            continue
        files.append((fm.group(1), data))
    return files


def parse_upload(content_type: str, body: bytes) -> list[tuple[str, bytes]]:
    """Decode a multipart/form-data or JSON upload body into (filename, bytes) pairs."""
    ctype = (content_type or "").lower()
    if len(body) > 80 * 1024 * 1024:
        raise HTTPException(413, "Upload request is too large (uploads total at most 50 MB).")
    if ctype.startswith("multipart/form-data"):
        files = _parse_multipart(body, content_type)
    elif ctype.startswith("application/json"):
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as e:
            raise HTTPException(400, f"Invalid JSON upload body ({type(e).__name__}).") from e
        if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
            raise HTTPException(400, 'JSON upload body must be {"files": [{"name": ..., "content_b64": ...}]}.')
        files = []
        for item in payload["files"]:
            if not isinstance(item, dict) or "name" not in item or "content_b64" not in item:
                raise HTTPException(400, 'Every file needs "name" and "content_b64".')
            if not isinstance(item["content_b64"], str):
                raise HTTPException(400, f'"content_b64" for {item.get("name")!r} must be a base64 string.')
            try:
                raw = base64.b64decode(item["content_b64"], validate=True)
            except (binascii.Error, ValueError) as e:
                raise HTTPException(400, f"Invalid base64 content for {item.get('name')!r}.") from e
            files.append((item["name"], raw))
    else:
        raise HTTPException(415, "Send files as multipart/form-data (field 'files') or application/json.")
    return validate_files(files)


def count_checkpoints(input_dir: Path):
    """Best-effort checkpoint count, for the progress message only. None when it cannot be known early."""
    for suffix in (".csv", ".json", ".jsonl", ".parquet"):
        path = input_dir / f"checkpoints{suffix}"
        if not path.is_file():
            continue
        try:
            if suffix == ".csv":
                t = pd.read_csv(path, usecols=["scenario_id", "cutoff_step"], dtype={"scenario_id": str})
            elif suffix == ".parquet":
                t = read_parquet(path, columns=["scenario_id", "cutoff_step"])
            elif suffix == ".jsonl":
                t = pd.read_json(path, lines=True)[["scenario_id", "cutoff_step"]]
            else:
                t = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))[["scenario_id", "cutoff_step"]]
            return int(len(t.drop_duplicates()))
        except Exception:
            return None
    return None


def collect_warnings(info) -> list[str]:
    out = []
    for item in info:
        if not isinstance(item, dict):
            continue
        for warning in item.get("warnings") or []:
            warning = str(warning)
            if warning not in out:
                out.append(warning)
    return out


def _seconds(value):
    """Replay seconds for one checkpoint from run_info.json, or None when it was not recorded."""
    try:
        return round(float(value), 2)
    except (TypeError, ValueError):
        return None


def _short_reason(reason):
    return (str(reason) if reason else "").split(":")[0] or None


def replay_runner(data_dir, out_dir, progress):
    """Run app/ps1/replay.py as a child process; argv list only, never a shell."""
    command = [sys.executable, str(REPLAY), "--data", str(data_dir), "--out", str(out_dir)]
    tail = deque(maxlen=60)
    proc = subprocess.Popen(command, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    done = 0
    for line in proc.stdout:
        tail.append(line.rstrip())
        if re.search(r" step \d+: (trained_blend|sensor_tracker|physics_fallback),", line):
            done += 1
            progress(done)
    code = proc.wait()
    if code != 0:
        text = "\n".join(tail) or f"replay.py exited with code {code}"
        if "Traceback (most recent call last):" in text:
            print(text, file=sys.stderr)  # the full dump stays in the server window
            text = text.rsplit("\n  File ", 1)[-1]
            text = re.sub(r"(?s)^.*?\n(?=\S)", "", text)  # keep the error, drop the code lines
        raise RunFailed(text[-ERROR_TAIL_CHARS:], text[-ERROR_TAIL_CHARS:])


def build_map_runner(data_dir, out_dir, map_path):
    """Build the single-file offline map for a finished run."""
    command = [sys.executable, str(BUILD_MAP), "--run", str(out_dir), "--html", str(map_path),
               "--data", str(data_dir), "--uploaded"]
    done = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if done.returncode != 0:
        text = ((done.stderr or "") + (done.stdout or "")).strip() or f"build_map.py exited with code {done.returncode}"
        raise RunFailed(text[-ERROR_TAIL_CHARS:], text[-ERROR_TAIL_CHARS:])


class RunManager:
    """In-memory run records plus on-disk folders under one base directory."""

    def __init__(self, base_dir=None, runner=None, builder=None, max_concurrent=None):
        self.base_dir = Path(base_dir or os.environ.get("PS1_RUNS_DIR")
                             or Path(tempfile.gettempdir()) / "ps1-runs")
        self.runner = runner or replay_runner
        self.builder = builder or build_map_runner
        self.max_concurrent = int(max_concurrent or os.environ.get("PS1_MAX_CONCURRENT_RUNS")
                                  or MAX_CONCURRENT_RUNS)
        self._lock = threading.RLock()
        self._runs = {}
        self._executor = ThreadPoolExecutor(max_workers=max(1, self.max_concurrent),
                                            thread_name_prefix="ps1-run")

    def start(self, files: list[tuple[str, bytes]]) -> dict:
        with self._lock:
            active = sum(1 for r in self._runs.values() if r["state"] in ("queued", "running"))
            if active >= self.max_concurrent:
                raise HTTPException(429, f"Too many runs in progress ({active} of {self.max_concurrent}). "
                                         "Wait for one to finish before starting another.")
            run_id = uuid.uuid4().hex
            run_dir = self.base_dir / run_id
            record = {
                "run_id": run_id, "state": "queued", "run_dir": run_dir,
                "input_dir": run_dir / "input", "out_dir": run_dir / "out",
                "map_path": run_dir / "out" / "map.html",
                "done": 0, "total": None, "warnings": [], "error": None, "created": time(),
                "phase": "queued", "started": None, "finished": None,
            }
            self._runs[run_id] = record
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            record["input_dir"].mkdir()
            for name, data in files:
                target = record["input_dir"] / name
                if target.resolve().parent != record["input_dir"].resolve():
                    raise ValueError("upload target escaped the run input folder")
                target.write_bytes(data)
            record["total"] = count_checkpoints(record["input_dir"])
        except Exception as e:
            shutil.rmtree(run_dir, ignore_errors=True)
            with self._lock:
                self._runs.pop(run_id, None)
            raise HTTPException(500, f"Could not store the uploaded files ({type(e).__name__}).") from e
        self._executor.submit(self._worker, run_id)
        return self.status(run_id)

    def _worker(self, run_id):
        with self._lock:
            record = self._runs[run_id]
            record["state"] = "running"
            record["phase"], record["started"] = "replay", time()
            input_dir, out_dir, map_path = record["input_dir"], record["out_dir"], record["map_path"]

        def progress(done):
            with self._lock:
                current = self._runs.get(run_id)
                if current is not None:
                    current["done"] = max(int(done), current["done"])

        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            self.runner(input_dir, out_dir, progress)
            missing = [name for name in ("forecasts.csv", "crew_plan.csv", "run_info.json")
                       if not (out_dir / name).is_file()]
            if missing:
                raise RunFailed("replay finished without writing " + ", ".join(missing))
            with self._lock:
                self._runs[run_id]["phase"] = "map"
            self.builder(input_dir, out_dir, map_path)
            info = json.loads((out_dir / "run_info.json").read_text(encoding="utf-8"))
            if not isinstance(info, list) or not all(isinstance(i, dict) for i in info):
                raise ValueError("run_info.json is not a list of checkpoint records")
            with self._lock:
                record = self._runs[run_id]
                record["state"], record["phase"], record["finished"] = "succeeded", "done", time()
                record["done"] = record["total"] = len(info)
                record["warnings"] = collect_warnings(info)
        except Exception as e:
            tail = getattr(e, "tail", None)
            text = tail or f"{type(e).__name__}: {e}"
            shutil.rmtree(record["run_dir"], ignore_errors=True)  # clean up a failed run
            with self._lock:
                current = self._runs.get(run_id)
                if current is not None:
                    current["state"], current["phase"], current["finished"] = "failed", "failed", time()
                    current["error"] = str(text)[-ERROR_TAIL_CHARS:]
                    current["warnings"] = []
                    current["cleaned_up"] = not current["run_dir"].exists()

    def _record(self, run_id: str) -> dict:
        with self._lock:
            record = self._runs.get(run_id)
            if record is None:
                raise HTTPException(404, f"Unknown run_id: {run_id}")
            return dict(record)

    def _warnings_from_disk(self, record) -> list[str]:
        info_path = record["out_dir"] / "run_info.json"
        if record["state"] != "succeeded" or not info_path.is_file():
            return list(record.get("warnings") or [])
        try:
            return collect_warnings(json.loads(info_path.read_text(encoding="utf-8")))
        except Exception:
            return list(record.get("warnings") or [])

    def status(self, run_id: str) -> dict:
        r = self._record(run_id)
        state = r["state"]
        outputs = {}
        if state == "succeeded":
            for key, path in (("run_dir", r["run_dir"]), ("input_dir", r["input_dir"]),
                              ("forecasts", r["out_dir"] / "forecasts.csv"),
                              ("crew_plan", r["out_dir"] / "crew_plan.csv"),
                              ("top_risk", r["out_dir"] / "top_risk.csv"),
                              ("run_info", r["out_dir"] / "run_info.json"),
                              ("map", r["map_path"])):
                outputs[key] = str(path) if path.exists() else None
        end = r.get("finished") or time()
        return {
            "run_id": run_id,
            "state": state,
            "phase": r.get("phase", state),
            "progress": {"done": r["done"], "total": r["total"]},
            "created_at": r["created"],
            "started_at": r.get("started"),
            "finished_at": r.get("finished"),
            "elapsed_seconds": round(max(0.0, end - r["created"]), 1),
            "warnings": self._warnings_from_disk(r),
            "error": r["error"] if state == "failed" else None,
            "outputs": outputs,
            "map_url": f"/v1/runs/{run_id}/map" if state == "succeeded" else None,
            "results_url": f"/v1/runs/{run_id}/results" if state == "succeeded" else None,
            "status_url": f"/v1/runs/{run_id}",
            "advisory_only": True,
            "needs_human_confirmation": True,
        }

    def map_file(self, run_id: str) -> Path:
        r = self._record(run_id)
        if r["state"] in ("queued", "running"):
            raise HTTPException(409, f"Run {run_id} is {r['state']}; the map is not ready yet.")
        if r["state"] == "failed":
            raise HTTPException(409, f"Run {run_id} failed; no map was built.")
        path = r["map_path"]
        if not path.is_file():
            raise HTTPException(503, f"Run {run_id} has no map.html (the output folder is incomplete).")
        return path

    def results(self, run_id: str) -> dict:
        r = self._record(run_id)
        state = r["state"]
        if state in ("queued", "running"):
            raise HTTPException(409, f"Run {run_id} is {state}; results are not ready yet.")
        if state == "failed":
            detail = f"Run {run_id} failed: {r['error']}" if r["error"] else f"Run {run_id} failed."
            raise HTTPException(409, detail)
        out_dir = r["out_dir"]
        missing = [name for name in REQUIRED_OUTPUTS if not (out_dir / name).is_file()]
        if missing:
            raise HTTPException(503, f"Run {run_id} is missing output files: {', '.join(missing)}.")
        try:
            info = json.loads((out_dir / "run_info.json").read_text(encoding="utf-8"))
            if not isinstance(info, list) or not all(isinstance(i, dict) for i in info):
                raise ValueError("run_info.json is not a list of checkpoint records")
            top = pd.read_csv(out_dir / "top_risk.csv",
                              dtype={"scenario_id": str, "cell_id": str, "assigned_unit": str, "model": str})
            top["assigned_unit"] = top["assigned_unit"].fillna("")
            plan = pd.read_csv(out_dir / "crew_plan.csv",
                               dtype={"scenario_id": str, "unit_id": str, "from_cell": str,
                                      "target_cell": str, "treated_cells": str, "model": str})
            top_rows = []
            for row in top.sort_values(["scenario_id", "cutoff_step", "rank"]).to_dict("records"):
                top_rows.append({
                    "scenario_id": str(row["scenario_id"]), "cutoff_step": int(row["cutoff_step"]),
                    "rank": int(row["rank"]), "cell_id": str(row["cell_id"]),
                    "row": int(row["row"]), "col": int(row["col"]),
                    "burning_now": float(row["burning_now"]), "affected_now": float(row["affected_now"]),
                    "new_affected_3": float(row["new_affected_3"]),
                    "new_affected_6": float(row["new_affected_6"]),
                    "model": str(row["model"]), "assigned_unit": str(row["assigned_unit"]),
                })
            plan_rows = []
            for row in plan.to_dict("records"):
                plan_rows.append({
                    "scenario_id": str(row["scenario_id"]), "cutoff_step": int(row["cutoff_step"]),
                    "unit_id": str(row["unit_id"]), "from_cell": str(row["from_cell"]),
                    "target_cell": str(row["target_cell"]),
                    "depart_min": float(row["depart_min"]), "arrive_min": float(row["arrive_min"]),
                    "expected_cells": float(row["expected_cells"]),
                    "treated_cells": str(row["treated_cells"]).split(),
                    "model": str(row["model"]),
                })
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(500, f"Run {run_id} outputs cannot be read ({type(e).__name__})") from e

        models = []
        for item in info:
            model = item.get("model")
            if model and str(model) not in models:
                models.append(str(model))
        warnings = collect_warnings(info)
        checkpoints = [{
            "scenario_id": str(item.get("scenario_id")),
            "cutoff_step": int(item.get("cutoff_step")),
            "model": str(item.get("model")),
            "fallback_reason": _short_reason(item.get("fallback_reason")),
            "units_sent": item.get("units_sent"),
            "elapsed_seconds": _seconds(item.get("elapsed_seconds")),
            "warnings": [str(w) for w in (item.get("warnings") or [])],
        } for item in info]
        outputs = {
            "forecasts": str(out_dir / "forecasts.csv"),
            "crew_plan": str(out_dir / "crew_plan.csv"),
            "top_risk": str(out_dir / "top_risk.csv"),
            "run_info": str(out_dir / "run_info.json"),
            "map": str(r["map_path"]),
        }
        processing = None
        analysis_path = out_dir / "analysis.json"
        if analysis_path.is_file():
            try:
                processing = json.loads(analysis_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                processing = None
        return {
            "run_id": run_id,
            "state": "succeeded",
            "advisory_only": True,
            "needs_human_confirmation": True,
            "model": models[0] if len(models) == 1 else ("mixed" if models else "unknown"),
            "models": models,
            "fallback_used": any(m != "trained_blend" for m in models),
            "warnings": warnings,
            "analysis": processing,
            "map_path": str(r["map_path"]),
            "map_url": f"/v1/runs/{run_id}/map",
            "results_url": f"/v1/runs/{run_id}/results",
            "outputs": outputs,
            "top_risk": top_rows,
            "crew_plan": plan_rows,
            "checkpoints": checkpoints,
        }
