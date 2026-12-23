"""Documented per-cell satellite evidence contract (issue #18).

Schema ``vision-evidence-v1`` describes vegetation/fuel context derived from
optical imagery. It never calls PS1 models, never assigns PS1 cell IDs and is
never fire-state truth. Records carry separate acquisition and availability
timestamps, provenance and per-cell uncertainty flags.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

SCHEMA_VERSION = "vision-evidence-v1"
DISCLAIMER = (
    "External satellite vegetation/fuel context only; not fire detection, "
    "cannot support PS1 100 m / 10-minute fire state, and not PS1 CAL01 evidence."
)
REQUIRED_TOP_LEVEL = (
    "schema_version", "evidence_type", "dataset", "external_dataset_only",
    "not_ps1_data", "acquisition_time", "available_time", "cutoff",
    "provenance", "grid", "uncertainty", "cells", "disclaimer",
)
REQUIRED_CELL_FIELDS = ("cell_id", "row", "col", "ndvi", "evi", "valid", "flags")


class FutureImageryError(ValueError):
    """Raised when imagery would become available after the requested cutoff."""


def parse_time(value) -> datetime:
    """Parse an ISO-8601 timestamp (accepts trailing Z) into aware UTC."""
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def iso_time(value) -> str:
    return parse_time(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_available_by_cutoff(available_time, cutoff):
    """Raise FutureImageryError if available_time is after cutoff (cutoff None skips)."""
    if cutoff is None:
        return
    if parse_time(available_time) > parse_time(cutoff):
        raise FutureImageryError(
            f"imagery available at {iso_time(available_time)} is after cutoff {iso_time(cutoff)}"
        )


def build_vegetation_evidence(
    ndvi,
    evi,
    *,
    acquisition_time,
    available_time,
    cutoff,
    provenance,
    grid,
    dataset="MODIS MOD13Q1 v061 (Terra NDVI/EVI)",
    global_flags=(),
):
    """Build a ``vision-evidence-v1`` per-cell vegetation/fuel record.

    ndvi/evi are float arrays on the target grid with NaN for missing pixels.
    Each cell gets its own uncertainty flags; there is no calibrated probability
    attached to vegetation indices.
    """
    ndvi = np.asarray(ndvi, dtype=np.float32)
    evi = np.asarray(evi, dtype=np.float32)
    if ndvi.shape != evi.shape or ndvi.ndim != 2:
        raise ValueError(f"NDVI/EVI must be matching 2D arrays, got {ndvi.shape} and {evi.shape}")
    if tuple(ndvi.shape) != (int(grid["rows"]), int(grid["cols"])):
        raise ValueError(f"array shape {ndvi.shape} does not match grid {grid['rows']}x{grid['cols']}")
    acquisition = iso_time(acquisition_time)
    available = iso_time(available_time)
    cut = iso_time(cutoff) if cutoff is not None else None
    check_available_by_cutoff(available, cut)
    if not provenance or not isinstance(provenance, dict):
        raise ValueError("provenance must be a non-empty mapping")

    order = np.ndindex(ndvi.shape)
    cells = []
    valid_count = 0
    ndvi_values, evi_values = [], []
    for row, col in order:
        v = float(ndvi[row, col])
        e = float(evi[row, col])
        ndvi_ok, evi_ok = bool(np.isfinite(v)), bool(np.isfinite(e))
        flags = []
        if not ndvi_ok and not evi_ok:
            flags.append("no_data")
        elif not ndvi_ok:
            flags.append("ndvi_missing")
        elif not evi_ok:
            flags.append("evi_missing")
        if ndvi_ok and not (-0.2 <= v <= 1.0):
            flags.append("ndvi_out_of_expected_range")
        if evi_ok and not (-0.2 <= e <= 1.0):
            flags.append("evi_out_of_expected_range")
        valid = ndvi_ok or evi_ok
        if valid:
            valid_count += 1
        if ndvi_ok:
            ndvi_values.append(v)
        if evi_ok:
            evi_values.append(e)
        cells.append({
            "cell_id": f"r{row:04d}c{col:04d}",
            "row": int(row),
            "col": int(col),
            "ndvi": round(v, 5) if ndvi_ok else None,
            "evi": round(e, 5) if evi_ok else None,
            "valid": valid,
            "flags": flags,
        })

    total = int(ndvi.size)
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_type": "vegetation_fuel_context",
        "dataset": dataset,
        "external_dataset_only": True,
        "not_ps1_data": True,
        "fire_state_capable": False,
        "supports_10min_fire_state": False,
        "acquisition_time": acquisition,
        "available_time": available,
        "cutoff": cut,
        "provenance": provenance,
        "grid": dict(grid),
        "uncertainty": {
            "method": "finite-value mask with per-value expected-range checks; uncalibrated",
            "calibrated_probability": False,
            "flags": sorted(set(global_flags) | {"coarse_250m_16day_composite"}),
            "valid_cells": int(valid_count),
            "total_cells": total,
            "valid_fraction": (valid_count / total) if total else None,
            "ndvi_mean": round(float(np.mean(ndvi_values)), 5) if ndvi_values else None,
            "evi_mean": round(float(np.mean(evi_values)), 5) if evi_values else None,
        },
        "cells": cells,
        "disclaimer": DISCLAIMER,
    }


def validate_evidence(record):
    """Validate the evidence contract shape and safety labels; return True."""
    if not isinstance(record, dict):
        raise ValueError("evidence record must be a dict")
    missing = [k for k in REQUIRED_TOP_LEVEL if k not in record]
    if missing:
        raise ValueError(f"evidence record missing keys: {missing}")
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"unexpected schema_version {record['schema_version']!r}")
    if record["evidence_type"] != "vegetation_fuel_context":
        raise ValueError("evidence_type must be vegetation_fuel_context")
    if record["external_dataset_only"] is not True or record["not_ps1_data"] is not True:
        raise ValueError("evidence must be labelled external_dataset_only and not_ps1_data")
    if record.get("fire_state_capable", False) is not False:
        raise ValueError("vegetation evidence must not claim fire_state_capable")
    for key in ("acquisition_time", "available_time", "disclaimer"):
        if not isinstance(record[key], str) or not record[key]:
            raise ValueError(f"{key} must be a non-empty string")
    parse_time(record["acquisition_time"])
    parse_time(record["available_time"])
    if record["cutoff"] is not None:
        parse_time(record["cutoff"])
        check_available_by_cutoff(record["available_time"], record["cutoff"])
    if not isinstance(record["provenance"], dict) or not record["provenance"]:
        raise ValueError("provenance must be a non-empty dict")
    grid = record["grid"]
    if not isinstance(grid, dict) or not {"rows", "cols"} <= set(grid):
        raise ValueError("grid must include rows and cols")
    unc = record["uncertainty"]
    if not isinstance(unc, dict) or not {"method", "flags"} <= set(unc):
        raise ValueError("uncertainty must include method and flags")
    cells = record["cells"]
    if not isinstance(cells, list) or len(cells) != int(grid["rows"]) * int(grid["cols"]):
        raise ValueError("cells must contain one entry per grid cell")
    for cell in cells:
        if not isinstance(cell, dict) or any(k not in cell for k in REQUIRED_CELL_FIELDS):
            raise ValueError(f"cell missing required fields {REQUIRED_CELL_FIELDS}")
        if not isinstance(cell["flags"], list):
            raise ValueError("cell flags must be a list")
    return True
