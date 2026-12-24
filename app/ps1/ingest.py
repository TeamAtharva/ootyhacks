"""Find the PS1 tables in whatever was supplied: any file name, zip, Excel or delimited text.

A file named after a table is used as that table. Every other file is recognised by its columns.
Tables in PDFs and pictures of heat are read too (formats.py). `mapping.json` ({their column: our column})
names columns that cannot be recognised.
Files with "truth" in the name are never read: answers must not reach the forecast.
"""
import io
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

import adapt
import formats
from safe_parquet import read_parquet

# order = which one wins when the same table is supplied twice
EXTENSIONS = (".csv", ".tsv", ".txt", ".json", ".jsonl", ".parquet", ".xlsx", ".pdf")
MAX_UNZIPPED_BYTES = 200 * 1024 * 1024
# table: (column groups that must all be there, columns that rule it out). First match wins.
SIGNATURES = {
    "historical_transitions": (("ignited_next_step",), ()),
    "checkpoints": (("cutoff_step|cutoff_minute",), ("thermal_value", "wind_speed")),
    "weather_packets": (("wind_speed", "wind_from_deg", "event_step|event_minute"), ()),
    "thermal_packets": (("thermal_value", "cell_id|latitude|lat", "event_step|event_minute"), ()),
    "resources": (("unit_id|start_cell", "speed_m_per_min|capacity_cells"), ()),
    "terrain": (("cell_id|row|latitude|lat", "elevation|fuel_density|fuel_moisture|land_cover"), ("event_step", "event_minute")),
    "sensor_sources": (("source_id", "sensor_type"), ("cell_id",)),
    "scenario_catalog": (("scenario_id", "initial_ignition_cell"), ()),
    "weather": (("wind_speed", "wind_from_deg"), ()),  # known, not used
}


def _parse(name, data):
    """One file -> list of (stem, label, DataFrame). Unreadable files raise."""
    pure = PurePosixPath(name)
    ext, stem, buf = pure.suffix.lower(), pure.stem.lower(), io.BytesIO(data)
    if ext == ".xlsx":
        return [(str(s).lower(), f"{name}[{s}]", df) for s, df in pd.read_excel(buf, sheet_name=None).items()]
    if ext == ".pdf":
        return [(stem, f"{name}[table {i + 1}]", df) for i, df in enumerate(formats.pdf_tables(data))]
    if ext == ".parquet":
        df = read_parquet(buf)
    elif ext in (".json", ".jsonl"):
        df = pd.read_json(buf, lines=ext == ".jsonl")
    else:
        text = data.decode("utf-8-sig", errors="replace")
        head = text.split("\n", 1)[0]
        df = pd.read_csv(io.StringIO(text), sep=max(",;\t|", key=head.count))
    return [(stem, name, df)]


def _files(root):
    """(name, bytes) for every file under root, including the inside of zip files.

    One limit covers everything that gets unpacked, counted on the bytes actually
    produced, because the size written inside a zip can be false.
    """
    used = 0

    def unpack(z, member, name):
        nonlocal used
        if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError(f"{name}: unsupported zip compression")
        parts = []
        with z.open(member) as f:
            while chunk := f.read(65536):
                used += len(chunk)
                if used > MAX_UNZIPPED_BYTES:
                    raise ValueError(f"{name}: unzips to more than {MAX_UNZIPPED_BYTES} bytes")
                parts.append(chunk)
        return b"".join(parts)

    def check_workbook(name, data):  # an .xlsx is itself a zip
        if PurePosixPath(name).suffix.lower() == ".xlsx" and zipfile.is_zipfile(io.BytesIO(data)):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for m in z.infolist():
                    unpack(z, m, name)
        return data

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        name = path.relative_to(root).as_posix()
        if path.suffix.lower() != ".zip" or not zipfile.is_zipfile(path):  # a broken zip is reported as unsupported
            yield name, check_workbook(name, path.read_bytes())
            continue
        with zipfile.ZipFile(path) as z:
            for m in z.infolist():
                if not m.is_dir():
                    inner = f"{name}/{m.filename}"
                    yield inner, check_workbook(inner, unpack(z, m, inner))


def _recognise(df):
    have = {re.sub(r"[\s\-]+", "_", str(c).strip().lower()) for c in df.columns}
    have |= {want for want, names in adapt.ALIASES.items() if have & set(names)}
    for table, (need, never) in SIGNATURES.items():
        if all(have & set(group.split("|")) for group in need) and not have & set(never):
            return table
    return None


def collect(root):
    """-> ({table: DataFrame or None}, warnings)."""
    named, guessed, images, mapping, warn = {}, {}, [], {}, []
    files = list(_files(Path(root)))
    for name, data in files:
        if PurePosixPath(name).name.lower() == "mapping.json":
            try:
                mapping.update(json.loads(data.decode("utf-8-sig")))
            except (ValueError, TypeError) as e:
                warn.append(f"{name}: ignored, not a JSON object of column names ({str(e)[:80]})")
    for name, data in files:
        pure = PurePosixPath(name)
        ext = pure.suffix.lower()
        if "truth" in pure.name.lower():
            warn.append(f"{name}: not read, it holds answers")
            continue
        if pure.name.lower() == "mapping.json":
            continue
        if ext in formats.IMAGE_EXTENSIONS:
            try:
                df = formats.heat_image(name, data, warn)
            except Exception as e:
                warn.append(f"{name}: could not be read ({type(e).__name__}: {str(e)[:100]})")
                continue
            if df is not None:
                images.append((name, df))
            continue
        if ext not in EXTENSIONS:
            warn.append(f"{name}: not read, unsupported type")
            continue
        try:
            frames = _parse(name, data)
        except Exception as e:  # one bad file must not stop the run
            warn.append(f"{name}: could not be read ({type(e).__name__}: {str(e)[:100]})")
            continue
        if not frames:
            warn.append(f"{name}: no table found (a scanned page is a picture, not a table)")
        for stem, label, df in frames:
            df = formats.clean_columns(df, label, mapping, warn)
            if stem in SIGNATURES:
                # core_reference never overrides a file the user put at the top level
                named.setdefault(stem, []).append(("core_reference" in pure.parts, EXTENSIONS.index(ext), label, df))
                continue
            table = _recognise(df)
            if table:
                guessed.setdefault(table, []).append(df)
                warn.append(f"{label}: read as {table} (recognised from its columns)")
            else:
                warn.append(f"{label}: not used, columns not recognised: {', '.join(map(str, df.columns))[:150]}. "
                            "Name them in a mapping.json file")
    tables = {}
    for table in SIGNATURES:
        if table == "weather":
            continue
        if table in named:
            tables[table] = min(named[table], key=lambda x: x[:3])[3]
        else:
            tables[table] = pd.concat(guessed[table], ignore_index=True) if table in guessed else None
    formats.attach_images(tables, images, warn)
    formats.positions(tables, warn)
    return tables, warn


def fill_required(tables, warn):
    """Stand-ins for `checkpoints` and `terrain` when they were not supplied. Always reported."""
    packets = [adapt._columns(n, tables[n], []) for n in ("thermal_packets", "weather_packets")
               if tables.get(n) is not None]
    if not packets and tables.get("terrain") is None:
        raise ValueError("No usable data: found no thermal, weather or terrain table. " + " | ".join(warn[:10]))
    if tables.get("checkpoints") is None:
        rows = [df[["scenario_id", "available_step" if "available_step" in df else "event_step"]]
                .set_axis(["scenario_id", "step"], axis=1) for df in packets
                if "scenario_id" in df and "event_step" in df]
        if not rows:
            raise ValueError("No checkpoints table, and no packet times to make one from.")
        last = pd.concat(rows).assign(step=lambda d: pd.to_numeric(d["step"], errors="coerce")).dropna()
        last = last.groupby("scenario_id")["step"].max()
        tables["checkpoints"] = pd.DataFrame({"scenario_id": last.index.to_numpy(), "cutoff_step": np.ceil(last.to_numpy()).astype(int)})
        warn.append("checkpoints: not supplied, forecasting once per scenario from its latest reading")
    if tables.get("terrain") is None:
        ids = pd.concat([df["cell_id"] for df in packets if "cell_id" in df] or [pd.Series(dtype=str)]).astype(str)
        if ids.empty or not ids.str.fullmatch(r"C\d{4}").all() or ids.str[1:].astype(int).max() >= 4096:
            raise ValueError("No terrain table, and cell ids are not C0000-C4095, so cell positions are unknown.")
        tables["terrain"] = pd.DataFrame({"cell_id": [f"C{i:04d}" for i in range(4096)]})
        warn.append("terrain: not supplied, assuming a flat, uniform 64x64 grid; forecasts are less reliable")
    return tables
