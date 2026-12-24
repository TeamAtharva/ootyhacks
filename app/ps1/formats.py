"""Make odd input readable: column spellings, odd cell names, latitude/longitude, PDF tables, heat images.

Everything here that is a guess adds a warning.
"""
import difflib
import io
import re

import numpy as np
import pandas as pd

import adapt

GRID = 64
CELL_M = 100.0
MAX_PIXELS = 25_000_000
MAX_PDF_PAGES = 200
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
HEAT_WORDS = re.compile(r"thermal|heat|infra|hotspot|(^|[^a-z])ir([^a-z]|$)")
# unit written inside a column name -> (unit column, spelling)
UNITS = {"kmh": ("speed_unit", "km/h"), "km/h": ("speed_unit", "km/h"), "kmph": ("speed_unit", "km/h"),
         "mph": ("speed_unit", "mph"), "m/s": ("speed_unit", "m/s"), "ms": ("speed_unit", "m/s"),
         "mps": ("speed_unit", "m/s"), "knots": ("speed_unit", "knots"), "kt": ("speed_unit", "knots"),
         "ft": ("elevation_unit", "ft"), "m": ("elevation_unit", "m"),
         "pct": ("thermal_unit", "pct"), "%": ("thermal_unit", "pct")}
KNOWN = sorted({*adapt.ALIASES, *(a for names in adapt.ALIASES.values() for a in names),
                "row", "col", "column", "latitude", "longitude", "lat", "lon", "ignited_next_step"})


def clean_columns(df, label, mapping, warn):
    """Lower-case snake names, the user's mapping.json first, units in names split off, small typos fixed."""
    mapping = {str(k).strip().lower(): v for k, v in mapping.items()}
    names, units = {}, {}
    for old in df.columns:
        raw = str(old).strip()
        if raw.lower() in mapping:
            names[old] = mapping[raw.lower()]
            continue
        inside = re.search(r"[\(\[]\s*([^\)\]]+?)\s*[\)\]]", raw)
        new = re.sub(r"[\(\[].*?[\)\]]", "", raw)
        new = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", new)  # cellId -> cell_Id
        new = re.sub(r"[^a-z0-9]+", "_", new.lower()).strip("_")
        unit = inside.group(1).lower().replace(" ", "") if inside else None
        suffix = re.fullmatch(r"(wind_speed|wind|windspeed|elevation|altitude|thermal_value)_"
                              r"(kmh|kmph|mph|ms|mps|knots|ft|m|pct)", new)
        if suffix:
            new, unit = suffix.group(1), suffix.group(2)
        if unit in UNITS:
            column, spelling = UNITS[unit]
            units[column] = spelling
        if new not in KNOWN and len(new) >= 6:
            close = difflib.get_close_matches(new, KNOWN, n=1, cutoff=0.86)
            if close:
                warn.append(f"{label}: column '{raw}' looks like '{close[0]}', read as that")
                new = close[0]
        names[old] = new or raw
    df = df.rename(columns=names)
    df = df.loc[:, ~df.columns.duplicated()]
    for column, spelling in units.items():
        if column not in df:
            df = df.assign(**{column: spelling})
    return df


def _numbers(col):
    try:
        return pd.to_numeric(col)
    except (ValueError, TypeError):
        return col


def pdf_tables(data):
    """Tables drawn in a PDF -> DataFrames. A scanned page is a picture and gives nothing."""
    import pdfplumber

    out = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        if len(pdf.pages) > MAX_PDF_PAGES:
            raise ValueError(f"PDF has more than {MAX_PDF_PAGES} pages")
        for page in pdf.pages:
            for rows in page.extract_tables():
                if len(rows) < 2:
                    continue
                header = [str(c or "").strip() for c in rows[0]]
                df = pd.DataFrame(rows[1:], columns=header)
                # a table that continues on the next page repeats its header
                if out and list(out[-1].columns) == header:
                    out[-1] = pd.concat([out[-1], df], ignore_index=True)
                else:
                    out.append(df)
    return [df.apply(_numbers) for df in out]


def _check_tiff_storage(img):
    """A tiny TIFF can declare huge tiles, which are allocated in full while decoding."""
    tags = img.tag_v2
    bits = tags.get(258, (1,))  # BitsPerSample
    if tags.get(322, 0) * tags.get(323, 0) > 1024 * 1024:  # TileWidth * TileLength
        raise ValueError("internal tiles are too large, save the file with 256 x 256 tiles")
    if tags.get(277, 1) > 4 or max(bits if isinstance(bits, tuple) else (bits,)) > 32:
        raise ValueError("needs an 8-bit picture or 0-1 values; this TIFF has too many or too deep channels")


def heat_image(name, data, warn):
    """A picture of the area's heat -> one reading per cell. Brighter = hotter, top of picture = north."""
    from PIL import Image

    stem = name.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
    if not HEAT_WORDS.search(stem):
        warn.append(f"{name}: picture not used. Put 'thermal' or 'heat' in its name if it is a heat map of the area")
        return None
    img = Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "BMP", "TIFF"))
    if img.width * img.height > MAX_PIXELS:
        raise ValueError(f"picture is larger than {MAX_PIXELS} pixels")
    if img.format == "TIFF":
        _check_tiff_storage(img)
    if img.mode in ("1", "L", "LA", "P", "RGB", "RGBA", "CMYK"):
        img, top = img.convert("L"), 255.0
    elif img.mode == "F" and 0 <= img.getextrema()[0] and img.getextrema()[1] <= 1:
        top = 1.0  # already a 0-1 heat fraction
    else:  # 16-bit counts or temperatures: the scale is unknown, so refuse instead of guessing
        raise ValueError("needs an 8-bit picture or 0-1 values; raw temperatures or counts are not converted")
    value = np.flipud(np.asarray(img.resize((GRID, GRID), Image.BOX), float) / top)
    step = re.search(r"(?<![a-z])(?:step|t)[_\- ]?(\d+)", stem)
    minute = re.search(r"(\d+)[_\- ]?min", stem)
    step = int(step.group(1)) if step else int(np.ceil(int(minute.group(1)) / 10)) if minute else None
    warn.append(f"{name}: read as a heat map over a {GRID}x{GRID} area (brighter = hotter, top = north). "
                "This is an assumption, check the map")
    return pd.DataFrame({"source_id": "IMAGE", "cell_id": [f"C{i:04d}" for i in range(GRID * GRID)],
                         "event_step": step, "thermal_value": value.ravel().round(4), "thermal_unit": "fraction"})


def attach_images(tables, images, warn):
    """Give image readings a scenario and a time, then add them to the thermal table."""
    if not images:
        return
    others = [adapt._columns(n, tables[n], []) for n in ("thermal_packets", "weather_packets")
              if tables.get(n) is not None]
    scenarios = [s for t in others if "scenario_id" in t for s in t["scenario_id"].dropna().unique()]
    steps = [pd.to_numeric(t["event_step"], errors="coerce").max() for t in others if "event_step" in t]
    latest = int(max([s for s in steps if pd.notna(s)], default=0))
    for name, df in images:
        match = [s for s in scenarios if str(s).lower() in name.lower()]
        if df["event_step"].isna().all():
            df["event_step"] = latest
            warn.append(f"{name}: no time in the file name, placed at step {latest}")
        df["scenario_id"] = match[0] if match else scenarios[0] if scenarios else "S1"
    frames = [df.assign(available_step=df["event_step"]) for _, df in images]
    th = tables.get("thermal_packets")
    if th is not None:
        th = adapt._columns("thermal_packets", th, warn)
        if "available_step" not in th and "event_step" in th:
            th = th.assign(available_step=th["event_step"])
        frames.insert(0, th)
    tables["thermal_packets"] = pd.concat(frames, ignore_index=True)


def _row_col(ids):
    """Row and column from cell names -> (rows, cols, how)."""
    text = pd.Series(ids, dtype=str).str.strip()
    pair = text.str.extract(r"^\D*?(\d+)\D+?(\d+)\D*$")
    if pair.notna().all(axis=None):
        return pair[0].astype(int).to_numpy(), pair[1].astype(int).to_numpy(), "row and column numbers in the name"
    sheet = text.str.extract(r"^([A-Za-z]{1,2})[\s\-_]?(\d+)$")
    if sheet.notna().all(axis=None) and sheet[0].str.upper().nunique() > 1:
        col = sheet[0].str.upper().map(lambda s: sum((ord(ch) - 64) * 26 ** i for i, ch in enumerate(s[::-1])))
        return sheet[1].astype(int).to_numpy(), col.to_numpy(), "spreadsheet-style names (letter = column)"
    numbers = pd.to_numeric(text, errors="coerce")
    if numbers.notna().all() and numbers.between(0, GRID * GRID - 1).all() and numbers.max() >= GRID:
        at = numbers.astype(int).to_numpy()
        return at // GRID, at % GRID, "plain cell numbers on a 64-wide grid"
    order = sorted(range(len(text)),
                   key=lambda i: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", text.iloc[i])])
    side = int(np.ceil(np.sqrt(len(text))))
    at = np.empty(len(text), int)
    at[order] = np.arange(len(text))
    return at // side, at % side, "GUESSED from name order; positions and spread direction may be wrong"


def _latlon(df):
    lat = next((c for c in ("latitude", "lat") if c in df), None)
    lon = next((c for c in ("longitude", "lon", "lng") if c in df), None)
    if not lat or not lon:
        return None
    return df[lat].to_numpy(float), df[lon].to_numpy(float)


def _metres(df, origin):
    lat, lon = _latlon(df)
    return ((lon - origin[1]) * 111320 * np.cos(np.radians(origin[0])), (lat - origin[0]) * 110540)


def _fit_images(tables, warn):
    """Lay picture readings over the terrain's own area: each cell takes the pixel at its place."""
    th, ter = tables.get("thermal_packets"), tables.get("terrain")
    if th is None or ter is None or "source_id" not in th or not {"cell_id", "x_m", "y_m"} <= set(ter):
        return
    picture = th["source_id"] == "IMAGE"
    cells = ter.drop_duplicates("cell_id")
    if not picture.any() or cells["cell_id"].astype(str).str.fullmatch(r"C\d{4}").all():
        return
    pixel = []
    for axis in ("y_m", "x_m"):
        v = cells[axis].to_numpy(float)
        pixel.append(np.rint((v - v.min()) / max(v.max() - v.min(), 1) * (GRID - 1)).astype(int))
    at = pixel[0] * GRID + pixel[1]
    frames = [th[~picture]]
    for _, one in th[picture].groupby(["scenario_id", "event_step"], sort=False):
        frames.append(one.iloc[at].assign(cell_id=cells["cell_id"].to_numpy()))
    tables["thermal_packets"] = pd.concat(frames, ignore_index=True)
    warn.append("pictures: stretched to cover the terrain's area")


def positions(tables, warn):
    """Make sure every terrain cell has a position, building the terrain from the packets when none was given."""
    ter = tables.get("terrain")
    thermal = tables.get("thermal_packets")
    if thermal is not None:
        thermal = adapt._columns("thermal_packets", thermal, warn)
        tables["thermal_packets"] = thermal
    named = thermal
    if thermal is not None and "source_id" in thermal:
        named = thermal[thermal["source_id"] != "IMAGE"]
    if ter is not None:
        ter = adapt._columns("terrain", ter, warn)
        tables["terrain"] = ter
    elif thermal is None:
        return
    elif "cell_id" in thermal:
        ids = named["cell_id"].dropna().astype(str)
        if ids.str.fullmatch(r"C\d{4}").all():
            return  # the standard names, fill_required handles them
        ter = pd.DataFrame({"cell_id": ids.unique()})
    elif _latlon(thermal) is None:
        return

    source = ter if ter is not None and _latlon(ter) is not None else thermal if ter is None else None
    if source is not None and (ter is None or not {"x_m", "y_m"} <= set(ter)):
        lat, lon = _latlon(source)
        origin = (np.nanmin(lat), np.nanmin(lon))
        x, y = _metres(source, origin)
        gaps = np.concatenate([np.diff(np.unique(x.round(0))), np.diff(np.unique(y.round(0)))])
        gaps = gaps[gaps > 1]
        size = float(np.median(gaps)) if ter is not None and len(gaps) else CELL_M
        size = max(size, max(x.max(), y.max()) / (GRID - 1))
        col, row = np.rint(x / size).astype(int), np.rint(y / size).astype(int)
        warn.append(f"positions: computed from latitude and longitude, cells of about {size:.0f} m")
        if ter is None:
            ids = [f"R{r}C{c}" for r, c in zip(row, col)]
            thermal = thermal.assign(cell_id=ids)
            tables["thermal_packets"] = thermal
            ter = pd.DataFrame({"cell_id": ids, "x_m": col * size, "y_m": row * size}).drop_duplicates("cell_id")
        else:
            ter = ter.assign(x_m=col * size, y_m=row * size)
            if "cell_id" not in ter:
                ter = ter.assign(cell_id=[f"R{r}C{c}" for r, c in zip(row, col)])
            if thermal is not None and "cell_id" not in thermal and _latlon(thermal) is not None:
                cx, cy = ter["x_m"].to_numpy(), ter["y_m"].to_numpy()
                near = [np.argmin((cx - a) ** 2 + (cy - b) ** 2) for a, b in zip(*_metres(thermal, origin))]
                tables["thermal_packets"] = thermal.assign(cell_id=ter["cell_id"].to_numpy()[near])
                warn.append("thermal_packets: cells found from latitude and longitude")

    ter = ter.rename(columns={"column": "col"})
    if "cell_id" not in ter:
        if not {"row", "col"} <= set(ter):
            return
        ter = ter.assign(cell_id=[f"R{r}C{c}" for r, c in zip(ter["row"], ter["col"])])
    ter = ter.assign(cell_id=ter["cell_id"].astype(str))
    if not ter["cell_id"].str.fullmatch(r"C\d{4}").all() and not {"x_m", "y_m"} <= set(ter):
        first = ter.drop_duplicates("cell_id")
        if {"row", "col"} <= set(ter):
            row, col, how = first["row"].to_numpy(int), first["col"].to_numpy(int), "row and col columns"
        else:
            row, col, how = _row_col(first["cell_id"])
        at = pd.DataFrame({"x_m": (col - col.min()) * CELL_M, "y_m": (row - row.min()) * CELL_M},
                          index=first["cell_id"].to_numpy())
        ter = ter.assign(x_m=ter["cell_id"].map(at["x_m"]), y_m=ter["cell_id"].map(at["y_m"]))
        warn.append(f"terrain: cell positions from {how}")
    tables["terrain"] = ter
    _fit_images(tables, warn)
