"""Model contract: every pool model returns the same 4 per-cell probabilities. One job: validate that shape.
Linked from docs/team/wildfire_pipeline_multimodel.md PROGRESS LOG (integration rule). No duplicate."""
import numpy as np, pandas as pd

OUT_COLS = ["burning_now", "affected_now", "new_affected_3", "new_affected_6"]
N_CELLS = 64 * 64


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """df: cell_id + OUT_COLS. Raises ValueError on any violation."""
    miss = [c for c in ["cell_id"] + OUT_COLS if c not in df]
    if miss: raise ValueError(f"missing columns {miss}")
    if len(df) != N_CELLS or df.cell_id.nunique() != N_CELLS: raise ValueError(f"need {N_CELLS} unique cells, got {len(df)}")
    v = df[OUT_COLS].to_numpy(float)
    if not np.isfinite(v).all(): raise ValueError("NaN/inf in outputs")
    if v.min() < 0 or v.max() > 1: raise ValueError("probabilities outside [0,1]")
    return df.sort_values("cell_id").reset_index(drop=True)
