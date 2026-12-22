"""Score each thermal source at one checkpoint. Issue #13.

Separate from issue #21 (`app/risk/trust.py`), which covers Mission 01 risk outputs.
"""
import numpy as np
import pandas as pd

PRIOR_WEIGHT = 20  # pseudo-comparisons that hold a thinly checked source near the neutral score
NEUTRAL = 0.5
HOT = 0.5


def source_scores(thermal: pd.DataFrame, sources: pd.DataFrame, cutoff_step: int) -> pd.DataFrame:
    """One row per source: score in [0, 1], reading count and a plain-language reason.

    The score is how often a source agrees (hot or not hot) with the mean of the other
    sources that saw the same cell at the same step, pulled towards 0.5 when there are few
    comparisons. Agreement is not accuracy: two sources can be wrong together.
    Uses only readings available at the cutoff, and never truth. `thermal` must be cleaned.
    """
    d = thermal[thermal["available_step"] <= cutoff_step]
    grid = d.pivot_table(index=["cell_id", "event_step"], columns="source_id",
                         values="thermal_value", aggfunc="mean")
    rows = []
    for src in sources["source_id"]:
        n = int((d["source_id"] == src).sum())
        agree = checks = 0
        if src in grid:
            pair = pd.DataFrame({"own": grid[src], "rest": grid.drop(columns=src).mean(axis=1)}).dropna()
            checks = len(pair)
            agree = int(((pair["own"] > HOT) == (pair["rest"] > HOT)).sum())
        score = (agree + NEUTRAL * PRIOR_WEIGHT) / (checks + PRIOR_WEIGHT)
        if n == 0:
            why = "no readings yet, neutral score"
        elif checks == 0:
            why = f"{n} readings, none can be checked against another source, neutral score"
        else:
            why = f"agrees with other sources in {agree} of {checks} shared readings"
        rows.append({"source_id": src, "score": float(np.clip(score, 0, 1)), "readings": n, "reason": why})
    return pd.DataFrame(rows, columns=["source_id", "score", "readings", "reason"])
