"""PLACEHOLDER. Owner: Praneeth. Issue #14. Plan items 2 and 4.

Run the saved models on the snapshot that was passed in. Never look up a stored answer.
"""
OUT_COLS = ["burning_now", "affected_now", "new_affected_3", "new_affected_6"]


def predict_snapshot(snapshot: dict, bundle: dict):
    """Snapshot from `clean.load_snapshot` -> DataFrame with cell_id, cutoff_step and OUT_COLS.

    One row per cell, 4,096 unique cells, every probability finite and in [0, 1].
    """
    raise NotImplementedError("P3: see ONBOARDING.md section 4")


def apply_constraints(pred, terrain):
    """Remove impossible values and return a new frame:

    1. rock cells -> 0 for all four outputs
    2. new_affected_6 >= new_affected_3
    3. affected_now >= burning_now
    """
    raise NotImplementedError("P4: see ONBOARDING.md section 4")
