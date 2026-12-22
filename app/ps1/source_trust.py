"""PLACEHOLDER. Owner: Sai. Issue #13. Plan item 9.

Score each thermal source at each cutoff and use the score to weight its readings.
Separate from issue #21 (`app/risk/trust.py`), which covers Mission 01 risk outputs.
"""


def source_scores(thermal, sources, cutoff_step: int):
    """One row per source: score in [0, 1], reading count and a plain-language reason.

    Compare a source only with readings visible at the cutoff. Never use truth.
    """
    raise NotImplementedError("S3: see ONBOARDING.md section 4")
