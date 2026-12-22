"""PLACEHOLDER. Owner: Chaitanya. Issue #14. Plan item 8. Start only after C1 to C5.

Today one average wind vector covers the whole grid. Interpolate between stations instead.
"""


def local_wind(weather, cells):
    """Wind u and v per cell from the stations visible at the cutoff.

    Average u and v, never raw compass angles (359 and 1 degree must not average to 180).
    Fall back to the current grid-wide average when fewer than two stations report.
    """
    raise NotImplementedError("C6: see ONBOARDING.md section 4")
