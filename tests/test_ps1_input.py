"""PLACEHOLDER. Owner: Sai. Issue #13. Remove each skip when its task is built.

Use small in-memory fixtures. Never read raw data or commit it.
"""
import pytest


@pytest.mark.skip(reason="S1 not built")
def test_late_packet_does_not_change_earlier_snapshot():
    """A packet arriving after the cutoff leaves the snapshot identical."""
    raise NotImplementedError


@pytest.mark.skip(reason="S1 not built")
def test_missing_is_not_zero():
    """A cell with no reading stays distinguishable from a cell that reads 0."""
    raise NotImplementedError


@pytest.mark.skip(reason="S1 not built")
def test_wrong_grid_is_rejected():
    """A grid other than 64x64 raises a clear error."""
    raise NotImplementedError


@pytest.mark.skip(reason="S2 not built")
def test_unknown_unit_is_reported():
    """An unknown unit is reported, not silently guessed or dropped."""
    raise NotImplementedError


@pytest.mark.skip(reason="S3 not built")
def test_source_scores_ignore_future_and_truth():
    """Scores use only packets visible at the cutoff."""
    raise NotImplementedError
