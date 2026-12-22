"""PLACEHOLDER. Owner: Niranjan. Issue #15. Remove each skip when its task is built.

Use small in-memory fixtures. Never read raw data or commit it.
"""
import pytest


@pytest.mark.skip(reason="N2 not built")
def test_requested_checkpoints_are_used():
    """Audit test D: moved checkpoints change the answered steps."""
    raise NotImplementedError


@pytest.mark.skip(reason="N3 not built")
def test_every_checkpoint_has_4096_cells():
    """4,096 unique cells per scenario and cutoff."""
    raise NotImplementedError


@pytest.mark.skip(reason="N3 not built")
def test_fallback_is_visible():
    """Removing the weights gives a fallback label in the output."""
    raise NotImplementedError


@pytest.mark.skip(reason="N4 not built")
def test_runs_without_network():
    """The replay completes with sockets blocked."""
    raise NotImplementedError
