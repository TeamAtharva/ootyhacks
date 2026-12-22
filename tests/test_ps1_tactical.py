"""PLACEHOLDER. Owner: Sai. Issue #2. Remove each skip when its task is built.

Use small in-memory fixtures. Never read raw data or commit it.
"""
import pytest


@pytest.mark.skip(reason="S4 not built")
def test_cooldown_is_respected():
    """A unit is not dispatched before ready_at_min."""
    raise NotImplementedError


@pytest.mark.skip(reason="S4 not built")
def test_position_carries_between_checkpoints():
    """The next trip starts where the last one ended."""
    raise NotImplementedError


@pytest.mark.skip(reason="S4 not built")
def test_capacity_is_respected():
    """A unit never treats more cells than its capacity."""
    raise NotImplementedError


@pytest.mark.skip(reason="S5 not built")
def test_all_policies_share_the_same_limits():
    """Every compared policy obeys the same resources."""
    raise NotImplementedError
