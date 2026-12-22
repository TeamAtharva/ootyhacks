"""PLACEHOLDER. Owner: Sai. Issue #2. Plan item 10.

Dynamic crew planning on top of the greedy baseline in `crew.py`.
`crew.py` ignores `cooldown_min` and restarts every unit from its base at each checkpoint.
Action semantics are still assumed. TODO: confirm with the organizers.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class UnitState:
    """Carried from one checkpoint to the next."""
    unit_id: str
    cell_id: str
    ready_at_min: int


def plan_checkpoint(forecast, resources, state: list, now_min: int) -> tuple:
    """Return (dispatches, new_state). Respect speed, capacity and cooldown.

    `new_affected_6` already excludes affected cells: do not multiply by (1 - affected_now).
    """
    raise NotImplementedError("S4: see ONBOARDING.md section 4")


def compare_policies(forecasts, truth, resources, seed: int = 0):
    """No Action, Random, Greedy, CVaR and Adaptive under the same limits, one row each."""
    raise NotImplementedError("S5: see ONBOARDING.md section 4")
