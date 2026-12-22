"""PLACEHOLDER. Owner: Chaitanya. Issue #14 (evaluation data). Plan item 7.

Simulate many different fires, so we can train on some and test on others.
Learn the spread rule from `historical_transitions.csv` (12,120 rows, 120 scenarios).
Limit to state in every report: synthetic fires share the simulator's assumptions.
CAL01 stays the reality check.
"""


def fit_spread_rule(transitions, holdout_scenarios: list):
    """Ignition probability model. Report PR-AUC on `holdout_scenarios`, never on training ones."""
    raise NotImplementedError("C1: see ONBOARDING.md section 4")


def simulate_fire(rule, terrain, weather, ignition_cell: str, steps: int, seed: int):
    """Truth table with the same columns as `calibration_truth.csv`."""
    raise NotImplementedError("C2: see ONBOARDING.md section 4")


def degrade_sensors(truth, seed: int, missing: float, duplicate: float, invalid: float):
    """Thermal packets in the official format, with gaps, repeats, bad values and late arrival."""
    raise NotImplementedError("C3: see ONBOARDING.md section 4")
