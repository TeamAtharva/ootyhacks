"""Crew plan rules: cooldown, position, capacity, and the same limits for every policy."""
import pandas as pd

import ps1_fixtures  # noqa: F401  (puts app/ps1 on the path)
import tactical as T


def units(**changes):
    row = {"unit_id": "U1", "start_cell": "C2015", "speed_m_per_min": 90, "capacity_cells": 8, "cooldown_min": 30}
    return pd.DataFrame([{**row, **changes}])


def fire_at(*cells, step=6):
    p = [0.9 if i in cells else 0.0 for i in range(4096)]
    return pd.DataFrame({"cell_id": [f"C{i:04d}" for i in range(4096)], "cutoff_step": step, "new_affected_6": p})


def test_cooldown_is_respected():
    res = units(cooldown_min=500)
    first, state = T.plan_checkpoint(fire_at(2020), res, T.start_state(res), 60)
    assert len(first) == 1 and state[0].ready_at_min == first[0]["arrive_min"] + 500
    again, same = T.plan_checkpoint(fire_at(2020), res, state, 180)
    assert again == [] and same == state


def test_position_carries_between_checkpoints():
    res = units()
    first, state = T.plan_checkpoint(fire_at(2020), res, T.start_state(res), 60)
    second, _ = T.plan_checkpoint(fire_at(2025), res, state, 180)
    assert second[0]["from_cell"] == first[0]["target_cell"] != "C2015"


def test_capacity_is_respected():
    res = units(capacity_cells=5)
    sent, _ = T.plan_checkpoint(fire_at(*range(2000, 2040)), res, T.start_state(res), 60)
    assert 0 < len(sent[0]["treated_cells"]) <= 5


def test_unit_that_cannot_arrive_in_time_stays():
    res = units(start_cell="C0000", speed_m_per_min=10)
    state = T.start_state(res)
    assert T.plan_checkpoint(fire_at(4095), res, state, 60) == ([], state)


def test_two_units_do_not_share_cells():
    res = pd.concat([units(), units(unit_id="U2")])
    sent, _ = T.plan_checkpoint(fire_at(*range(2000, 2040)), res, T.start_state(res), 60)
    assert len(sent) == 2 and not set(sent[0]["treated_cells"]) & set(sent[1]["treated_cells"])


def test_all_policies_share_the_same_limits():
    res = units()
    f = pd.concat([fire_at(2020, step=6), fire_at(2025, step=12)])
    truth = f.assign(new_affected_6=(f.new_affected_6 > 0).astype(int))
    got = T.compare_policies(f, truth, res).set_index("policy")
    assert list(got.index) == list(T.POLICIES)
    assert got.dispatches["No Action"] == 0 and got.dispatches.max() <= 2
    assert got.cells_reached["Adaptive"] == 2
