"""Crew plan rules: cooldown, position, capacity, and the same limits for every policy."""
import numpy as np
import pandas as pd
import pytest

import ps1_fixtures  # noqa: F401  (puts app/ps1 on the path)
import tactical as T


def units(**changes):
    row = {"unit_id": "U1", "start_cell": "C2015", "speed_m_per_min": 90, "capacity_cells": 8, "cooldown_min": 30}
    return pd.DataFrame([{**row, **changes}])


def fire_at(*cells, step=6):
    p = [0.9 if i in cells else 0.0 for i in range(4096)]
    return pd.DataFrame({"cell_id": [f"C{i:04d}" for i in range(4096)], "cutoff_step": step, "new_affected_6": p})


def fire_probs(probs, step=6):
    p = [0.0] * 4096
    for i, v in probs.items():
        p[i] = v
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


def test_cvar_prefers_certain_target_over_uncertain_equal_mean():
    # Greedy sees equal expected mass (1.0): two 0.5 cells near C2001 vs one certain cell C3000.
    # CVaR penalises the lower tail, so it picks C3000, which fires in every sampled future.
    res = units(speed_m_per_min=120, capacity_cells=2)
    f = fire_probs({2001: 0.5, 1937: 0.5, 3000: 1.0})
    state = T.start_state(res)
    greedy, _ = T.plan_checkpoint(f, res, state, 60, choose="greedy")
    cvar, _ = T.plan_checkpoint(f, res, state, 60, choose="cvar", rng=np.random.default_rng(0))
    assert greedy[0]["target_cell"] == "C2001"
    assert cvar[0]["target_cell"] == "C3000"
    assert cvar[0]["treated_cells"] == ["C3000"]


def test_stochastic_modes_require_rng_and_unknown_mode_raises():
    res, state, f = units(), T.start_state(units()), fire_at(2020)
    for mode in ("random", "cvar"):
        with pytest.raises(ValueError):
            T.plan_checkpoint(f, res, state, 60, choose=mode)
    with pytest.raises(ValueError):
        T.plan_checkpoint(f, res, state, 60, choose="bogus")
    # Unknown modes must still raise when no target is reachable.
    far = units(start_cell="C0000", speed_m_per_min=10)
    with pytest.raises(ValueError):
        T.plan_checkpoint(fire_at(4095), far, T.start_state(far), 60, choose="bogus")


def test_unreachable_unit_stays_for_every_mode():
    res = units(start_cell="C0000", speed_m_per_min=10)
    state, f = T.start_state(res), fire_at(4095)
    for mode in ("greedy", "nearest", "random", "cvar"):
        sent, after = T.plan_checkpoint(f, res, state, 60, choose=mode, rng=np.random.default_rng(0))
        assert sent == [] and after == state


def test_capacity_zero_unit_is_skipped():
    res = units(capacity_cells=0)
    state = T.start_state(res)
    sent, after = T.plan_checkpoint(fire_at(2020), res, state, 60)
    assert sent == [] and after == state


def test_every_mode_obeys_travel_capacity_cooldown_and_disjoint_treatment():
    res = pd.concat([
        units(unit_id="U1", start_cell="C2015", capacity_cells=4, speed_m_per_min=100),
        units(unit_id="U2", start_cell="C2016", capacity_cells=3, speed_m_per_min=100),
    ])
    f = fire_at(*range(2000, 2040))
    now = 60
    for mode in ("greedy", "nearest", "random", "cvar"):
        sent, after = T.plan_checkpoint(f, res, T.start_state(res), now, choose=mode,
                                        rng=np.random.default_rng(1))
        assert len(sent) <= 2
        seen = set()
        state = {u.unit_id: u for u in after}
        for d in sent:
            cap = 4 if d["unit_id"] == "U1" else 3
            assert now <= d["depart_min"] <= d["arrive_min"] <= now + T.ARRIVE_WITHIN_MIN
            assert 0 < len(d["treated_cells"]) <= cap
            assert not seen & set(d["treated_cells"])
            seen |= set(d["treated_cells"])
            assert d["target_cell"] in d["treated_cells"]
            assert state[d["unit_id"]].cell_id == d["target_cell"]
            assert state[d["unit_id"]].ready_at_min == d["arrive_min"] + (
                30 if d["unit_id"] == "U1" else 30)


def test_repeated_checkpoint_does_not_credit_same_cell_twice():
    res = units(cooldown_min=0, speed_m_per_min=100)
    f = pd.concat([fire_at(2020, step=6), fire_at(2020, step=12)])
    truth = f.assign(new_affected_6=(f.new_affected_6 > 0).astype(int))
    got = T.compare_policies(f, truth, res).set_index("policy")
    assert got.loc["Adaptive", "dispatches"] == 2
    assert got.loc["Adaptive", "cells_reached"] == 1
    assert got.loc["CVaR", "cells_reached"] == 1


def test_cvar_and_compare_are_deterministic_for_a_fixed_seed():
    res = units(capacity_cells=5)
    f = pd.concat([fire_at(*range(2000, 2020), step=6), fire_at(*range(2000, 2020), step=12)])
    truth = f.assign(new_affected_6=(f.new_affected_6 > 0).astype(int))
    assert T.compare_policies(f, truth, res, seed=7).equals(T.compare_policies(f, truth, res, seed=7))
    state = T.start_state(res)
    a, _ = T.plan_checkpoint(f[f.cutoff_step == 6], res, state, 60, choose="cvar",
                             rng=np.random.default_rng(7))
    b, _ = T.plan_checkpoint(f[f.cutoff_step == 6], res, state, 60, choose="cvar",
                             rng=np.random.default_rng(7))
    assert a == b


def test_summarise_fire_seeds_aggregates_total_cells_and_trips():
    per_seed = {name: ([0, 0], [0, 0]) for name in T.POLICIES}
    per_seed["Random"] = ([10, 12], [20, 26])
    per_seed["CVaR"] = ([8, 9], [17, 21])
    got = T._summarise_fire_seeds(per_seed, [0, 1])
    assert got["No Action"]["cells_reached_mean"] == 0
    assert got["Random"]["seed_0"] == {"seed": 0, "dispatches": 10, "cells_reached": 20}
    assert got["Random"]["cells_reached_mean"] == 23.0
    assert got["Random"]["cells_reached_min"] == 20 and got["Random"]["cells_reached_max"] == 26
    assert got["CVaR"]["dispatches_mean"] == 8.5
    assert [r["seed"] for r in got["CVaR"]["by_seed"]] == [0, 1]


def test_equal_budget_bound_and_matched_seed_report():
    res = pd.concat([units(), units(unit_id="U2", start_cell="C2048")])
    f = pd.concat([fire_at(*range(2000, 2040), step=6), fire_at(*range(2000, 2040), step=12)])
    truth = f.assign(new_affected_6=(f.new_affected_6 > 0).astype(int))
    got = T.compare_policies(f, truth, res, seed=0).set_index("policy")
    assert (got["dispatches"] >= 0).all()
    assert got["dispatches"].max() <= len(res) * 2  # one dispatch per unit per checkpoint
    assert got.loc["No Action", "dispatches"] == 0
    report = T.evaluate_policies(f, truth, res, seeds=[0, 1, 2])
    assert list(report) == list(T.POLICIES)
    for name in T.POLICIES:
        assert [r["seed"] for r in report[name]["by_seed"]] == [0, 1, 2]
        assert report[name]["cells_reached_min"] <= report[name]["cells_reached_mean"] <= report[name]["cells_reached_max"]
        for key in ("travel_distance_m_mean", "units_used_mean", "cells_treated_mean"):
            assert key in report[name]
    # Standard policy metrics are present in every per-seed row.
    for key in ("dispatches", "treatment_dispatches", "units_used", "cells_treated",
                "cell_treatments", "cells_reached", "travel_distance_m"):
        assert key in got.columns and key in report["Adaptive"]["by_seed"][0]


def test_stage_moves_unit_without_treating_when_no_target_is_reachable():
    res = units(start_cell="C0000", speed_m_per_min=90, cooldown_min=0)
    f = fire_at(3000)
    state = T.start_state(res)
    sent, after = T.plan_checkpoint(f, res, state, 0, choose="greedy", stage=True)
    assert len(sent) == 1 and sent[0]["action"] == "stage"
    assert sent[0]["treated_cells"] == [] and sent[0]["expected_cells"] == 0.0
    assert after[0].cell_id == sent[0]["target_cell"] != "C0000"
    assert after[0].ready_at_min == sent[0]["arrive_min"]
    # Without staging the unit cannot reach any target and stays put.
    assert T.plan_checkpoint(f, res, state, 0, choose="greedy") == ([], state)


def test_simulate_fire_treated_cells_stay_identical_when_unused():
    pytest.importorskip("lightgbm")
    import clean
    import synthetic

    from ps1_fixtures import make_tables
    tables = make_tables()
    rule = synthetic.fit_spread_rule(tables["historical_transitions"],
                                     sorted(tables["historical_transitions"].scenario_id.unique())[:1])
    terrain = clean.clean_terrain(tables["terrain"]).sort_values("cell_id").reset_index(drop=True)
    weather = clean.clean_weather(tables["weather_packets"])
    ign = tables["scenario_catalog"].initial_ignition_cell.iloc[0]
    base = synthetic.simulate_fire(rule, terrain, weather, ign, 30, seed=11)
    same_none = synthetic.simulate_fire(rule, terrain, weather, ign, 30, seed=11, treated=None)
    same_empty = synthetic.simulate_fire(rule, terrain, weather, ign, 30, seed=11, treated=[])
    pd.testing.assert_frame_equal(base, same_none)
    pd.testing.assert_frame_equal(base, same_empty)
    # A cell that catches fire in the baseline cannot ignite if treated before it ignites.
    early = base[base.cutoff_step == 0]
    hit = early.loc[early.new_affected_6 == 1, "cell_id"].iloc[0]
    treated = synthetic.simulate_fire(rule, terrain, weather, ign, 30, seed=11,
                                      treated=[(hit, 0)])
    assert treated.loc[treated.cutoff_step == 0].set_index("cell_id").loc[hit, "affected_now"] == 0
    # Treating after the horizon cannot change the same baseline run.
    late = synthetic.simulate_fire(rule, terrain, weather, ign, 30, seed=11,
                                   treated={hit: 10_000})
    pd.testing.assert_frame_equal(base, late)
    _, trace = synthetic.simulate_fire(rule, terrain, weather, ign, 30, seed=11,
                                       treated=[(hit, 0)], return_trace=True)
    assert trace["treated_cells_count"] == 1
    assert trace["burned_cells"] >= 1 and trace["burned_area_ha"] == float(trace["burned_cells"])
    assert trace["containment_time_min"] is None or trace["containment_time_min"] > 0
    with pytest.raises(ValueError):
        synthetic.simulate_fire(rule, terrain, weather, ign, 30, seed=11, treated=[("bad", 0)])
