"""PLACEHOLDER. Owner: Praneeth (constraints, saved models) and Chaitanya (scoring, synthetic fires). Issue #14. Remove each skip when its task is built.

Use small in-memory fixtures. Never read raw data or commit it.
"""
import pytest


@pytest.mark.skip(reason="P2 not built")
def test_saved_models_reproduce_predictions():
    """Save then load gives the same predictions."""
    raise NotImplementedError


@pytest.mark.skip(reason="P3 not built")
def test_deleting_thermal_changes_output():
    """Audit test A: different input must give different output."""
    raise NotImplementedError


@pytest.mark.skip(reason="P3 not built")
def test_renamed_scenario_uses_full_model():
    """Audit tests B and C: the scenario name must not decide the model."""
    raise NotImplementedError


@pytest.mark.skip(reason="P4 not built")
def test_impossible_values_removed():
    """Rock is 0, 60 min >= 30 min, affected >= burning."""
    raise NotImplementedError


@pytest.mark.skip(reason="P5 not built")
def test_fire_does_not_wrap_around_edges():
    """A fire on column 63 adds no evidence on column 0."""
    raise NotImplementedError


@pytest.mark.skip(reason="C5 not built")
def test_synthetic_train_and_test_do_not_overlap():
    """No scenario is in both training and test lists."""
    raise NotImplementedError
