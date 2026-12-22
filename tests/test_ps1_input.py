"""Input layer tests (issue #13). In-memory fixtures only, no organizer data."""
import pandas as pd
import pytest

from ps1_fixtures import make_tables
from clean import build_snapshot
from source_trust import source_scores


def _add_thermal(tables, **changes):
    row = tables["thermal_packets"].iloc[[0]].assign(**changes)
    tables["thermal_packets"] = pd.concat([row, tables["thermal_packets"]], ignore_index=True)
    return tables


def test_late_packet_does_not_change_earlier_snapshot():
    before = build_snapshot(make_tables(), "TEST_A", 6)
    # An exact copy of an early reading that arrives late, listed first in the file.
    after = build_snapshot(_add_thermal(make_tables(), available_step=11), "TEST_A", 6)
    pd.testing.assert_frame_equal(before["thermal"], after["thermal"])


def test_missing_is_not_zero():
    t = _add_thermal(make_tables(), cell_id="C0001", event_step=1, available_step=1, thermal_value=0.0)
    t["thermal_packets"] = t["thermal_packets"][t["thermal_packets"].cell_id != "C0002"]
    th = build_snapshot(t, "TEST_A", 6)["thermal"]
    assert ((th.cell_id == "C0001") & (th.thermal_value == 0.0)).any()
    assert not (th.cell_id == "C0002").any()


def test_wrong_grid_is_rejected():
    t = make_tables()
    t["terrain"] = t["terrain"].iloc[:-1]
    with pytest.raises(ValueError, match="64x64"):
        build_snapshot(t, "TEST_A", 6)


def test_unknown_unit_is_reported():
    t = _add_thermal(make_tables(), thermal_unit="kelvin", cell_id="C0003", thermal_value=0.7,
                     event_step=1, available_step=1)
    snap = build_snapshot(t, "TEST_A", 6)
    assert snap["report"]["unknown_thermal_units"] == {"kelvin": 1}
    assert not ((snap["thermal"].cell_id == "C0003") & (snap["thermal"].thermal_value == 0.7)).any()


@pytest.mark.parametrize("scenario,cutoff", [("NOPE", 6), ("TEST_A", 7)])
def test_unknown_scenario_or_checkpoint_is_rejected(scenario, cutoff):
    with pytest.raises(ValueError, match="unknown"):
        build_snapshot(make_tables(), scenario, cutoff)


def test_source_scores_ignore_future_and_truth():
    t = make_tables()
    th = t["thermal_packets"]
    early = source_scores(th[th.available_step <= 6], t["sensor_sources"], 6)
    pd.testing.assert_frame_equal(early, source_scores(th, t["sensor_sources"], 6))
    assert early.score.between(0, 1).all()


def test_disagreeing_source_scores_lower():
    t = make_tables()
    th = t["thermal_packets"].assign(cell_id="C0010")
    th["source_id"] = ["A", "B", "C"] * (len(th) // 3) + ["A"] * (len(th) % 3)
    th["event_step"] = [i // 3 for i in range(len(th))]
    th["available_step"] = 0
    th["thermal_value"] = th.source_id.map({"A": 0.9, "B": 0.9, "C": 0.0})
    s = source_scores(th, pd.DataFrame({"source_id": ["A", "B", "C"]}), 6).set_index("source_id").score
    assert s["C"] < 0.1
