"""Input layer tests (issue #13). In-memory fixtures only, no organizer data."""
import pandas as pd
import pytest

from ps1_fixtures import make_tables
import adapt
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


def test_adapter_leaves_standard_tables_alone():
    t = make_tables()
    out, warnings, names = adapt.adapt(t)
    assert warnings == [] and names is None
    for k in t:
        pd.testing.assert_frame_equal(out[k], t[k], check_dtype=False)


def test_wind_in_mph_is_converted():
    t = make_tables()
    t["weather_packets"] = t["weather_packets"].assign(speed_unit="mph", wind_speed=10.0)
    out, _, _ = adapt.adapt(t)
    assert set(out["weather_packets"].speed_unit) == {"m/s"}
    assert out["weather_packets"].wind_speed.round(4).eq(4.4704).all()


def test_minutes_round_so_packets_are_never_early():
    t = make_tables()
    th = t["thermal_packets"]
    t["thermal_packets"] = th.assign(available_minute=th.available_step * 10 - 1).drop(columns="available_step")
    out, _, _ = adapt.adapt(t)
    assert (out["thermal_packets"].available_step == th.available_step).all()


def test_missing_ignition_uses_only_readings_that_had_arrived():
    t = make_tables()
    del t["scenario_catalog"]
    row = t["thermal_packets"].iloc[[0]]
    hot = dict(thermal_value=0.9, thermal_unit="fraction")
    t["thermal_packets"] = pd.concat([row.assign(cell_id="C0100", event_step=1, available_step=50, **hot),
                                      row.assign(cell_id="C0200", event_step=3, available_step=4, **hot)])
    out, warnings, _ = adapt.adapt(t.copy())
    assert out["scenario_catalog"].initial_ignition_cell.tolist() == ["C0200"]
    assert any("estimated" in w for w in warnings)


def test_too_large_grid_is_refused_clearly():
    t = make_tables()
    t["terrain"] = pd.DataFrame({"cell_id": [f"X{i}" for i in range(4900)], "x_m": [i % 70 * 100 for i in range(4900)],
                                 "y_m": [i // 70 * 100 for i in range(4900)]})
    with pytest.raises(ValueError, match="at most 64x64"):
        adapt.adapt(t)


def test_image_thermal_packets_survive_cleaning(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    from mm.detector import detect

    png = tmp_path / "thermal.png"
    img = Image.new("L", (64, 64), 0)
    img.paste(255, (10, 10, 14, 14))
    img.save(png)
    found = detect(png)
    packets = found["df"].assign(scenario_id="TEST_A")
    tables = make_tables()
    tables["thermal_packets"] = pd.concat([tables["thermal_packets"], packets], ignore_index=True)
    snap = build_snapshot(tables, "TEST_A", 6)
    assert (snap["thermal"].source_id == "IMG").sum() == len(packets) > 0
    assert not snap["report"]["unknown_thermal_units"]
