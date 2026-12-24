"""Held-out fold manifest and leakage-boundary tests for Mission 01 transfer (#20)."""
import numpy as np
import pandas as pd

from app.config import TEST_YEARS, TRAIN_YEARS, VAL_YEARS
from app.data.patches import PATCHES
from app.risk import biome_eval
from app.risk import tables
from app.risk import transfer
from app.risk.transfer import COLS


def test_fold_manifest_is_deterministic_and_held_out_isolation():
    a = biome_eval.fold_manifest()
    b = biome_eval.fold_manifest()
    assert a == b
    assert biome_eval.validate_manifest(a)
    assert len(a["folds"]) == len(PATCHES)
    for fold in a["folds"]:
        assert fold["held_out"] not in fold["train_patches"]
        assert set(fold["train_patches"]) | {fold["held_out"]} == set(PATCHES)


def test_split_years_are_ordered_and_disjoint():
    assert max(TRAIN_YEARS) < min(VAL_YEARS)
    assert max(VAL_YEARS) < min(TEST_YEARS)
    assert set(TRAIN_YEARS).isdisjoint(TEST_YEARS)
    assert set(VAL_YEARS).isdisjoint(TEST_YEARS)


def test_transfer_features_exclude_untransplantable_and_leaky_columns():
    forbidden = {"recent_near", "place_km", "doy"}
    assert set(COLS).isdisjoint(forbidden)
    assert "hist_rate" not in COLS  # added explicitly only in the "+ own history" rows


def test_transfer_fold_rng_is_independent_and_reproducible():
    for name in PATCHES:
        assert np.array_equal(transfer.fold_rng(name).random(5), transfer.fold_rng(name).random(5))
        assert transfer.fold_rng(name, 1).random(5).shape == (5,)
    assert not np.array_equal(transfer.fold_rng("nilgiris").random(5), transfer.fold_rng("kutai").random(5))


def test_lag_weather_uses_previous_day_only_and_drops_first_day():
    d1, d2 = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02")
    rows = {c: [1.0, 1.0, 2.0, 2.0] for c in tables.DAILY}
    rows.update({"date": [d1, d1, d2, d2], "row": [0, 1, 0, 1], "col": [0, 1, 0, 1],
                 "fire": [0, 0, 1, 0]})
    table = pd.DataFrame(rows)
    lagged = tables.lag_weather(table)
    assert len(lagged) == 2
    assert list(lagged["date"]) == [d2, d2]
    assert np.all(lagged[list(tables.DAILY)].to_numpy() == 1.0)
    assert list(lagged["fire"]) == [1, 0]
