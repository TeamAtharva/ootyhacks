"""Reference predictions and paired damage scenarios using only the PS1 packet interface."""
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

DAMAGE = {
    "standard": dict(missing=.033, duplicate=.022, invalid=.01, extra_delay=0),
    "light": dict(missing=.30, duplicate=.15, invalid=.10, extra_delay=1),
    "heavy": dict(missing=.70, duplicate=.30, invalid=.20, extra_delay=3),
}


def sensor_baselines(features, burnable):
    """Persistence of detectable state, with an alternative distance-decay spread heuristic."""
    hot = (features.ev_max3.to_numpy() > .5) & burnable.ravel()
    seen = (features.ev_cum_strong.to_numpy() > 0) & burnable.ravel()
    frame = features[["cutoff_step", "cell_id"]].assign(
        burning_now=hot.astype(float), affected_now=seen.astype(float),
        new_affected_3=0., new_affected_6=0.)
    distance = frame.copy()
    if hot.any():
        d = distance_transform_edt(~hot.reshape(burnable.shape)).ravel()
        for horizon, scale in ((3, 1.), (6, 2.)):
            distance[f"new_affected_{horizon}"] = np.where(
                burnable.ravel() & ~seen, np.exp(-d / scale), 0.)
    return {"persistence": frame, "distance": distance}


def packets(trajectory, seed, level):
    import synthetic
    args = DAMAGE[level].copy()
    delay = args.pop("extra_delay")
    data = synthetic.degrade_sensors(trajectory, seed, **args)
    data["available_step"] += delay
    return data


def damage_tables(tables, truth, names, seed):
    """Regenerate *all* time steps so corrupting sensors does not discard intermediate packets."""
    import clean
    import synthetic
    history = tables["historical_transitions"]
    rule = synthetic.fit_spread_rule(history, sorted(history.scenario_id.unique())[::5])
    terrain = clean.clean_terrain(tables["terrain"]).sort_values("cell_id").reset_index(drop=True)
    weather, catalog = tables["weather_packets"], tables["scenario_catalog"]
    variants = {"light": [], "heavy": []}
    for name in names:
        fire_seed = 1000 * seed + int(name[3:])
        wx = clean.clean_weather(weather[weather.scenario_id == name])
        start = catalog.loc[catalog.scenario_id == name, "initial_ignition_cell"].iloc[0]
        full = synthetic.simulate_fire(rule, terrain, wx, start, max(synthetic.CUTOFFS) + 6, fire_seed)
        checkpoints = full[full.cutoff_step.isin(synthetic.CUTOFFS)]
        pd.testing.assert_frame_equal(checkpoints.reset_index(drop=True),
                                      truth[truth.scenario_id == name].reset_index(drop=True))
        original = tables["thermal_packets"]
        original = original[original.scenario_id == name]
        reference = packets(full, fire_seed, "standard")
        pd.testing.assert_frame_equal(reference.reset_index(drop=True),
                                      original[reference.columns].reset_index(drop=True),
                                      check_dtype=False, check_exact=True)
        for level, parts in variants.items():
            parts.append(packets(full, fire_seed, level))
    # Only test snapshots are requested for these variants. Preserve every non-thermal input.
    return {level: dict(tables, thermal_packets=pd.concat(parts, ignore_index=True))
            for level, parts in variants.items()}
