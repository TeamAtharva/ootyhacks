"""Preprocessing and channel order for the SFSU NDWS U-Net baseline.

Re-implemented in this isolated package from the MIT-licensed code
https://github.com/Tieahapani/Wildfire-Spread-Prediction-DeepLearning
(src/wfspread/data/{cleaning,channels}.py) so the supplied weights can be run
offline without installing the external project.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

ENVIRONMENTAL_FEATURES = (
    "NDVI", "elevation", "erc", "pdsi", "population", "pr",
    "sph", "th", "tmmn", "tmmx", "vs",
)
LOG_FEATURES = ("pr", "population")
SHARED_FILL_FEATURES = ("tmmn", "tmmx", "vs", "sph", "erc", "th")
PR_NEGATIVE_LIMIT_MM = -1.0
FIRE = 1
INPUT_FEATURES = (*ENVIRONMENTAL_FEATURES, "PrevFireMask")

NDWS_CHANNELS = (
    "elevation_m", "wind_dir_sin", "wind_dir_cos", "wind_speed_m_s",
    "temp_min_k", "temp_max_k", "humidity_kg_kg", "precip_mm",
    "drought_index", "ndvi", "population_per_km2", "energy_release", "prev_fire",
)
CH = {name: i for i, name in enumerate(NDWS_CHANNELS)}
SOURCE_FEATURE = {
    "elevation_m": "elevation",
    "wind_speed_m_s": "vs",
    "temp_min_k": "tmmn",
    "temp_max_k": "tmmx",
    "humidity_kg_kg": "sph",
    "precip_mm": "pr",
    "drought_index": "pdsi",
    "ndvi": "NDVI",
    "population_per_km2": "population",
    "energy_release": "erc",
}


def apply_missing_rules(features: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    cleaned = {name: np.array(array, dtype=np.float32) for name, array in features.items()}
    for name in ENVIRONMENTAL_FEATURES:
        if name in cleaned:
            cleaned[name][~np.isfinite(cleaned[name])] = np.nan
    shared_fill = np.logical_and.reduce([cleaned[name] == 0 for name in SHARED_FILL_FEATURES])
    for name in SHARED_FILL_FEATURES:
        cleaned[name][shared_fill] = np.nan
    cleaned["vs"][cleaned["vs"] < 0] = np.nan
    cleaned["sph"][cleaned["sph"] < 0] = np.nan
    cleaned["tmmn"][cleaned["tmmn"] <= 200] = np.nan
    cleaned["tmmx"][cleaned["tmmx"] <= 200] = np.nan
    cleaned["th"][(cleaned["th"] < 0) | (cleaned["th"] > 360)] = np.nan
    cleaned["erc"][cleaned["erc"] < 0] = np.nan
    pr = cleaned["pr"]
    pr[pr < PR_NEGATIVE_LIMIT_MM] = np.nan
    pr[pr < 0] = 0.0
    return cleaned


def apply_log_transforms(features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    for name in LOG_FEATURES:
        features[name] = np.log1p(features[name])
    return features


def apply_preprocessing(
    features: Mapping[str, np.ndarray], statistics: Mapping[str, Mapping[str, float]]
) -> dict[str, np.ndarray]:
    processed = {name: np.array(array, dtype=np.float32) for name, array in features.items()}
    for name, stats in statistics.items():
        values = processed[name]
        valid = np.isfinite(values)
        values[valid] = np.clip(values[valid], stats["lower"], stats["upper"])
        values[~valid] = stats["median"]
        processed[name] = (values - np.float32(stats["mean"])) / np.float32(stats["std"])
    return processed


def clean_features(
    features: Mapping[str, np.ndarray], statistics: Mapping[str, Mapping[str, float]]
) -> dict[str, np.ndarray]:
    """Missing-value rules, log1p, clip to training bounds, median fill, z-score."""
    return apply_preprocessing(apply_log_transforms(apply_missing_rules(features)), statistics)


def to_inputs(features: Mapping[str, np.ndarray]) -> np.ndarray:
    """Stack cleaned NDWS features into the 13 model channels, channel-first."""
    shape = np.shape(features["PrevFireMask"])
    inputs = np.empty((len(NDWS_CHANNELS), *shape), dtype=np.float32)
    for channel, name in SOURCE_FEATURE.items():
        inputs[CH[channel]] = features[name]
    radians = np.deg2rad(np.asarray(features["th"], dtype=np.float32))
    inputs[CH["wind_dir_sin"]] = np.nan_to_num(np.sin(radians), nan=0.0)
    inputs[CH["wind_dir_cos"]] = np.nan_to_num(np.cos(radians), nan=0.0)
    inputs[CH["prev_fire"]] = np.asarray(features["PrevFireMask"]) == FIRE
    return np.ascontiguousarray(np.moveaxis(inputs, 0, 1)) if len(shape) == 3 else inputs
