"""ASUFM (Attention Swin U-Net with Focal Modulation) for local NDWS experiments.

Implemented from the paper and the Apache-2.0 reference code:
  B. Li and R. Rad, "Wildfire Spread Prediction in North America Using Satellite
  Imagery and Vision Transformer," 2024 IEEE CAI, pp. 1536-1541,
  doi: 10.1109/CAI59869.2024.00278.
  https://github.com/bronteee/fire-asufm (Apache-2.0).

This package is isolated external-dataset evidence for next-day 1 km NDWS tiles.
Nothing here is wired into PS1 replay, the API, the UI or the crew plan.
"""
from .config import (
    ASUFMConfig,
    INPUT_FEATURES,
    SIX_FEATURES,
    get_asfum_6_configs,
    get_asufm_12_configs,
    get_asufm_6_configs,
)
from .model import ASUFM

__all__ = [
    "ASUFM",
    "ASUFMConfig",
    "INPUT_FEATURES",
    "SIX_FEATURES",
    "get_asfum_6_configs",
    "get_asufm_6_configs",
    "get_asufm_12_configs",
]
