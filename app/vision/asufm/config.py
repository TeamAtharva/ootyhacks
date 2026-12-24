"""ASUFM configuration, verified from bronteee/fire-asufm.

Source: https://github.com/bronteee/fire-asufm
Commit: 688dda94dec9e3b22f149f2b9335d3b38fd2277f (2024-08-10), Apache-2.0.
Adapted from configs/asufm.py (get_asufm_12_configs / get_asfum_6_configs).

The upstream repo exposes both a 12-channel config used by the NDWS feature
list in data_utils.py and a 6-channel config that main.py actually passes to
the model.  This module makes both available without requiring ml_collections.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

# Canonical order from upstream data_utils.py::INPUT_FEATURES, identical to the
# channel order of the local Hugging Face NDWS zarr archive and app.vision.ndws.
INPUT_FEATURES = (
    "elevation",
    "th",
    "vs",
    "tmmn",
    "tmmx",
    "sph",
    "pr",
    "pdsi",
    "NDVI",
    "population",
    "erc",
    "PrevFireMask",
)

# The 6-feature subset used in upstream main.py, in the same canonical order.
SIX_FEATURES = (
    "elevation",
    "th",
    "sph",
    "pr",
    "NDVI",
    "PrevFireMask",
)


@dataclass(frozen=True)
class ASUFMConfig:
    """Configuration matching bronteee/fire-asufm configs/asufm.py."""

    image_size: int = 64
    patch_size: int = 4
    num_classes: int = 1
    in_chans: int = 12
    embed_dim: int = 96
    depths: tuple[int, ...] = (2, 2, 2, 2)
    num_heads: tuple[int, ...] = (3, 6, 12, 24)
    window_size: int = 8
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    qk_scale: float | None = None
    drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    attn_drop_rate: float = 0.0
    ape: bool = False
    patch_norm: bool = True
    use_checkpoint: bool = False
    mode: str = "swin"
    skip_num: int | str = 3
    operationaddatten: str = "+"
    spatial_attention: str = "1"
    final_upsample: str = "expand_first"
    focal: bool = True
    # Upstream SwinTransformerBlockFM defaults; BasicLayer does not override them.
    focal_level: int = 1
    focal_window: int = 3
    focal_factor: int = 2

    def to_dict(self) -> dict:
        out = asdict(self)
        out["depths"] = list(self.depths)
        out["num_heads"] = list(self.num_heads)
        return out


def get_asufm_12_configs() -> ASUFMConfig:
    """12-channel ASUFM config (configs/asufm.py::get_asufm_12_configs)."""
    return ASUFMConfig(in_chans=12, focal=True)


def get_asfum_6_configs() -> ASUFMConfig:
    """6-channel config from configs/asufm.py (function name typo is upstream's)."""
    return ASUFMConfig(in_chans=6, focal=True)


# Convenience alias with the typo fixed.
get_asufm_6_configs = get_asfum_6_configs
