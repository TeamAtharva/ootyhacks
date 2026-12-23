"""SFSU U-Net architecture shape test (skips if torch/safetensors are missing)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.vision.sfsu_unet import UNet, read_unet_config  # noqa: E402


def test_unet_parameter_count_and_forward_shape():
    model = UNet(in_ch=13, enc_channels=[32, 64, 128], bottleneck_ch=256, dropout=0.1).eval()
    assert sum(p.numel() for p in model.parameters()) == 1_929_889
    with torch.no_grad():
        out = model(torch.zeros(2, 13, 64, 64))
    assert out.shape == (2, 64, 64)


@pytest.mark.parametrize("installed", [True, False])
def test_read_unet_config_yaml(tmp_path, monkeypatch, installed):
    if installed:
        pytest.importorskip("yaml")
    else:
        monkeypatch.setitem(sys.modules, "yaml", None)  # import yaml now raises ImportError
    cfg = tmp_path / "unet.yaml"
    cfg.write_text(
        "# comment\nname: unet\nargs:\n  in_ch: 13\n  enc_channels: [32, 64, 128]\n"
        "  bottleneck_ch: 256\n  dropout: 0.1\n",
        encoding="utf-8",
    )
    args = read_unet_config(cfg)
    assert args["in_ch"] == 13
    assert args["enc_channels"] == [32, 64, 128]
    assert args["bottleneck_ch"] == 256
    assert args["dropout"] == pytest.approx(0.1)
