"""SFSU NDWS U-Net architecture and weight loader (MIT-licensed baseline).

Architecture matches https://github.com/Tieahapani/Wildfire-Spread-Prediction-DeepLearning
(src/wfspread/models/unet.py) and the supplied ``unet.yaml`` /
``seed*.safetensors`` files (1,929,889 parameters). This is a next-day, 1 km,
US-only spread model. It is not a PS1 100 m / 10-minute tactical model.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn

from app.vision.sfsu_preprocessing import clean_features, to_inputs


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, in_ch: int, channels: list[int]):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)
        for out_ch in channels:
            self.blocks.append(ConvBlock(in_ch, out_ch))
            in_ch = out_ch

    def forward(self, x):
        skips = []
        for block in self.blocks:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        return x, skips


class Decoder(nn.Module):
    def __init__(self, channels: list[int]):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i in range(len(channels) - 1):
            in_ch, out_ch = channels[i], channels[i + 1]
            self.ups.append(nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2))
            self.blocks.append(ConvBlock(out_ch * 2, out_ch))

    def forward(self, x, skips):
        for up, block in zip(self.ups, self.blocks, strict=False):
            x = up(x)
            x = torch.cat([x, skips.pop()], dim=1)
            x = block(x)
        return x


class UNet(nn.Module):
    def __init__(self, in_ch: int = 13, enc_channels: list[int] | None = None,
                 bottleneck_ch: int = 256, dropout: float = 0.1):
        if enc_channels is None:
            enc_channels = [32, 64, 128]
        super().__init__()
        self.encoder = Encoder(in_ch, enc_channels)
        self.bottleneck = ConvBlock(enc_channels[-1], bottleneck_ch)
        self.dropout = nn.Dropout2d(dropout)
        self.decoder = Decoder([bottleneck_ch, *enc_channels[::-1]])
        self.head = nn.Conv2d(enc_channels[0], 1, kernel_size=1)

    def forward(self, x):
        x, skips = self.encoder(x)
        x = self.dropout(self.bottleneck(x))
        x = self.decoder(x, skips)
        return self.head(x).squeeze(1)


def read_unet_config(yaml_path) -> dict:
    """Read the simple key/value ``unet.yaml`` shipped with the weights.

    Uses PyYAML when installed, otherwise a tiny fallback for this fixed schema.
    """
    path = Path(yaml_path)
    text = path.read_text(encoding="utf-8")
    try:
        import yaml
        data = yaml.safe_load(text) or {}
        return dict(data.get("args") or {})
    except ImportError:
        pass
    args = {}
    for key, raw in re.findall(r"^\s*([a-z_]+):[ \t]*([^\s#][^\n#]*)", text, flags=re.M):
        raw = raw.strip()
        if raw.startswith("["):
            args[key] = ast.literal_eval(raw)
        else:
            try:
                args[key] = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                args[key] = raw.strip("'\"")
    return args


def load_model(weights_path, yaml_path, stats_path, device="cpu") -> tuple[UNet, dict]:
    """Load one supplied seed checkpoint and its training statistics."""
    from safetensors.torch import load_file

    args = read_unet_config(yaml_path)
    model = UNet(
        in_ch=int(args.get("in_ch", 13)),
        enc_channels=[int(c) for c in args.get("enc_channels", [32, 64, 128])],
        bottleneck_ch=int(args.get("bottleneck_ch", 256)),
        dropout=float(args.get("dropout", 0.1)),
    )
    state = load_file(str(weights_path), device="cpu")
    model.load_state_dict(state, strict=True)
    model.to(torch.device(device)).eval()
    stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    return model, stats


@torch.no_grad()
def predict_batch(model, raw: dict[str, np.ndarray], stats: dict, device="cpu") -> np.ndarray:
    """Return float32 probabilities (B, H, W) for raw NDWS feature arrays."""
    cleaned = clean_features({name: raw[name] for name in raw}, stats)
    inputs = to_inputs(cleaned)
    if inputs.ndim == 3:
        inputs = inputs[None]
    tensor = torch.from_numpy(inputs).to(torch.device(device))
    logits = model(tensor).float()
    return torch.sigmoid(logits).cpu().numpy().astype(np.float32)
