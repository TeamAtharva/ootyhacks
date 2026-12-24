"""Pure-PyTorch implementation of ASUFM.

Adapted from the Apache-2.0 reference code at
https://github.com/bronteee/fire-asufm (commit
688dda94dec9e3b22f149f2b9335d3b38fd2277f):
  model/asufm/{asufm,embedding,partitioning,attention,swin_block,encoder,
  decoder}.py, model/asufm/skipconnection/crossvit.py and
  model/focalnet/focalnet.py (FocalModulation).

Copyright Bronte Sihan Li, 2023/2024.  Licensed under the Apache License,
Version 2.0 (see LICENSE and NOTICE in this directory).

Modifications: replaced timm/einops/ml_collections dependencies with small
local helpers; kept the reference module/parameter layout so state_dict keys
match the upstream implementation; added input-size validation.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .config import ASUFMConfig, get_asufm_12_configs


def _to_2tuple(x):
    return x if isinstance(x, tuple) else (x, x)


def _trunc_normal_(tensor: torch.Tensor, mean: float = 0.0, std: float = 0.02) -> None:
    nn.init.trunc_normal_(tensor, mean=mean, std=std, a=-2.0 * std, b=2.0 * std)


class DropPath(nn.Module):
    """Stochastic depth per sample (same behaviour as timm's DropPath)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x * random_tensor / keep_prob


class PatchEmbed(nn.Module):
    """Image to patch embedding (Conv2d projection plus optional LayerNorm)."""

    def __init__(
        self,
        img_size=224,
        patch_size=4,
        in_chans=6,
        embed_dim=96,
        norm_layer=None,
    ):
        super().__init__()
        img_size = _to_2tuple(img_size)
        patch_size = _to_2tuple(patch_size)
        patches_resolution = [
            img_size[0] // patch_size[0],
            img_size[1] // patch_size[1],
        ]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H, W = x.shape
        if H != self.img_size[0] or W != self.img_size[1]:
            raise ValueError(
                f"Input image size ({H}*{W}) doesn't match model "
                f"({self.img_size[0]}*{self.img_size[1]})."
            )
        x = self.proj(x).flatten(2).transpose(1, 2)  # B, Ph*Pw, C
        if self.norm is not None:
            x = self.norm(x)
        return x


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """(B, H, W, C) -> (num_windows*B, window_size, window_size, C)."""
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = (
        x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    )
    return windows


def window_reverse(
    windows: torch.Tensor, window_size: int, H: int, W: int
) -> torch.Tensor:
    """(num_windows*B, window_size, window_size, C) -> (B, H, W, C)."""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(
        B, H // window_size, W // window_size, window_size, window_size, -1
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class WindowAttention(nn.Module):
    """Window multi-head self attention with relative position bias."""

    def __init__(
        self,
        dim,
        window_size,
        num_heads,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = _to_2tuple(window_size)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(
                (2 * self.window_size[0] - 1) * (2 * self.window_size[1] - 1),
                num_heads,
            )
        )

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        _trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, mask=None):
        B_, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B_, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1,
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(
                1
            ).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn


class FocalModulation(nn.Module):
    """Focal Modulation from fire-asufm/model/focalnet/focalnet.py."""

    def __init__(
        self,
        dim,
        focal_window,
        focal_level,
        focal_factor=2,
        bias=True,
        proj_drop=0.0,
        use_postln_in_modulation=False,
        normalize_modulator=False,
    ):
        super().__init__()
        self.dim = dim
        self.focal_window = focal_window
        self.focal_level = focal_level
        self.focal_factor = focal_factor
        self.use_postln_in_modulation = use_postln_in_modulation
        self.normalize_modulator = normalize_modulator

        self.f = nn.Linear(dim, 2 * dim + (self.focal_level + 1), bias=bias)
        self.h = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=bias)
        self.act = nn.GELU()
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.focal_layers = nn.ModuleList()

        self.kernel_sizes = []
        for k in range(self.focal_level):
            kernel_size = self.focal_factor * k + self.focal_window
            self.focal_layers.append(
                nn.Sequential(
                    nn.Conv2d(
                        dim,
                        dim,
                        kernel_size=kernel_size,
                        stride=1,
                        groups=dim,
                        padding=kernel_size // 2,
                        bias=False,
                    ),
                    nn.GELU(),
                )
            )
            self.kernel_sizes.append(kernel_size)
        if self.use_postln_in_modulation:
            self.ln = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, H, W, C)."""
        C = x.shape[-1]
        x = self.f(x).permute(0, 3, 1, 2).contiguous()
        q, ctx, gates = torch.split(x, (C, C, self.focal_level + 1), 1)

        ctx_all = 0
        for level in range(self.focal_level):
            ctx = self.focal_layers[level](ctx)
            ctx_all = ctx_all + ctx * gates[:, level : level + 1]
        ctx_global = self.act(ctx.mean(2, keepdim=True).mean(3, keepdim=True))
        ctx_all = ctx_all + ctx_global * gates[:, self.focal_level :]

        if self.normalize_modulator:
            ctx_all = ctx_all / (self.focal_level + 1)

        modulator = self.h(ctx_all)
        x_out = q * modulator
        x_out = x_out.permute(0, 2, 3, 1).contiguous()
        if self.use_postln_in_modulation:
            x_out = self.ln(x_out)
        x_out = self.proj(x_out)
        x_out = self.proj_drop(x_out)
        return x_out


class SwinTransformerBlock(nn.Module):
    """Swin block with optional Focal Modulation (paper Eqs. 2-7).

    ``focal`` activates modulation in forward.  ``build_modulation`` controls
    whether the modulation module exists; upstream fire-asufm constructs it
    (unused) in decoder blocks when the global config has focal=True, which
    explains the reported ~35.1M parameter count.
    """

    def __init__(
        self,
        dim,
        input_resolution,
        num_heads,
        window_size=7,
        shift_size=0,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        operation="+",
        focal=False,
        focal_window=3,
        focal_level=1,
        focal_factor=2,
        build_modulation=None,
        use_postln_in_modulation=False,
        normalize_modulator=False,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = tuple(input_resolution)
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.operation = operation
        self.focal = focal
        self.focal_window = focal_window
        self.focal_level = focal_level
        if min(self.input_resolution) <= self.window_size:
            # Upstream does not partition windows larger than the feature map.
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must be < window_size"

        self.norm1 = norm_layer(dim)
        if build_modulation is None:
            build_modulation = focal
        if build_modulation:
            self.modulation = FocalModulation(
                dim,
                proj_drop=drop,
                focal_window=focal_window,
                focal_level=focal_level,
                focal_factor=focal_factor,
                use_postln_in_modulation=use_postln_in_modulation,
                normalize_modulator=normalize_modulator,
            )
        self.attn = WindowAttention(
            dim,
            window_size=_to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = DropPath(drop_path)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        if self.shift_size > 0:
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            w_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(
                attn_mask == 0, 0.0
            )
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x: torch.Tensor, y=None):
        H, W = self.input_resolution
        B, L, C = x.shape
        if L != H * W:
            raise ValueError(f"input feature has wrong size: {L} != {H}*{W}")

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)
        if self.focal:
            x = self.modulation(x)
            x = self.norm1(x)

        if self.shift_size > 0:
            shifted_x = torch.roll(
                x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)
            )
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        attn_windows, attention = self.attn(x_windows, mask=self.attn_mask)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)
        if self.shift_size > 0:
            x = torch.roll(
                shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2)
            )
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        if y is not None and y[0] == "decoder" and y[1] is not None:
            if self.operation == "+":
                attention = attention + y[1]
            elif self.operation == "mul":
                attention = torch.mul(attention, y[1])
        return x, attention


class BasicLayer(nn.Module):
    """One encoder stage: Swin blocks plus optional patch merging."""

    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        operation="+",
        focal=False,
        focal_window=3,
        focal_level=1,
        focal_factor=2,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = tuple(input_resolution)
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.operation = operation
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=(
                        drop_path[i] if isinstance(drop_path, list) else drop_path
                    ),
                    norm_layer=norm_layer,
                    operation=self.operation,
                    focal=focal,
                    focal_window=focal_window,
                    focal_level=focal_level,
                    focal_factor=focal_factor,
                    build_modulation=focal,
                )
                for i in range(depth)
            ]
        )
        self.downsample = (
            downsample(input_resolution, dim=dim, norm_layer=norm_layer)
            if downsample is not None
            else None
        )

    def forward(self, x, y=None):
        attention = None
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                x, attention = torch_checkpoint(
                    lambda z, blk=blk: blk(z, y), x, use_reentrant=False
                )
            else:
                x, attention = blk(x, y)
        if self.downsample is not None:
            x = self.downsample(x)
        return x, attention


class PatchMerging(nn.Module):
    """Concatenate 2x2 patches and project 4C -> 2C."""

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = tuple(input_resolution)
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."
        x = x.view(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, -1, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        embed_dim,
        depths,
        num_heads,
        window_size,
        mlp_ratio,
        qkv_bias,
        qk_scale,
        drop_rate,
        attn_drop_rate,
        norm_layer,
        use_checkpoint,
        img_size,
        patch_size,
        in_chans,
        drop_path_rate=0.1,
        patch_norm=True,
        focal=False,
        focal_window=3,
        focal_level=1,
        focal_factor=2,
    ):
        super().__init__()
        self.patch_norm = patch_norm
        self.num_layers = len(depths)
        self.mlp_ratio = mlp_ratio
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.norm = norm_layer(self.num_features)
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,
        )
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            self.layers.append(
                BasicLayer(
                    dim=int(embed_dim * 2**i_layer),
                    input_resolution=(
                        patches_resolution[0] // (2**i_layer),
                        patches_resolution[1] // (2**i_layer),
                    ),
                    depth=depths[i_layer],
                    num_heads=num_heads[i_layer],
                    window_size=window_size,
                    mlp_ratio=self.mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                    norm_layer=norm_layer,
                    downsample=(
                        PatchMerging if (i_layer < self.num_layers - 1) else None
                    ),
                    use_checkpoint=use_checkpoint,
                    focal=focal,
                    focal_window=focal_window,
                    focal_level=focal_level,
                    focal_factor=focal_factor,
                )
            )
        self.pos_drop = nn.Dropout(p=drop_rate)

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.pos_drop(x)
        x_downsample = []
        x_attention_encoder = []
        for layer in self.layers:
            x_downsample.append(x)
            x, attention = layer(x, ["encoder"])
            x_attention_encoder.append(attention)
        x = self.norm(x)
        return x, x_downsample, x_attention_encoder


class PatchExpand(nn.Module):
    """Upsample 2x: Linear C -> 2C then pixel-rearrange to C/2."""

    def __init__(self, input_resolution, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = tuple(input_resolution)
        self.dim = dim
        self.expand = (
            nn.Linear(dim, 2 * dim, bias=False) if dim_scale == 2 else nn.Identity()
        )
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x, y=None):
        H, W = self.input_resolution
        x = self.expand(x)
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        hidden = C // 4
        x = x.view(B, H, W, 2, 2, hidden)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H * 2 * W * 2, hidden)
        x = self.norm(x)
        return x


class FinalPatchExpand_X4(nn.Module):
    """Upsample 4x: Linear C -> 16C then pixel-rearrange to C."""

    def __init__(self, input_resolution, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = tuple(input_resolution)
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(dim, 16 * dim, bias=False)
        self.output_dim = dim
        self.norm = norm_layer(self.output_dim)

    def forward(self, x):
        H, W = self.input_resolution
        x = self.expand(x)
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        s = self.dim_scale
        hidden = C // (s**2)
        x = x.view(B, H, W, s, s, hidden)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, -1, self.output_dim)
        x = self.norm(x)
        return x


# --- Optional cross-contextual attention block from the reference repo ------
class _CrossAttention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head**-0.5
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim), nn.Dropout(dropout)
        )

    def _heads(self, t):
        b, n, d = t.shape
        return t.view(b, n, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x, context=None, kv_include_self=False):
        context = x if context is None else context
        if kv_include_self:
            context = torch.cat((x, context), dim=1)
        q = self._heads(self.to_q(x))
        k, v = (self._heads(t) for t in self.to_kv(context).chunk(2, dim=-1))
        attn = self.attend((q @ k.transpose(-2, -1)) * self.scale)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        return self.to_out(out)


class _PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class _ProjectInOut(nn.Module):
    def __init__(self, dim_in, dim_out, fn):
        super().__init__()
        self.fn = fn
        need = dim_in != dim_out
        self.project_in = nn.Linear(dim_in, dim_out) if need else nn.Identity()
        self.project_out = nn.Linear(dim_out, dim_in) if need else nn.Identity()

    def forward(self, x, *args, **kwargs):
        return self.project_out(self.fn(self.project_in(x), *args, **kwargs))


class CrossTransformer(nn.Module):
    """Simplified copy of fire-asufm/model/asufm/skipconnection/crossvit.py."""

    def __init__(self, sm_dim, lg_dim, depth, heads, dim_head, dropout):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        _ProjectInOut(
                            sm_dim,
                            lg_dim,
                            _PreNorm(
                                lg_dim,
                                _CrossAttention(
                                    lg_dim,
                                    heads=heads,
                                    dim_head=dim_head,
                                    dropout=dropout,
                                ),
                            ),
                        ),
                        _ProjectInOut(
                            lg_dim,
                            sm_dim,
                            _PreNorm(
                                sm_dim,
                                _CrossAttention(
                                    sm_dim,
                                    heads=heads,
                                    dim_head=dim_head,
                                    dropout=dropout,
                                ),
                            ),
                        ),
                    ]
                )
            )

    def forward(self, sm_tokens, lg_tokens):
        (sm_cls, sm_patch_tokens), (lg_cls, lg_patch_tokens) = map(
            lambda t: (torch.mean(t, 1, True), t[:, 1:]), (sm_tokens, lg_tokens)
        )
        for sm_attend_lg, lg_attend_sm in self.layers:
            sm_cls = (
                sm_attend_lg(sm_cls, context=lg_patch_tokens, kv_include_self=True)
                + sm_cls
            )
            lg_cls = (
                lg_attend_sm(lg_cls, context=sm_patch_tokens, kv_include_self=True)
                + lg_cls
            )
        sm_tokens = torch.cat((sm_cls, sm_patch_tokens), dim=1)
        lg_tokens = torch.cat((lg_cls, lg_patch_tokens), dim=1)
        return sm_tokens, lg_tokens


class BasicLayer_up(nn.Module):
    """One decoder stage: Swin blocks (no active FM) plus optional PatchExpand."""

    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        upsample=None,
        use_checkpoint=False,
        operation="+",
        focal=False,
        focal_window=3,
        focal_level=1,
        focal_factor=2,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = tuple(input_resolution)
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.operation = operation
        # Reference: decoder blocks never activate focal modulation, but when
        # the global config has focal=True they are built with the FM module
        # present (unused), matching upstream state_dict/parameter count.
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=(
                        drop_path[i] if isinstance(drop_path, list) else drop_path
                    ),
                    norm_layer=norm_layer,
                    operation=self.operation,
                    focal=False,
                    focal_window=focal_window,
                    focal_level=focal_level,
                    focal_factor=focal_factor,
                    build_modulation=focal,
                )
                for i in range(depth)
            ]
        )
        self.upsample = (
            PatchExpand(
                input_resolution, dim=dim, dim_scale=2, norm_layer=norm_layer
            )
            if upsample is not None
            else None
        )

    def forward(self, x, y):
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                x = torch_checkpoint(
                    lambda z, blk=blk: blk(z, ["decoder", y])[0],
                    x,
                    use_reentrant=False,
                )
            else:
                x, _ = blk(x, ["decoder", y])
        if self.upsample is not None:
            x = self.upsample(x, None)
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        embed_dim,
        depths,
        num_heads,
        window_size,
        mlp_ratio,
        img_size,
        qkv_bias,
        qk_scale,
        drop_rate,
        attn_drop_rate,
        norm_layer,
        use_checkpoint,
        num_layers,
        patch_size=4,
        drop_path_rate=0.1,
        patch_norm=True,
        final_upsample="expand_first",
        num_classes=1,
        args: ASUFMConfig | None = None,
        focal=False,
        focal_window=3,
        focal_level=1,
        focal_factor=2,
    ):
        super().__init__()
        if args is None:
            args = get_asufm_12_configs()
        self.patch_norm = patch_norm
        self.num_layers = num_layers
        self.mlp_ratio = mlp_ratio
        self.final_upsample = final_upsample
        self.num_classes = num_classes
        self.mode = args.mode
        self.skip_num = args.skip_num
        self.operation = args.operationaddatten
        self.add_attention = args.spatial_attention
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.embed_dim = embed_dim
        self.focal = focal

        self.patches_resolution = [
            img_size // patch_size,
            img_size // patch_size,
        ]

        if self.mode == "cross_contextual_attention":
            self.Crossvit_layer = nn.ModuleList()
            for i in range(self.num_layers - 1):
                self.Crossvit_layer.append(
                    CrossTransformer(
                        sm_dim=embed_dim * 2**i,
                        lg_dim=embed_dim * 2**i,
                        depth=2,
                        heads=8,
                        dim_head=64,
                        dropout=drop_rate,
                    )
                )

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers_up = nn.ModuleList()
        self.concat_back_dim = nn.ModuleList()
        for i_layer in range(self.num_layers):
            concat_linear = (
                nn.Linear(
                    2 * int(embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                    int(embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                )
                if i_layer > 0
                else nn.Identity()
            )
            if i_layer == 0:
                layer_up = PatchExpand(
                    input_resolution=(
                        self.patches_resolution[0]
                        // (2 ** (self.num_layers - 1 - i_layer)),
                        self.patches_resolution[1]
                        // (2 ** (self.num_layers - 1 - i_layer)),
                    ),
                    dim=int(embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                    dim_scale=2,
                    norm_layer=norm_layer,
                )
            else:
                layer_up = BasicLayer_up(
                    dim=int(embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                    input_resolution=(
                        self.patches_resolution[0]
                        // (2 ** (self.num_layers - 1 - i_layer)),
                        self.patches_resolution[1]
                        // (2 ** (self.num_layers - 1 - i_layer)),
                    ),
                    depth=depths[(self.num_layers - 1 - i_layer)],
                    num_heads=num_heads[(self.num_layers - 1 - i_layer)],
                    window_size=window_size,
                    mlp_ratio=self.mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[
                        sum(depths[: (self.num_layers - 1 - i_layer)]) : sum(
                            depths[: (self.num_layers - 1 - i_layer) + 1]
                        )
                    ],
                    norm_layer=norm_layer,
                    upsample=PatchExpand if (i_layer < self.num_layers - 1) else None,
                    use_checkpoint=use_checkpoint,
                    operation=self.operation,
                    focal=self.focal,
                    focal_window=focal_window,
                    focal_level=focal_level,
                    focal_factor=focal_factor,
                )
            self.layers_up.append(layer_up)
            self.concat_back_dim.append(concat_linear)

        # Upstream creates both norm (unused) and norm_up (used).
        self.norm = norm_layer(self.num_features)
        self.norm_up = norm_layer(self.embed_dim)
        if self.final_upsample == "expand_first":
            self.up = FinalPatchExpand_X4(
                input_resolution=(img_size // patch_size, img_size // patch_size),
                dim_scale=4,
                dim=embed_dim,
            )
            self.output = nn.Conv2d(
                in_channels=embed_dim,
                out_channels=self.num_classes,
                kernel_size=1,
                bias=False,
            )

    def up_x4(self, x: torch.Tensor) -> torch.Tensor:
        H, W = self.patches_resolution
        B, L, C = x.shape
        assert L == H * W, "input features has wrong size"
        if self.final_upsample == "expand_first":
            x = self.up(x)
            x = x.view(B, 4 * H, 4 * W, -1)
            x = x.permute(0, 3, 1, 2)
            x = self.output(x)
        return x

    def forward(self, x, x_downsample, x_attention_encoder):
        if self.mode not in ("swin", "cross_contextual_attention"):
            raise ValueError(f"unsupported decoder mode {self.mode!r}")
        for inx, layer_up in enumerate(self.layers_up):
            if inx == 0:
                if self.add_attention == "1":
                    x = layer_up(x, x_attention_encoder[3 - inx])
                else:
                    x = layer_up(x, None)
                continue

            if self.mode == "swin":
                x = torch.cat([x, x_downsample[3 - inx]], -1)
                x = self.concat_back_dim[inx](x)
                if self.add_attention == "1":
                    # Kept identical to upstream (including the int-vs-str
                    # skip_num comparisons: configs set int 3, so the else
                    # branch is taken and attention maps are not injected).
                    if self.skip_num == "1" and inx == 1:
                        x = torch.cat([x, x_downsample[3 - inx]], -1)
                        x = self.concat_back_dim[inx](x)
                        x = layer_up(x, x_attention_encoder[3 - inx])
                    elif self.skip_num == "2" and inx in [1, 2]:
                        x = torch.cat([x, x_downsample[3 - inx]], -1)
                        x = self.concat_back_dim[inx](x)
                        x = layer_up(x, x_attention_encoder[3 - inx])
                    elif self.skip_num == "3":
                        x = torch.cat([x, x_downsample[3 - inx]], -1)
                        x = self.concat_back_dim[inx](x)
                        x = layer_up(x, x_attention_encoder[3 - inx])
                    else:
                        x = torch.cat([x, x_downsample[3 - inx]], -1)
                        x = self.concat_back_dim[inx](x)
                        x = layer_up(x, None)
                else:
                    x = layer_up(x, None)
            else:  # cross_contextual_attention
                y = self.Crossvit_layer[3 - inx]
                if self.skip_num == "1" and inx == 1:
                    a, b = y(x, x_downsample[3 - inx])
                    x = self.concat_back_dim[inx](torch.cat([a, b], -1))
                elif self.skip_num == "2" and inx in [1, 2]:
                    a, b = y(x, x_downsample[3 - inx])
                    x = self.concat_back_dim[inx](torch.cat([a, b], -1))
                elif self.skip_num == "3":
                    a, b = y(x, x_downsample[3 - inx])
                    x = self.concat_back_dim[inx](torch.cat([a, b], -1))
                else:
                    x = torch.cat([x, x_downsample[3 - inx]], -1)
                    x = self.concat_back_dim[inx](x)
                if self.add_attention == "1":
                    x = layer_up(x, x_attention_encoder[3 - inx])
                else:
                    x = layer_up(x, None)

        x = self.norm_up(x)
        x = self.up_x4(x)
        return x


class ASUFM(nn.Module):
    """Attention Swin U-Net with Focal Modulation (single-channel logit output)."""

    def __init__(self, config: ASUFMConfig | None = None, num_classes: int = 1):
        super().__init__()
        if config is None:
            config = get_asufm_12_configs()
        self.config = config
        self.n_channels = config.in_chans
        self.n_classes = num_classes
        self.img_size = config.image_size
        self.patch_size = config.patch_size
        self.in_chans = config.in_chans
        self.embed_dim = config.embed_dim
        self.depths = config.depths
        self.num_heads = config.num_heads
        self.window_size = config.window_size
        self.mlp_ratio = config.mlp_ratio
        self.qkv_bias = config.qkv_bias
        self.qk_scale = config.qk_scale
        self.drop_rate = config.drop_rate
        self.drop_path_rate = config.drop_path_rate
        self.focal = config.focal
        self.attn_drop_rate = config.attn_drop_rate
        self.ape = config.ape
        self.patch_norm = config.patch_norm
        self.use_checkpoint = config.use_checkpoint
        self.num_classes = num_classes
        self.num_layers = len(self.depths)
        self.num_features = int(self.embed_dim * 2 ** (self.num_layers - 1))
        self.num_features_up = int(self.embed_dim * 2)
        self.mode = config.mode
        self.skip_num = config.skip_num
        self.operation = config.operationaddatten
        self.add_attention = config.spatial_attention
        self.final_upsample = "expand_first"
        self.norm_layer = nn.LayerNorm

        # Kept for state_dict/parameter-count fidelity with the reference repo:
        # upstream assigns self.in_chans = config.patch_size before building
        # this unused module, then Encoder builds its own with the real
        # in_chans.  The dead module therefore has in_chans == patch_size.
        self.patch_embed = PatchEmbed(
            img_size=self.img_size,
            patch_size=self.patch_size,
            in_chans=self.patch_size,
            embed_dim=self.embed_dim,
            norm_layer=nn.LayerNorm if self.patch_norm else None,
        )
        self.num_patches = self.patch_embed.num_patches
        self.patches_resolution = self.patch_embed.patches_resolution

        self.encoder = Encoder(
            embed_dim=self.embed_dim,
            depths=self.depths,
            num_heads=self.num_heads,
            window_size=self.window_size,
            mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias,
            qk_scale=self.qk_scale,
            drop_rate=self.drop_rate,
            attn_drop_rate=self.attn_drop_rate,
            norm_layer=self.norm_layer,
            use_checkpoint=self.use_checkpoint,
            img_size=self.img_size,
            patch_size=self.patch_size,
            in_chans=config.in_chans,
            drop_path_rate=self.drop_path_rate,
            patch_norm=self.patch_norm,
            focal=self.focal,
            focal_window=config.focal_window,
            focal_level=config.focal_level,
            focal_factor=config.focal_factor,
        )
        self.decoder = Decoder(
            embed_dim=self.embed_dim,
            depths=self.depths,
            num_heads=self.num_heads,
            img_size=self.img_size,
            window_size=self.window_size,
            mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias,
            qk_scale=self.qk_scale,
            drop_rate=self.drop_rate,
            attn_drop_rate=self.attn_drop_rate,
            norm_layer=self.norm_layer,
            use_checkpoint=self.use_checkpoint,
            num_layers=self.num_layers,
            patch_size=self.patch_size,
            drop_path_rate=self.drop_path_rate,
            patch_norm=self.patch_norm,
            final_upsample="expand_first",
            num_classes=self.num_classes,
            args=config,
            focal=self.focal,
            focal_window=config.focal_window,
            focal_level=config.focal_level,
            focal_factor=config.focal_factor,
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            _trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, x_downsample, x_attention_encoder = self.encoder(x)
        x = self.decoder(x, x_downsample, x_attention_encoder)
        return x
