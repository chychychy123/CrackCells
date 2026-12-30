"""Pure PyTorch binary segmenters for paired 224 x 224 experiments.

build(name, support)(x) returns (pixel_logits, presence_logits_or_None,
pixel_logits), matching model.Net modes 0 and 4. Only the first tensor is
needed for inference. No external weights or model libraries are used.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


def _support_head(channels, enabled):
    # Draw the same weights in both arms, even when discarding the layer.
    # This keeps the random stream aligned for stochastic depth and dropout.
    head = nn.Conv2d(channels, 1, 1)
    return head if enabled else None


def _pair(cin, cout):
    layers = []
    for width in (cin, cout):
        layers.extend((nn.Conv2d(width, cout, 3, padding=1, bias=False),
                       nn.BatchNorm2d(cout), nn.ReLU(inplace=True)))
    return nn.Sequential(*layers)


class PlainUNet(nn.Module):
    """Four pooling levels, concatenative skips, no residual blocks."""

    def __init__(self, support):
        super().__init__()
        widths = (32, 64, 128, 256, 512)
        self.encoder = nn.ModuleList(
            _pair(i, j) for i, j in zip((3,) + widths[:-1], widths)
        )
        up_widths = widths[-2::-1]
        self.up = nn.ModuleList(nn.ConvTranspose2d(2*c, c, 2, 2) for c in up_widths)
        self.decoder = nn.ModuleList(_pair(2*c, c) for c in up_widths)
        self.out = nn.Conv2d(widths[0], 1, 1)
        self.support = _support_head(widths[2], support)

    def forward(self, x):
        skips = []
        for level, block in enumerate(self.encoder):
            if level:
                x = F.max_pool2d(x, 2)
            x = block(x)
            if level < 4:
                skips.append(x)
        q = None
        for i, (up, block, skip) in enumerate(zip(self.up, self.decoder, reversed(skips))):
            x = block(torch.cat((skip, up(x)), dim=1))
            if i == 1 and self.support is not None:  # stride 4
                q = self.support(x).float()
        z = self.out(x).float()
        return z, q, z


def _nchw(x):
    return x.permute(0, 3, 1, 2)


def _nhwc(x):
    return x.permute(0, 2, 3, 1)


class EfficientAttention(nn.Module):
    """MiT spatial reduction on keys and values only. Input shape B,H,W,C."""

    def __init__(self, channels, heads, reduction):
        super().__init__()
        self.heads = heads
        self.dim = channels // heads
        self.query = nn.Linear(channels, channels)
        self.kv = nn.Linear(channels, 2 * channels)
        self.project = nn.Linear(channels, channels)
        self.reduce = None
        if reduction > 1:
            self.reduce = nn.Conv2d(channels, channels, reduction, stride=reduction)
            self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        b, h, w, c = x.shape
        q = self.query(x).reshape(b, h*w, self.heads, self.dim).transpose(1, 2)
        if self.reduce is not None:
            x = self.norm(_nhwc(self.reduce(_nchw(x))))
        kv = self.kv(x).reshape(b, -1, 2, self.heads, self.dim)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        result = F.scaled_dot_product_attention(q, k, v)
        return self.project(result.transpose(1, 2).reshape(b, h, w, c))


class MiTBlock(nn.Module):
    def __init__(self, channels, heads, reduction, drop_path):
        super().__init__()
        self.drop_path = drop_path
        self.norm1 = nn.LayerNorm(channels, eps=1e-6)
        self.attn = EfficientAttention(channels, heads, reduction)
        self.norm2 = nn.LayerNorm(channels, eps=1e-6)
        hidden = 4 * channels
        self.expand = nn.Linear(channels, hidden)
        self.spatial = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.contract = nn.Linear(hidden, channels)

    def _drop(self, x):
        if not self.training or self.drop_path == 0:
            return x
        # One independently sampled residual multiplier per image and branch.
        return x * F.dropout(x.new_ones((x.shape[0], 1, 1, 1)), p=self.drop_path)

    def forward(self, x):
        x = x + self._drop(self.attn(self.norm1(x)))
        y = self.expand(self.norm2(x))
        y = F.gelu(_nhwc(self.spatial(_nchw(y))))
        return x + self._drop(self.contract(y))


class MiTStage(nn.Module):
    def __init__(self, stage, cin, channels, heads, reduction):
        super().__init__()
        kernel, stride = (7, 4) if stage == 0 else (3, 2)
        self.embed = nn.Conv2d(cin, channels, kernel, stride, padding=kernel // 2)
        self.blocks = nn.Sequential(
            nn.LayerNorm(channels),
            MiTBlock(channels, heads, reduction, 0.1 * (2*stage) / 7),
            MiTBlock(channels, heads, reduction, 0.1 * (2*stage+1) / 7),
            nn.LayerNorm(channels, eps=1e-6),
        )

    def forward(self, x):
        return self.blocks(_nhwc(self.embed(x)))


def _init_mit(layer):
    if isinstance(layer, nn.Linear):
        nn.init.trunc_normal_(layer.weight, std=0.02)
        nn.init.zeros_(layer.bias)
    elif isinstance(layer, nn.Conv2d):
        fan_out = math.prod(layer.kernel_size) * layer.out_channels // layer.groups
        nn.init.normal_(layer.weight, std=math.sqrt(2 / fan_out))
        nn.init.zeros_(layer.bias)


def _resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class SegFormerB0(nn.Module):
    """MiT-B0 and a multi-scale all-MLP decoder with one binary logit."""

    def __init__(self, support):
        super().__init__()
        widths = (32, 64, 160, 256)
        heads = (1, 2, 5, 8)
        reductions = (8, 4, 2, 1)
        self.encoder = nn.ModuleList(
            MiTStage(i, widths[i-1] if i else 3, c, heads[i], reductions[i])
            for i, c in enumerate(widths)
        )
        self.encoder.apply(_init_mit)
        self.projections = nn.ModuleList(nn.Linear(c, 256) for c in widths)
        self.fuse = nn.Sequential(nn.Conv2d(1024, 256, 1, bias=False),
                                  nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.dropout = nn.Dropout2d(p=0.1)
        self.out = nn.Conv2d(256, 1, 1)
        self.support = _support_head(256, support)

    def forward(self, x):
        size = x.shape[-2:]
        features = []
        for stage, project in zip(self.encoder, self.projections):
            y = stage(x)
            x = _nchw(y)
            f = _nchw(project(y))
            if features:
                f = _resize(f, features[0].shape[-2:])
            features.append(f)
        fused = self.fuse(torch.cat(features[::-1], dim=1))
        q = self.support(fused).float() if self.support is not None else None
        z = _resize(self.out(self.dropout(fused)).float(), size)
        return z, q, z


def build(name, support=False):
    """Inputs are three-channel images, with H,W divisible by 32."""
    if name == "plain":
        return PlainUNet(support)
    if name == "mit":
        return SegFormerB0(support)
    raise ValueError(f"Unknown backbone {name!r}")
