"""Pure-PyTorch re-implementation of SpecTE's supervised estimator.

Reference: docs/experiment/SpecTE/2_SpecTE/models/SpecTE_estimator.py
(timm ViT + 1D conv patch embedding + sin-cos positional encoding + mu/sigma
heads, trained with the PDPL heteroscedastic loss). `timm`,
`positional_encodings` and `mamba_ssm` are not installed here, so the small
module set is re-implemented with torch.nn primitives (numerically equivalent
for the supervised path).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _trunc_normal_(t, std=0.02):
    with torch.no_grad():
        t.normal_(0, std)


class PatchEmbed1D(nn.Module):
    def __init__(self, in_len: int, patch_size: int, dim: int):
        super().__init__()
        self.patch_size = int(patch_size)
        self.num_patches = int(math.ceil(in_len / patch_size))
        self.proj = nn.Conv1d(1, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        pad = (-x.shape[-1]) % self.patch_size
        if pad:
            x = F.pad(x, (0, pad))
        return self.proj(x).transpose(1, 2)


def sincos_1d(n: int, dim: int) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(0, dim, 2, dtype=torch.float32)
    div = torch.exp(-math.log(10000.0) * i / dim)
    pe = torch.zeros(n, dim)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class SpecTE(nn.Module):
    """SpecTE estimator: ViT-style encoder over 1D flux patches -> (mu, var).

    Defaults follow docs/experiment/SpecTE pretrain hyperparameters
    (patch=230, dim=160, depth=8, heads=16, mlp=4) with 19 regression outputs.
    """

    def __init__(self, in_len=3450, patch_size=230, dim=160, depth=8,
                 heads=16, mlp_ratio=4.0, dropout=0.0, out_dim=19, **_):
        super().__init__()
        self.in_len = in_len
        self.patch_embed = PatchEmbed1D(in_len, patch_size, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        _trunc_normal_(self.cls_token)
        self.pos_embed = nn.Parameter(
            sincos_1d(self.patch_embed.num_patches + 1, dim), requires_grad=False)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout, activation="gelu", batch_first=True, norm_first=False)
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.mu = nn.Linear(dim, out_dim)
        self.var = nn.Linear(dim, out_dim)
        nn.init.zeros_(self.mu.bias)
        nn.init.zeros_(self.var.bias)

    def forward(self, x: torch.Tensor, cov=None):
        b = x.shape[0]
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(b, -1, -1), x], dim=1) + self.pos_embed
        x = self.blocks(x)
        x = self.norm(x[:, 0])
        mu = self.mu(x)
        var = F.softplus(self.var(x)) + 1e-4
        return mu, var
