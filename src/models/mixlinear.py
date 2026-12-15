"""MixLinear-Spec (ICLR 2026 mechanism transfer, pure PyTorch).

Mechanisms implemented:
  * Pixel-domain segmentation: non-overlapping segments (default 25 px) embedded
    as tokens, plus a lightweight positional encoding.
  * FFT-domain low-rank filtering: rFFT magnitude is passed through a learned
    low-rank spectral envelope (A (F,r) @ B (r,F), r=8); the filtered magnitude is
    recombined with the original phase and inverse-transformed — a learnable
    dual-domain filter that separates smooth continuum from line structure.
  * Dual-domain fusion: gated sum of the raw-pixel tokens and the low-pass
    filtered-spectrum tokens before the Transformer encoder.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .heads import AttnPoolHead, sincos_1d


class MixLinearSpec(nn.Module):
    def __init__(self, in_len=3450, seg=25, d_model=128, depth=4, heads=8,
                 mlp_ratio=4.0, dropout=0.0, fft_bins=256, rank=8, out_dim=19, **_):
        super().__init__()
        self.seg = seg
        self.n_seg = math.ceil(in_len / seg)
        self.pad = nn.ReplicationPad1d((0, self.n_seg * seg - in_len))
        self.in_len = in_len
        self.pixel_embed = nn.Linear(seg, d_model, bias=False)
        self.freq_embed = nn.Linear(seg, d_model, bias=False)
        F = in_len // 2 + 1
        self.F = min(fft_bins, F)
        self.A = nn.Parameter(torch.randn(self.F, rank) * 0.02)
        self.B = nn.Parameter(torch.randn(rank, self.F) * 0.02)
        self.fuse = nn.Parameter(torch.zeros(1))
        self.pos = nn.Parameter(
            torch.zeros(1, self.n_seg, d_model) + sincos_1d(self.n_seg, d_model),
            requires_grad=False)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=int(d_model * mlp_ratio),
            dropout=dropout, activation="gelu", batch_first=True, norm_first=False)
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(d_model)
        self.head = AttnPoolHead(d_model, out_dim, dropout=dropout)

    def forward(self, x, cov=None):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x = x[:, 0]
        z = torch.fft.rfft(x)                            # (B, F)
        mag = z.abs()[:, :self.F]
        filt = mag @ self.A @ self.B                     # low-rank envelope (B, F)
        zp = torch.cat([filt, torch.zeros(x.shape[0], z.shape[1] - self.F, device=z.device)], dim=1)
        phase = torch.angle(z)
        zf = torch.polar(zp.clamp_min(0) + 1e-6, phase)
        filtered = torch.fft.irfft(zf, n=self.in_len)    # (B, L)
        xp = self.pad(x).unfold(-1, self.seg, self.seg)
        xf = self.pad(filtered).unfold(-1, self.seg, self.seg)
        h = self.pixel_embed(xp) + torch.sigmoid(self.fuse) * self.freq_embed(xf)
        h = h + self.pos
        h = self.norm(self.blocks(h))
        return self.head(h)
