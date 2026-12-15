"""SST transfer (pure PyTorch): multi-scale long-short experts + router.

Reference: docs/experiment/SST (CIKM 2025; original needs mamba_ssm which is
NOT installed). Pure-PyTorch flavour: a long-context expert over coarse patches
(gated dilated convolutions, linear-complexity) captures the continuum, a
short-context expert over fine patches (Transformer) captures spectral lines; a
router pools both and produces per-expert gating weights for fusion.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .heads import AttnPoolHead, sincos_1d


class GatedConvBlock(nn.Module):
    def __init__(self, dim, kernel=3, dilation=1, dropout=0.0):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.conv = nn.Conv1d(dim, 2 * dim, kernel, padding=pad, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # (B, T, D)
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        a, b = y.chunk(2, dim=-1)
        return x + self.drop(a * torch.sigmoid(b))


class Expert(nn.Module):
    def __init__(self, patch_len, d_model, dropout, attention=False,
                 depth=2, heads=8, mlp_ratio=4.0):
        super().__init__()
        self.embed = nn.Linear(patch_len, d_model, bias=False)
        if attention:
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=heads,
                dim_feedforward=int(d_model * mlp_ratio), dropout=dropout,
                activation="gelu", batch_first=True, norm_first=False)
            self.enc = nn.TransformerEncoder(layer, num_layers=depth)
        else:
            self.enc = nn.ModuleList([GatedConvBlock(d_model, 3, d, dropout)
                                      for d in (1, 2, 4, 8)])
        self.attention = attention

    def forward(self, p):  # (B, N, P)
        h = self.embed(p)
        if self.attention:
            return self.enc(h)
        for blk in self.enc:
            h = blk(h)
        return h


class SSTNet(nn.Module):
    def __init__(self, in_len=3450, coarse_patch=115, fine_patch=25,
                 d_model=128, depth=2, heads=8, dropout=0.0, out_dim=19, **_):
        super().__init__()
        self.fine_patch = fine_patch
        self.coarse_patch = coarse_patch
        self.n_fine = math.ceil(in_len / fine_patch)
        self.n_coarse = math.ceil(in_len / coarse_patch)
        self.pad_f = nn.ReplicationPad1d((0, self.n_fine * fine_patch - in_len))
        self.pad_c = nn.ReplicationPad1d((0, self.n_coarse * coarse_patch - in_len))
        self.long_expert = Expert(coarse_patch, d_model, dropout, attention=False)
        self.short_expert = Expert(fine_patch, d_model, dropout, attention=True,
                                  depth=depth, heads=heads)
        self.pos_f = nn.Parameter(torch.zeros(1, self.n_fine, d_model)
                                  + sincos_1d(self.n_fine, d_model), requires_grad=False)
        self.pos_c = nn.Parameter(torch.zeros(1, self.n_coarse, d_model)
                                  + sincos_1d(self.n_coarse, d_model), requires_grad=False)
        self.router = nn.Sequential(
            nn.Linear(4 * d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 2))
        self.norm = nn.LayerNorm(d_model)
        self.head = AttnPoolHead(2 * d_model, out_dim, dropout=dropout)

    def forward(self, x, cov=None):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x = x[:, 0]
        p_f = self.pad_f(x).unfold(-1, self.fine_patch, self.fine_patch)
        p_c = self.pad_c(x).unfold(-1, self.coarse_patch, self.coarse_patch)
        hf = self.short_expert(p_f) + self.pos_f
        hc = self.long_expert(p_c) + self.pos_c
        hf, hc = self.norm(hf), self.norm(hc)
        pf = torch.cat([hf.mean(1), hf.amax(1)], -1)
        pc = torch.cat([hc.mean(1), hc.amax(1)], -1)
        gate = torch.softmax(self.router(torch.cat([pf, pc], -1)), -1)
        rep = (self.n_fine + self.n_coarse - 1) // self.n_coarse
        hc_up = hc.repeat_interleave(rep, dim=1)[:, :self.n_fine]
        h = torch.cat([gate[:, 0:1, None] * hf, gate[:, 1:2, None] * hc_up], dim=-1)
        return self.head(h)
