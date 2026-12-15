"""TimeMixer transfer: decomposable multi-scale mixing.

Reference: docs/experiment/TimeMixer/models/TimeMixer.py (ICLR 2024).
Multi-scale inputs via average pooling; per block: moving-average series
decomposition into season/trend, bottom-up season mixing (fine->coarse linear),
top-down trend mixing (coarse->fine linear), residual MLP. Regression head
replaces the forecasting FlattenHead. channel_independence=1 flavour (single
spectral channel).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heads import AttnPoolHead


class MovingAvgDecomp(nn.Module):
    def __init__(self, kernel):
        super().__init__()
        self.kernel = kernel

    def forward(self, x):  # (B, T, D)
        k = min(self.kernel, x.shape[1])
        if k % 2 == 0:
            k -= 1
        trend = F.avg_pool1d(x.transpose(1, 2), k, stride=1, padding=k // 2,
                             count_include_pad=False).transpose(1, 2)
        return x - trend, trend


class PDMBlock(nn.Module):
    """PastDecomposableMixing over a list of scales (fine -> coarse)."""

    def __init__(self, lengths, d_model, moving_avg, d_ff, dropout):
        super().__init__()
        self.decomp = MovingAvgDecomp(moving_avg)
        self.down = nn.ModuleList([
            nn.Sequential(nn.Linear(lengths[i], lengths[i + 1]), nn.GELU(),
                          nn.Linear(lengths[i + 1], lengths[i + 1]))
            for i in range(len(lengths) - 1)])
        self.up = nn.ModuleList([
            nn.Sequential(nn.Linear(lengths[i + 1], lengths[i]), nn.GELU(),
                          nn.Linear(lengths[i], lengths[i]))
            for i in range(len(lengths) - 1)])
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, xs):
        seasons, trends = [], []
        for x in xs:
            s, t = self.decomp(x)
            seasons.append(s.permute(0, 2, 1))    # (B, D, T_i)
            trends.append(t.permute(0, 2, 1))
        # bottom-up season mixing (fine -> coarse)
        out_s = [seasons[0]]
        cur = seasons[0]
        for i in range(len(seasons) - 1):
            cur = seasons[i + 1] + self.down[i](cur)
            out_s.append(cur)
        # top-down trend mixing (coarse -> fine)
        out_t_rev = [trends[-1]]
        cur = trends[-1]
        for i in range(len(trends) - 2, -1, -1):
            cur = trends[i] + self.up[i](cur)
            out_t_rev.insert(0, cur)
        outs = []
        for x, s, t in zip(xs, out_s, out_t_rev):
            o = (s + t).permute(0, 2, 1)
            outs.append(x + self.ffn(o))
        return outs


class TimeMixerNet(nn.Module):
    def __init__(self, in_len=3450, d_model=128, scales=(2, 8, 32), e_layers=2,
                 moving_avg=25, d_ff=None, dropout=0.0, out_dim=19, **_):
        super().__init__()
        self.scales = list(scales)
        lengths = [in_len // s for s in scales]  # matches F.avg_pool1d(s) output length
        self.lengths = lengths
        self.embed = nn.Linear(1, d_model)
        self.blocks = nn.ModuleList(
            [PDMBlock(lengths, d_model, moving_avg, d_ff or 4 * d_model, dropout)
             for _ in range(e_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = AttnPoolHead(d_model, out_dim, dropout=dropout)

    def forward(self, x, cov=None):
        if x.ndim == 2:
            x = x.unsqueeze(1)                              # (B, 1, L)
        xs = []
        for s in self.scales:
            xi = F.avg_pool1d(x, s)                          # (B, 1, T_i)
            xs.append(self.embed(xi.transpose(1, 2)))        # (B, T_i, D)
        for blk in self.blocks:
            xs = blk(xs)
        h = torch.cat([self.norm(xi) for xi in xs], dim=1)   # pooled later per token
        return self.head(h)
