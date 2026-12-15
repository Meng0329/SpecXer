"""SRSNet transfer: Learnable Selective Patching + Dynamic Reassembly.

Reference: docs/experiment/SRSNet/ts_benchmark/baselines/srsnet/layers/SRS.py
(NeurIPS 2025 Spotlight). The original hard-argmax selection is replaced by a
differentiable softmax over candidate windows (soft selective patching); the
score-weighting no-op of the reference implementation is dropped. The original
+ reassembled views are blended with a learnable per-patch gate (sigmoid alpha),
then encoded by a vanilla Transformer. Deviations are documented in
docs/ARCHITECTURE_DECISIONS.md.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .heads import AttnPoolHead, sincos_1d


class SRSNet(nn.Module):
    def __init__(self, in_len=3450, patch_len=50, stride=25, sel_stride=10,
                 d_model=128, scorer_hidden=64, depth=3, heads=8,
                 mlp_ratio=4.0, dropout=0.0, out_dim=19, **_):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.sel_stride = sel_stride
        self.patch_num = math.ceil((in_len - patch_len) / stride) + 1
        pad = patch_len + (self.patch_num - 1) * stride - in_len
        self.pad = nn.ReplicationPad1d((0, pad))
        padded = in_len + pad
        self.n_cand = math.ceil((padded - patch_len) / sel_stride) + 1

        self.scorer = nn.Sequential(
            nn.Linear(patch_len, scorer_hidden), nn.ReLU(),
            nn.Linear(scorer_hidden, self.patch_num))
        self.value_embedding_org = nn.Linear(patch_len, d_model, bias=False)
        self.value_embedding_rec = nn.Linear(patch_len, d_model, bias=False)
        self.pos = nn.Parameter(
            torch.zeros(1, self.patch_num, d_model) + sincos_1d(self.patch_num, d_model),
            requires_grad=False)
        self.alpha = nn.Parameter(torch.ones(self.patch_num, d_model) * 2.0)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=int(d_model * mlp_ratio),
            dropout=dropout, activation="gelu", batch_first=True, norm_first=False)
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(d_model)
        self.head = AttnPoolHead(d_model, out_dim, dropout=dropout)

    def forward(self, x, cov=None):
        if x.ndim == 2:
            x = x.unsqueeze(1)                      # (B, 1, L)
        x = self.pad(x)
        cand = x.unfold(-1, self.patch_len, self.sel_stride)   # (B, 1, C, P)
        cand = cand[:, 0]                                     # (B, C, P)
        sel_w = torch.softmax(self.scorer(cand), dim=1)        # (B, C, N)
        rec = torch.einsum("bcn,bcp->bnp", sel_w, cand)       # (B, N, P) reassembly
        org = x[:, 0].unfold(-1, self.patch_len, self.stride)  # (B, N, P)
        g = torch.sigmoid(self.alpha)                          # (N, D)
        h = g * self.value_embedding_org(org) + (1 - g) * self.value_embedding_rec(rec)
        h = h + self.pos
        h = self.blocks(h)
        h = self.norm(h)
        return self.head(h)
