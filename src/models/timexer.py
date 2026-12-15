"""TimeXer transfer: endogenous spectral patches + exogenous covariate tokens.

Reference: docs/experiment/TimeXer/models/TimeXer.py (NeurIPS 2024). Patch
tokens of the flux (endogenous) plus one global token; the global token
cross-attends to exogenous tokens (snrg, per-spectrum statistics) at every
layer while patches self-attend. Regression head reads the global token.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .heads import sincos_1d


class TimeXerLayer(nn.Module):
    def __init__(self, d_model, heads, d_ff, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, heads, dropout=dropout,
                                               batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, heads, dropout=dropout,
                                                batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.n1 = nn.LayerNorm(d_model)
        self.n2 = nn.LayerNorm(d_model)
        self.n3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, ex):
        # x: (B, T+1, D) patches + global last; ex: (B, E, D)
        h = x + self.drop(self.self_attn(x, x, x, need_weights=False)[0])
        h = self.n1(h)
        glb = h[:, -1:]
        glb = glb + self.drop(self.cross_attn(glb, ex, ex, need_weights=False)[0])
        h = torch.cat([h[:, :-1], self.n2(glb)], dim=1)
        h = self.n3(h + self.ffn(h))
        return h


class TimeXerNet(nn.Module):
    def __init__(self, in_len=3450, patch_len=50, d_model=128, depth=4, heads=8,
                 n_cov=6, d_ff=None, dropout=0.1, out_dim=19, **_):
        super().__init__()
        self.patch_len = patch_len
        self.n_patch = math.ceil(in_len / patch_len)
        pad = self.n_patch * patch_len - in_len
        self.pad = nn.ReplicationPad1d((0, pad))
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.pos = nn.Parameter(
            torch.zeros(1, self.n_patch + 1, d_model) + sincos_1d(self.n_patch + 1, d_model),
            requires_grad=False)
        self.glb_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.ex_embed = nn.Linear(1, d_model)
        self.ex_pos = nn.Parameter(torch.randn(1, n_cov, d_model) * 0.02)
        self.layers = nn.ModuleList(
            [TimeXerLayer(d_model, heads, d_ff or 4 * d_model, dropout)
             for _ in range(depth)])
        self.norm = nn.LayerNorm(d_model)
        self.mu = nn.Linear(d_model, out_dim)
        self.var = nn.Linear(d_model, out_dim)

    def encode_patches(self, p, cov=None):
        """Patch tokens (B, N+1, D) incl. global from raw patches (B, N, P)."""
        B = p.shape[0]
        dev = p.device
        h = self.value_embedding(p) + self.pos[:, :self.n_patch]
        h = torch.cat([h, self.glb_token.expand(B, -1, -1)], dim=1)
        if cov is None:
            cov = torch.zeros(B, self.ex_pos.shape[1], device=dev)
        ex = self.ex_embed(cov.unsqueeze(-1)) + self.ex_pos
        for lyr in self.layers:
            h = lyr(h, ex)
        return self.norm(h)

    def encode(self, x, cov=None):
        """Return (tokens_with_global (B, N+1, D), raw_patches (B, N, P))."""
        if x.ndim == 2:
            x = x.unsqueeze(1)
        xp = self.pad(x)[:, 0]
        p = xp.unfold(-1, self.patch_len, self.patch_len)      # (B, N, P)
        return self.encode_patches(p, cov), p

    def forward(self, x, cov=None):
        h, _ = self.encode(x, cov)
        z = h[:, -1]
        return self.mu(z), torch.nn.functional.softplus(self.var(z)) + 1e-4
