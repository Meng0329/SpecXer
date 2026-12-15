"""PAMod-Spec / DAG+TimeXer (NeurIPS/ICML 2026 mechanism transfer, pure PyTorch).

Mechanisms implemented:
  * Phase–amplitude decoupling: the rFFT is split into log-magnitude tokens
    (line strengths -> atmospheric parameters + abundances) and cos/sin phase
    tokens (line positions -> RV). An RV-specific head reads the phase branch
    global token; the other 18 parameters read the amplitude branch.
  * snrg covariate fusion (TimeXer-style): a global token per branch cross-attends
    to exogenous tokens (snrg + per-spectrum stats) at every encoder layer.
  * Decoupled heads: RV from phase, (Teff, logg, FeH, 15 elements) from amplitude.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .heads import sincos_1d


class PABlock(nn.Module):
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
        h = x + self.drop(self.self_attn(x, x, x, need_weights=False)[0])
        h = self.n1(h)
        glob = h[:, -2:]                                   # two branch globals at the end
        g = glob + self.drop(self.cross_attn(glob, ex, ex, need_weights=False)[0])
        h = torch.cat([h[:, :-2], self.n2(g)], dim=1)
        return self.n3(h + self.ffn(h))


class PAModSpec(nn.Module):
    def __init__(self, in_len=3450, bins=64, d_model=128, depth=3, heads=8,
                 n_cov=6, d_ff=None, dropout=0.1, out_dim=19, **_):
        super().__init__()
        self.bins = bins
        self.amp_embed = nn.Linear(1, d_model)
        self.phase_embed = nn.Linear(2, d_model)
        self.type_embed = nn.Parameter(torch.randn(2, d_model) * 0.02)
        self.amp_glb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.phase_glb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.ex_embed = nn.Linear(1, d_model)
        self.ex_pos = nn.Parameter(torch.randn(1, n_cov, d_model) * 0.02)
        self.layers = nn.ModuleList(
            [PABlock(d_model, heads, d_ff or 4 * d_model, dropout)
             for _ in range(depth)])
        self.norm = nn.LayerNorm(d_model)
        # RV head (phase branch) and 18-parameter head (amplitude branch)
        self.mu_rv = nn.Linear(d_model, 1)
        self.var_rv = nn.Linear(d_model, 1)
        self.mu_rest = nn.Linear(d_model, out_dim - 1)
        self.var_rest = nn.Linear(d_model, out_dim - 1)

    def forward(self, x, cov=None):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x = x[:, 0]
        B = x.shape[0]
        z = torch.fft.rfft(x, dim=-1)[:, :self.bins]
        amp = torch.log1p(z.abs()).unsqueeze(-1)            # (B, bins, 1)
        ph = torch.stack([torch.cos(torch.angle(z)),
                          torch.sin(torch.angle(z))], dim=-1)  # (B, bins, 2)
        ha = self.amp_embed(amp) + self.type_embed[0]
        hp = self.phase_embed(ph) + self.type_embed[1]
        h = torch.cat([ha, hp, self.amp_glb.expand(B, -1, -1),
                       self.phase_glb.expand(B, -1, -1)], dim=1)
        if cov is None:
            cov = torch.zeros(B, self.ex_pos.shape[1], device=x.device)
        ex = self.ex_embed(cov.unsqueeze(-1)) + self.ex_pos
        for lyr in self.layers:
            h = lyr(h, ex)
        h = self.norm(h)
        phase_g = h[:, -1]
        amp_g = h[:, -2]
        mu = torch.cat([self.mu_rv(phase_g), self.mu_rest(amp_g)], dim=1)
        var = torch.cat([torch.nn.functional.softplus(self.var_rv(phase_g)),
                         torch.nn.functional.softplus(self.var_rest(amp_g))], dim=1) + 1e-4
        return mu, var
