"""Kairos-Spec (NeurIPS 2026 mechanism transfer, pure PyTorch).

Mechanisms implemented:
  * Mixture-of-Size patching: candidate patches at 4 granularities (25/50/115/230 px)
    with overlapping strides; one shared router scores every candidate.
  * Top-K selection over the *union* of all granularities (differentiable softmax
    weights on the selected Top-K scores).
  * Null expert: one extra learned candidate with its own router logit. When the
    router prefers it, the slot carries no spectral content -> learned masking of
    uninformative regions (e.g. the 3417–3446 red-end artifact band).
  * DRoPE: decoupled rotary position embedding — each granularity gets its own
    rope base, applied as a rotation of embedding dim pairs by the patch's
    normalized start position.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heads import AttnPoolHead


def _rotary(tokens, pos, scale_id, bases, dim):
    """Rotate dim/2 pairs by angle = pos * base_s^{-2i/dim}; per-token base."""
    B, K, D = tokens.shape
    d = min(dim, D - (D % 2))
    half = d // 2
    idx = torch.arange(half, device=tokens.device, dtype=torch.float32)
    inv_freq = torch.exp(-math.log(10000.0) * 2 * idx / dim)  # (half,)
    base = bases[scale_id]                                     # (B, K)
    ang = pos.unsqueeze(-1) * base.unsqueeze(-1) * inv_freq     # (B, K, half)
    cos, sin = ang.cos(), ang.sin()
    x = tokens[..., :d].reshape(B, K, half, 2)
    x0, x1 = x[..., 0], x[..., 1]
    rx = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)
    return torch.cat([rx.reshape(B, K, d), tokens[..., d:]], dim=-1)


class KairosSpec(nn.Module):
    def __init__(self, in_len=3450, sizes=(25, 50, 115, 230), topk=64,
                 d_model=128, depth=3, heads=8, mlp_ratio=4.0, dropout=0.0,
                 rope_dim=32, n_cov=6, out_dim=19, **_):
        super().__init__()
        self.in_len = in_len
        self.sizes = list(sizes)
        self.topk = topk
        self.embeds = nn.ModuleList([nn.Linear(s, d_model, bias=False) for s in sizes])
        self.routers = nn.ModuleList([nn.Sequential(
            nn.Linear(s, 64), nn.ReLU(), nn.Linear(64, 1)) for s in sizes])
        self.null_emb = nn.Parameter(torch.zeros(1, 1, d_model))
        self.null_score = nn.Parameter(torch.zeros(1))
        self.bases = [10.0 ** (2.5 + 0.5 * i) for i in range(len(sizes) + 1)]
        self.register_buffer("rope_bases",
                             torch.tensor(self.bases[1:] + [1.0]))  # null scale last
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
        B = x.shape[0]
        embs, scores, poss, sids = [], [], [], []
        for gi, (s, emb, router) in enumerate(zip(self.sizes, self.embeds, self.routers)):
            stride = max(1, s // 2)
            p = x.unfold(-1, s, stride)                   # (B, N_g, s)
            n_g = p.shape[1]
            embs.append(emb(p))                           # (B, N_g, D)
            scores.append(router(p).squeeze(-1))          # (B, N_g)
            poss.append((torch.arange(n_g, device=x.device) * stride).float() / self.in_len)
            sids.append(torch.full((n_g,), gi, device=x.device, dtype=torch.long))
        null = self.null_emb.expand(B, -1, -1)
        embs.append(null)
        scores.append(self.null_score.expand(B, 1))
        poss.append(torch.zeros(1, device=x.device))
        sids.append(torch.full((1,), len(self.sizes), device=x.device, dtype=torch.long))

        E = torch.cat(embs, 1)
        S = torch.cat(scores, 1)
        P = torch.cat(poss, 0).unsqueeze(0).expand(B, -1)
        I = torch.cat(sids, 0).unsqueeze(0).expand(B, -1)
        k = min(self.topk, E.shape[1])
        val, idx = torch.topk(S, k, dim=1)
        w = torch.softmax(val, dim=1)
        tokens = torch.gather(E, 1, idx.unsqueeze(-1).expand(-1, -1, E.shape[-1]))
        pos = torch.gather(P, 1, idx)
        sid = torch.gather(I, 1, idx)
        tokens = tokens * w.unsqueeze(-1)
        tokens = _rotary(tokens, pos, sid, self.rope_bases, 32)
        h = self.norm(self.blocks(tokens))
        return self.head(h)
