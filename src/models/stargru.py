"""StarGRUNet baseline (BiGRU + attention), after stad831.pdf.

The spectrum is mean-pooled into 345 10-px bins, encoded by a 2-layer
bidirectional GRU, and pooled with additive attention before the mu/var head.
Pure PyTorch. Trained with the same harness as every other backbone.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AdditiveAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, 1, bias=False)

    def forward(self, h):                       # (B, T, D) -> (B, D)
        e = self.v(torch.tanh(self.w(h))).squeeze(-1)      # (B, T)
        a = torch.softmax(e, dim=-1).unsqueeze(-1)          # (B, T, 1)
        return (h * a).sum(1)


class StarGRUNet(nn.Module):
    def __init__(self, in_len=3450, bin_len=10, d_model=160, n_layers=2,
                 dropout=0.1, out_dim=19, **_):
        super().__init__()
        self.bin_len = bin_len
        self.n_bin = in_len // bin_len
        pad = self.n_bin * bin_len - in_len
        self.pad = nn.ReplicationPad1d((0, pad))
        self.proj = nn.Linear(bin_len, d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True,
                          bidirectional=True, dropout=dropout if n_layers > 1 else 0.0)
        # BiGRU outputs 2*d; keep attention over the concatenated states
        self.attn = AdditiveAttention(2 * d_model)
        self.head = nn.Sequential(nn.LayerNorm(2 * d_model), nn.Linear(2 * d_model, d_model),
                                  nn.GELU(), nn.Dropout(dropout))
        self.mu = nn.Linear(d_model, out_dim)
        self.var = nn.Linear(d_model, out_dim)

    def forward(self, x, cov=None):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        xp = self.pad(x)[:, 0]                                  # (B, L)
        b = xp.unfold(-1, self.bin_len, self.bin_len)          # (B, T, P)
        h = self.proj(b)                                        # (B, T, D)
        h, _ = self.gru(h)
        z = self.head(self.attn(h))
        return self.mu(z), nn.functional.softplus(self.var(z)) + 1e-4
