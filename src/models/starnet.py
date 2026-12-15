"""Compact 1D-CNN (StarNet-style) baseline: conv stack + pooled MLP regression."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StarNet(nn.Module):
    def __init__(self, in_len=3450, out_dim=19, width=64, dropout=0.0, **_):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            nn.Conv1d(1, w, 7, stride=2, padding=3), nn.BatchNorm1d(w), nn.GELU(),
            nn.Conv1d(w, 2 * w, 5, stride=2, padding=2), nn.BatchNorm1d(2 * w), nn.GELU(),
            nn.Conv1d(2 * w, 4 * w, 5, stride=2, padding=2), nn.BatchNorm1d(4 * w), nn.GELU(),
            nn.Conv1d(4 * w, 8 * w, 3, stride=2, padding=1), nn.BatchNorm1d(8 * w), nn.GELU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(16 * w, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(),
        )
        self.mu = nn.Linear(128, out_dim)
        self.var = nn.Linear(128, out_dim)

    def forward(self, x, cov=None):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        h = self.features(x)
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=1)
        h = self.fc(h)
        return self.mu(h), F.softplus(self.var(h)) + 1e-4
