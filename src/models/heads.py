"""Shared regression heads: every backbone ends with token features (B, T, D)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnPoolHead(nn.Module):
    """Attention pooling + mean pooling -> MLP -> (mu, var)."""

    def __init__(self, dim, out_dim=19, hidden=256, dropout=0.0):
        super().__init__()
        self.query = nn.Parameter(torch.randn(dim) * 0.02)
        self.proj = nn.Linear(2 * dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.mu = nn.Linear(hidden, out_dim)
        self.var = nn.Linear(hidden, out_dim)

    def forward(self, h):  # (B, T, D) or (B, D)
        if h.ndim == 2:
            h = h.unsqueeze(1)
        w = torch.softmax(h @ self.query / (h.shape[-1] ** 0.5), dim=1)
        z = torch.cat([(w.unsqueeze(-1) * h).sum(1), h.mean(1)], dim=1)
        z = F.gelu(self.proj(z))
        z = self.drop(z)
        return self.mu(z), F.softplus(self.var(z)) + 1e-4


def sincos_1d(n: int, dim: int, device=None) -> torch.Tensor:
    import math
    pos = torch.arange(n, dtype=torch.float32, device=device).unsqueeze(1)
    i = torch.arange(0, dim, 2, dtype=torch.float32, device=device)
    div = torch.exp(-math.log(10000.0) * i / dim)
    pe = torch.zeros(n, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe
