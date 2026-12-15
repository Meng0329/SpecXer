"""Low-risk astrophysical adaptations layered on top of any backbone.

All wrappers keep the model interface (x, cov) -> (mu, var) in standardized
label space and are opt-in via train.py flags (one atomic change per run).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class XFeHead(nn.Module):
    """Hierarchical [Fe/H] + Δ[X/Fe] parameterization.

    Backbone outputs 19 dims; columns 0-3 are (RV, Teff, logg, FeH) and columns
    4-18 are interpreted as Δ[X/Fe]. Physical prediction = FeH + Δ[X/Fe], which
    encodes the known [X/H]–FeH collinearity (r = 0.51–0.98) directly.
    Variances are combined under an independence assumption.
    """

    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x, cov=None):
        mu, var = self.base(x, cov)
        mu_out = torch.cat([mu[:, :4], mu[:, 3:4] + mu[:, 4:]], dim=1)
        var_out = torch.cat([var[:, :4], var[:, 3:4] + var[:, 4:]], dim=1)
        return mu_out, var_out


class ArtifactGate(nn.Module):
    """Learnable gating + soft clipping for the red-end outlier pixels.

    DATASET_SUMMARY: pixels 3417–3446 carry 0.09% of rows with |z| > 50. A
    per-pixel gate g ∈ (0,1) (init 1 = identity) blends the raw flux with a
    tanh soft-clip at threshold t (init 50); only the artifact band is gated.
    """

    def __init__(self, base, in_len=3450, lo=3417, hi=3447, clip=50.0):
        super().__init__()
        self.base = base
        self.gate = nn.Parameter(torch.full((in_len,), 4.0))   # sigmoid(4)≈0.982
        mask = torch.zeros(in_len)
        mask[lo:hi] = 1.0
        self.register_buffer("mask", mask)
        self.log_t = nn.Parameter(torch.tensor(math.log(clip)))

    def forward(self, x, cov=None):
        g = torch.sigmoid(self.gate)
        g = 1.0 - self.mask * (1.0 - g)          # identity outside the band
        t = self.log_t.exp()
        soft = t * torch.tanh(x / t)
        x = g * x + (1.0 - g) * soft
        return self.base(x, cov)


def student_t_nll(y, mu, var, log_nu, w=None, sw=None):
    """Heteroscedastic Student-t NLL with learnable per-parameter ν."""
    nu = 2.0 + F.softplus(log_nu)                # ν > 2 keeps finite variance
    z2 = (y - mu) ** 2 / var
    logp = (torch.special.gammaln(0.5 * (nu + 1)) - torch.special.gammaln(0.5 * nu)
            - 0.5 * torch.log(nu * math.pi * var)
            - 0.5 * (nu + 1) * torch.log1p(z2 / nu))
    wt = 1.0
    if w is not None:
        wt = wt * w
    if sw is not None:
        wt = wt * sw[:, None]
    if isinstance(wt, float):
        return -logp.mean()
    return (-logp * wt).sum() / wt.sum()
