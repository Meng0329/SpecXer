"""Differentiable 1D RV pre-estimation + rest-frame resampling front-end.

Motivation (supervisor directive B): the Doppler shift is a global nuisance
transformation of the spectrum — the trunk currently has to disentangle it from the
atmospheric features on every layer. This front-end

  1. estimates RV with a tiny conv net (rv_z, standardized units),
  2. resamples the spectrum into the *rest frame* with a differentiable linear
     warp whose pixel shift is rv_z * s (s learnable, absorbs the km/s->pixel
     scale of the unknown wavelength solution),
  3. feeds the aligned spectrum to the trunk (TimeXerMS dual-grid), and
  4. reports rv_z as the model's own RV prediction — so the front-end is trained
     by the same 19-param loss, no auxiliary plumbing.

Gradient flows both ways: through the direct RV term and through the warp, so the
trunk sees RV-compensated spectra for Teff/FeH/abundances.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .timexer import TimeXerMS


def linear_warp(x: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """x (B, L) -> out (B, L); out[:, i] = x[:, i + shift] (linear, clamped edges).

    Differentiable wrt `shift` through the interpolation weights.
    """
    B, L = x.shape
    idx = torch.arange(L, device=x.device, dtype=x.dtype)          # (L,)
    pos = idx[None, :] + shift[:, None]                             # (B, L)
    lo = pos.floor().clamp(0.0, L - 1.5)
    hi = (lo + 1.0).clamp(0.0, L - 1.0)
    w = (pos - lo).clamp(0.0, 1.0)
    return torch.gather(x, 1, lo.long()) * (1 - w) + torch.gather(x, 1, hi.long()) * w


class RVAlignNet(nn.Module):
    def __init__(self, in_len=3450, patch_len=50, patch_len_coarse=230, d_model=160,
                 depth=6, heads=8, n_cov=6, dropout=0.1, out_dim=19, **_):
        super().__init__()
        self.rv_net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=9, stride=4), nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=9, stride=4), nn.GELU(),
            nn.Conv1d(64, 32, kernel_size=9, stride=4), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, 1),
        )
        # pixel shift per standardized-RV unit (absorbs km/s -> pixel scale)
        self.s = nn.Parameter(torch.tensor(0.03))
        self.trunk = TimeXerMS(in_len=in_len, patch_len=patch_len,
                               patch_len_coarse=patch_len_coarse, d_model=d_model,
                               depth=depth, heads=heads, n_cov=n_cov,
                               dropout=dropout, out_dim=out_dim)
        # RV head passthrough: model's RV output is the front-end's own estimate

    def forward(self, x, cov=None):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        B = x.shape[0]
        rv_z = self.rv_net(x).squeeze(-1)                           # (B,)
        shift = rv_z * self.s
        x_al = linear_warp(x[:, 0], shift)                          # rest frame
        mu, var = self.trunk(x_al, cov)
        mu = mu.clone()
        mu[:, 0] = rv_z                                            # RV = front-end
        return mu, var
