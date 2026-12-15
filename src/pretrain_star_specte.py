"""Same-star low->high S/N paired denoising pretraining for the SpecTE baseline.

Fair-comparison companion to our pretrained backbones (supervisor directive):
the SpecTE baseline gets the same 45,529-pair low-S/N -> high-S/N masked-patch
denoising objective + CLS consistency as src/pretrain_star.py, so "pretrained
main model vs unpretrained baseline" cannot be held against the comparison.

Masking is done in pixel space per (non-overlapping) patch, which for stride ==
kernel is exactly token masking. Trunk saved to results/pretrain/<tag>/trunk.pt
for `--init-from`.

Usage: python -m src.pretrain_star_specte --tag pretr_star_specte --epochs 15
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import psutil
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_mmap as dm
from src.models.specte import SpecTE
from src.train import lr_at
from src.pretrain_star import build_pairs


def encode_tokens(model: SpecTE, x: torch.Tensor):
    """(B, 3450) -> all tokens (B, 16, D) incl. CLS first."""
    b = x.shape[0]
    t = model.patch_embed(x)
    t = torch.cat([model.cls_token.expand(b, -1, -1), t], dim=1) + model.pos_embed
    t = model.blocks(t)
    return model.norm(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pretr_star_specte")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--mask-ratio", type=float, default=0.35)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--cons-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-root", default="results/pretrain")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    out_dir = os.path.join(a.out_root, a.tag)
    os.makedirs(out_dir, exist_ok=True)

    X = dm.stage_flux_to_device("train", device)
    meta = dm.load_meta("train")
    idx_lo, idx_hi = build_pairs(meta["snrg"], meta["object_group"])
    n_pairs = len(idx_lo)
    print(f"[{a.tag}] spectra={X.shape[0]} pairs={n_pairs}", flush=True)
    X_lo, X_hi = X[idx_lo].contiguous(), X[idx_hi].contiguous()

    model = SpecTE(in_len=dm.FLUX_LEN, patch_size=230, dim=160, depth=8,
                   heads=16).to(device)
    ps = model.patch_embed.patch_size
    n_patch = model.patch_embed.num_patches
    decoder = nn.Linear(160, ps).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(decoder.parameters()),
                            lr=a.lr, weight_decay=0.05)
    steps = (n_pairs + a.batch - 1) // a.batch
    total = a.epochs * steps
    warm = 2 * steps

    def patches(x):                                    # (B, 3450) -> (B, N, P)
        pad = (-x.shape[-1]) % ps
        if pad:
            x = nn.functional.pad(x.unsqueeze(1), (0, pad), mode="replicate")[:, 0]
        return x.unfold(-1, ps, ps)

    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(n_pairs, device=device)
        tl_rec = tl_cons = 0.0
        nb = 0
        t0 = time.time()
        for it in range(steps):
            idx = perm[it * a.batch:(it + 1) * a.batch]
            x_lo, x_hi = X_lo[idx], X_hi[idx]
            p_lo = patches(x_lo)
            B, Np, P = p_lo.shape
            m = torch.rand(B, Np, device=device) < a.mask_ratio
            vis = (~m).float()
            p_in = p_lo * vis.unsqueeze(-1) + a.noise * torch.randn_like(p_lo) * vis.unsqueeze(-1)
            # back to pixels (non-overlapping patches -> exact per-patch masking)
            x_in = p_in.reshape(B, -1)[:, :dm.FLUX_LEN]
            h = encode_tokens(model, x_in)                     # (B, N+1, D)
            rec = decoder(h[:, 1:])                            # (B, N, P)
            loss_rec = (((rec - p_lo) ** 2) * m.unsqueeze(-1)).sum() / (m.sum() * P + 1e-6)
            z_lo = nn.functional.normalize(h[:, 0], dim=-1)
            z_hi = nn.functional.normalize(encode_tokens(model, x_hi)[:, 0], dim=-1)
            loss_cons = (1 - (z_lo * z_hi).sum(-1)).mean()
            loss = loss_rec + a.cons_weight * loss_cons
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            lr = lr_at(ep * steps + it, total, warm, a.lr, a.min_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            tl_rec += float(loss_rec.detach()); tl_cons += float(loss_cons.detach()); nb += 1
        rss = psutil.Process().memory_info().rss / 2 ** 30
        print(f"[{a.tag}] epoch {ep:2d} rec {tl_rec/nb:.4f} cons {tl_cons/nb:.4f} "
              f"{time.time()-t0:.0f}s rss {rss:.2f}GB", flush=True)
        torch.save({"model": model.state_dict(),
                    "args": {"model": "specte", "arch": {}, "pretrain": "star_pair_denoise"}},
                   os.path.join(out_dir, "trunk.pt"))
    print(f"[{a.tag}] DONE", flush=True)


if __name__ == "__main__":
    main()
