"""In-domain masked-patch denoising pretraining on train_flux.npy only.

Random 35% of patches are zeroed (mask), surviving patches get Gaussian noise
(0.1 sigma), and a linear decoder over the TimeXer encoder's patch tokens
reconstructs the clean patches (MSE on masked patches only). This mirrors
SpecTE's denoising-pretrain idea without needing paired low/high-S/N spectra.
The pretrained trunk then initializes fine-tuning via `--init-from`.

Usage: python -m src.pretrain_masked --tag pretr_timexer --epochs 15
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import psutil
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_mmap as dm
from src.models.timexer import TimeXerNet
from src.train import lr_at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pretr_timexer")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--mask-ratio", type=float, default=0.35)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--patch-len", type=int, default=50)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--out-root", default="results/pretrain")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    out_dir = os.path.join(a.out_root, a.tag)
    os.makedirs(out_dir, exist_ok=True)
    rss0 = psutil.Process().memory_info().rss / 2 ** 30

    X = dm.stage_flux_to_device("train", device)
    meta = dm.load_meta("train")
    n = X.shape[0]

    cov = torch.stack([X.mean(1), X.std(1), X.amax(1), X.amin(1),
                       torch.as_tensor(meta["snrg"], device=device) / 100.0,
                       torch.log10(1 + torch.as_tensor(meta["snrg"], device=device))], 1)
    cov = (cov - cov.mean(0)) / cov.std(0).clamp_min(1e-6)

    model = TimeXerNet(in_len=dm.FLUX_LEN, patch_len=a.patch_len, d_model=a.d_model,
                       depth=a.depth, heads=a.heads, n_cov=6).to(device)
    trunk = model
    decoder = nn.Linear(a.d_model, a.patch_len).to(device)
    params = list(trunk.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.05)
    steps = (n + a.batch - 1) // a.batch
    total = a.epochs * steps
    warm = 2 * steps

    with torch.no_grad():
        xp0 = trunk.pad(X[:2].unsqueeze(1))[:, 0]
    print(f"[{a.tag}] rss0={rss0:.2f}GB N={n} steps/epoch={steps}", flush=True)

    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(n, device=device)
        tl, nb = 0.0, 0
        t0 = time.time()
        for it in range(steps):
            idx = perm[it * a.batch:(it + 1) * a.batch]
            x = X[idx]
            p = trunk.pad(x.unsqueeze(1))[:, 0]                 # (B, Np, P)
            B, Np, P = p.shape
            m = torch.rand(B, Np, device=device) < a.mask_ratio
            vis = (~m).float()
            p_in = p * vis.unsqueeze(-1) + a.noise * torch.randn_like(p) * vis.unsqueeze(-1)
            h = trunk.encode_patches(p_in, cov[idx])[:, :-1]    # patch tokens
            rec = decoder(h)
            loss = (((rec - p) ** 2) * m.unsqueeze(-1)).sum() / (m.sum() * P + 1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            lr = lr_at(ep * steps + it, total, warm, a.lr, a.min_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            tl += float(loss.detach()); nb += 1
        rss = psutil.Process().memory_info().rss / 2 ** 30
        print(f"[{a.tag}] epoch {ep:2d} rec_loss {tl/nb:.4f} {time.time()-t0:.0f}s rss {rss:.2f}GB", flush=True)
        torch.save({"model": trunk.state_dict(), "args": vars(a)},
                   os.path.join(out_dir, "trunk.pt"))
    print(f"[{a.tag}] DONE", flush=True)


if __name__ == "__main__":
    main()
