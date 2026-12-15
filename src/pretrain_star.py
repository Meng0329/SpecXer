"""Same-star low-S/N -> high-S/N paired denoising pretraining (train split only).

43.2% of object_groups in the train split carry multiple spectra of the same star
at different S/N (DATASET_SUMMARY 4.3). For every such group we pair its
lowest-S/N spectrum (input) with its highest-S/N spectrum (clean target) and

  1. mask 35% of the input's patches + add Gaussian noise,
  2. reconstruct the *clean high-S/N* patches with a linear decoder (MSE on
     masked patches only) -> denoising objective aligned with the S/N regime,
  3. pull the [CLS] representations of the low- and high-S/N views of the SAME
     star together (cosine-consistency), which is the pretraining counterpart of
     the Track-B3 same-star consistency fine-tuning loss.

The trunk is saved to results/pretrain/<tag>/trunk.pt for `--init-from`.
Supports --model timexer|timexer_ms (patch args forwarded to the constructor).

Usage:
  python -m src.pretrain_star --tag pretr_ms --model timexer_ms --epochs 20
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
from src.models import build_model
from src.train import lr_at


def build_pairs(snrg: np.ndarray, groups: np.ndarray):
    """For each object group with >=2 spectra: (lowest-S/N row, highest-S/N row).

    If a group has >2 rows, also add the second-lowest vs second-highest pair so
    mid-S/N views get supervision too. Returns (idx_lo, idx_hi) int arrays.
    """
    by_group: dict = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    lo, hi = [], []
    for g, rows in by_group.items():
        if len(rows) < 2:
            continue
        rows = np.asarray(rows, dtype=np.int64)
        order = rows[np.argsort(snrg[rows])]
        lo.append(order[0]); hi.append(order[-1])
        if len(order) >= 4:  # a second, S/N-closer pair
            lo.append(order[1]); hi.append(order[-2])
    return np.asarray(lo, dtype=np.int64), np.asarray(hi, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pretr_star_ms")
    ap.add_argument("--model", default="timexer_ms",
                    choices=["timexer", "timexer_ms"])
    ap.add_argument("--arch", action="append", default=[])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--mask-ratio", type=float, default=0.35)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--cons-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-root", default="results/pretrain")
    a = ap.parse_args()

    arch = {}
    for kv in a.arch:
        k, v = kv.split("=")
        arch[k] = int(v)
    if a.model == "timexer_ms":
        arch.setdefault("patch_len", 50)
        arch.setdefault("patch_len_coarse", 230)
        arch.setdefault("d_model", 160)
        arch.setdefault("depth", 6)
    else:
        arch.setdefault("patch_len", 50)
        arch.setdefault("d_model", 160)
        arch.setdefault("depth", 6)

    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    out_dir = os.path.join(a.out_root, a.tag)
    os.makedirs(out_dir, exist_ok=True)
    rss0 = psutil.Process().memory_info().rss / 2 ** 30

    X = dm.stage_flux_to_device("train", device)          # (N, 3450) GPU
    meta = dm.load_meta("train")
    snrg, groups = meta["snrg"], meta["object_group"]
    idx_lo, idx_hi = build_pairs(snrg, groups)
    n_pairs = len(idx_lo)
    print(f"[{a.tag}] rss0={rss0:.2f}GB spectra={X.shape[0]} "
          f"same-star pairs={n_pairs} ({100*n_pairs/X.shape[0]:.1f}% of train)",
          flush=True)
    with open(os.path.join(out_dir, "pairs.json"), "w") as f:
        json.dump({"n_pairs": int(n_pairs), "arch": arch, "model": a.model}, f)

    X_lo = X[idx_lo].contiguous()
    X_hi = X[idx_hi].contiguous()

    def cov_of(rows):
        xs = X[rows]
        c = torch.stack([xs.mean(1), xs.std(1), xs.amax(1), xs.amin(1),
                         torch.as_tensor(snrg[rows], device=device) / 100.0,
                         torch.log10(1 + torch.as_tensor(snrg[rows], device=device))], 1)
        return (c - cov_mean) / cov_std

    cov_all = torch.stack([X.mean(1), X.std(1), X.amax(1), X.amin(1),
                           torch.as_tensor(snrg, device=device) / 100.0,
                           torch.log10(1 + torch.as_tensor(snrg, device=device))], 1)
    cov_mean, cov_std = cov_all.mean(0), cov_all.std(0).clamp_min(1e-6)
    cov_lo = (cov_all[idx_lo] - cov_mean) / cov_std
    cov_hi = (cov_all[idx_hi] - cov_mean) / cov_std
    del cov_all

    trunk = build_model(a.model, in_len=dm.FLUX_LEN, n_cov=6, **arch).to(device)
    pl = arch.get("patch_len", 50)
    decoder = nn.Linear(arch["d_model"], pl).to(device)
    params = list(trunk.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.05)
    steps = (n_pairs + a.batch - 1) // a.batch
    total = a.epochs * steps
    warm = 2 * steps
    vram0 = torch.cuda.max_memory_allocated() / 2 ** 30

    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(n_pairs, device=device)
        tl_rec = tl_cons = 0.0
        nb = 0
        t0 = time.time()
        for it in range(steps):
            idx = perm[it * a.batch:(it + 1) * a.batch]
            x_lo, x_hi = X_lo[idx], X_hi[idx]
            # --- mask + noise on the LOW-S/N view (fine grid patches) ---
            p_lo = trunk.pad_f(x_lo.unsqueeze(1))[:, 0].unfold(-1, pl, pl) \
                if hasattr(trunk, "pad_f") else \
                trunk.pad(x_lo.unsqueeze(1))[:, 0].unfold(-1, pl, pl)
            B, Np, P = p_lo.shape
            m = torch.rand(B, Np, device=device) < a.mask_ratio
            vis = (~m).float().unsqueeze(-1)
            p_in = p_lo * vis + a.noise * torch.randn_like(p_lo) * vis
            h_in = trunk.encode_patches(p_in, cov_lo[idx])            # ..., global last
            rec = decoder(h_in[:, :-1])
            loss_rec = (((rec - p_lo) ** 2) * m.unsqueeze(-1)).sum() / (m.sum() * P + 1e-6)
            # --- same-star representation consistency (CLS of both views) ---
            h_hi = trunk.encode(x_hi, cov_hi[idx])[0][:, -1]
            z_lo = torch.nn.functional.normalize(h_in[:, -1], dim=-1)
            z_hi = torch.nn.functional.normalize(h_hi, dim=-1)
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
        vram = torch.cuda.max_memory_allocated() / 2 ** 30
        print(f"[{a.tag}] epoch {ep:2d} rec {tl_rec/nb:.4f} cons {tl_cons/nb:.4f} "
              f"{time.time()-t0:.0f}s rss {rss:.2f}GB vram {vram:.2f}GB", flush=True)
        torch.save({"model": trunk.state_dict(),
                    "args": {"model": a.model, "arch": arch, "pretrain": "star_pair_denoise"}},
                   os.path.join(out_dir, "trunk.pt"))
    print(f"[{a.tag}] DONE", flush=True)


if __name__ == "__main__":
    main()
