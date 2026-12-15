"""Bounded-supervised training on train split, model selection on valid ONLY.

Environment guarantees (program.md §0):
  * GPU 0 only; train/valid staged as resident GPU tensors (mmap-streamed).
  * CPU VmRSS logged at start/epoch-peak; aborts if RSS > 8.0 GB.
  * Never touches test_flux.npy (Stage 3 has its own replay script).

Usage:
  python -m src.train --model specte --tag specte_base --epochs 30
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
from src import eval_harness as eh
from src.models import build_model

RSS_LIMIT_GB = 8.0


def rss_gb() -> float:
    return psutil.Process().memory_info().rss / 2 ** 30


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tag", default=None, help="run name; defaults to <model>_s<seed>")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--blr", type=float, default=1e-3, help="base lr; lr=blr*batch/256")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--warmup-epochs", type=float, default=3)
    p.add_argument("--weight-decay", type=float, default=0.4)
    p.add_argument("--loss", choices=["pdpl"], default="pdpl")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--arch", action="append", default=[],
                   help="model kwargs, e.g. --arch patch_size=30")
    p.add_argument("--out-root", default="results/runs")
    p.add_argument("--save-preds", action="store_true")
    p.add_argument("--max-steps", type=int, default=0, help="smoke-test cap")
    p.add_argument("--note", default="")
    p.add_argument("--covariates", action="store_true",
                   help="feed exogenous covariates (snrg + per-spectrum stats) to the model")
    return p.parse_args(argv)


def parse_arch(pairs):
    out = {}
    for kv in pairs:
        k, v = kv.split("=", 1)
        try:
            v = int(v) if v.lstrip("-").isdigit() else float(v)
        except ValueError:
            pass
        if v in ("true", "false"):
            v = v == "true"
        out[k] = v
    return out


def pdpl_loss(y, mu, var):
    # SpecTE's heteroscedastic Gaussian NLL (util.util.PDPL_loss, constant dropped)
    return (0.5 * torch.log(var) + 0.5 * (y - mu) ** 2 / var).mean()


def lr_at(step, total_steps, warmup_steps, lr0, min_lr):
    if step < warmup_steps:
        return lr0 * (step + 1) / max(1, warmup_steps)
    t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (lr0 - min_lr) * (1 + np.cos(np.pi * min(t, 1.0)))


@torch.no_grad()
def predict_split(model, X, cov, y_mean, y_std, batch=2048):
    model.eval()
    mus, vars_ = [], []
    for i in range(0, X.shape[0], batch):
        mu, var = model(X[i:i + batch], cov[i:i + batch] if cov is not None else None)
        mus.append(mu)
        vars_.append(var)
    mu = torch.cat(mus).float().cpu().numpy()
    var = torch.cat(vars_).float().cpu().numpy()
    pred = mu * y_std + y_mean
    sigma = np.sqrt(np.clip(var, 0, None)) * y_std
    model.train()
    return pred, sigma


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    assert torch.cuda.is_available(), "GPU required"
    tag = args.tag or f"{args.model}_s{args.seed}"
    out_dir = os.path.join(args.out_root, tag)
    os.makedirs(out_dir, exist_ok=True)

    proc = psutil.Process()
    rss_start = rss_gb()
    t0 = time.time()

    # ---- data: stage straight to GPU VRAM via mmap chunks (CPU RSS stays tiny)
    Xtr = dm.stage_flux_to_device("train", device)
    Xva = dm.stage_flux_to_device("valid", device)
    meta_tr = dm.load_meta("train")
    meta_va = dm.load_meta("valid")
    lmean, lstd = dm.train_label_stats()
    Ytr = torch.tensor((meta_tr["labels"] - lmean) / lstd,
                       dtype=torch.float32, device=device)
    n = Xtr.shape[0]

    # ---- exogenous covariates (standardized with train-split stats)
    Covtr = Covva = None
    cov_stats = None
    if args.covariates:
        def make_cov(X, snrg):
            s1 = torch.as_tensor(snrg, dtype=torch.float32, device=X.device)
            cols = [torch.stack([X.mean(1), X.std(1), X.amax(1), X.amin(1)], 1),
                    torch.stack([s1 / 100.0, torch.log10(1.0 + s1)], 1)]
            return torch.cat(cols, 1)                     # (N, 6)
        Covtr = make_cov(Xtr, meta_tr["snrg"])
        Covva = make_cov(Xva, meta_va["snrg"])
        cm = Covtr.mean(0, keepdim=True)
        cs = Covtr.std(0, keepdim=True).clamp_min(1e-6)
        Covtr, Covva = (Covtr - cm) / cs, (Covva - cm) / cs
        cov_stats = (cm.cpu().numpy(), cs.cpu().numpy())
    n_cov = 6 if args.covariates else 0
    steps_per_epoch = (n + args.batch - 1) // args.batch

    model = build_model(args.model, **parse_arch(args.arch)).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # ---- optimizer: weight decay on matmul weights only
    decay, no_decay = [], []
    for name_, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)
    lr0 = args.lr if args.lr is not None else args.blr * args.batch / 256
    total_steps = args.epochs * steps_per_epoch if args.max_steps == 0 else args.max_steps
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr0, betas=(0.9, 0.95))

    print(f"[{tag}] model={args.model} params={n_params/1e6:.2f}M "
          f"n_train={n} batch={args.batch} steps/epoch={steps_per_epoch} "
          f"lr0={lr0:.2e} wd={args.weight_decay} rss0={rss_start:.2f}GB",
          flush=True)

    history = []
    best, best_comp = None, float("inf")
    peak_rss = rss_start
    global_step = 0
    stop = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        t_ep = time.time()
        train_loss, nb = 0.0, 0
        for it in range(steps_per_epoch):
            if args.max_steps and global_step >= args.max_steps:
                stop = True
                break
            idx = perm[it * args.batch:(it + 1) * args.batch]
            x, y = Xtr[idx], Ytr[idx]
            mu, var = model(x, Covtr[idx] if Covtr is not None else None)
            loss = pdpl_loss(y, mu, var)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            lr = lr_at(global_step, total_steps, warmup_steps, lr0, args.min_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            train_loss += float(loss.detach())
            nb += 1
            global_step += 1
        peak_rss = max(peak_rss, rss_gb())
        if peak_rss > RSS_LIMIT_GB:
            raise RuntimeError(f"RSS {peak_rss:.2f} GB exceeds {RSS_LIMIT_GB} GB limit")

        entry = {"epoch": epoch, "train_loss": train_loss / max(nb, 1),
                 "lr": lr, "epoch_sec": time.time() - t_ep}
        if epoch % args.eval_every == 0 or epoch == args.epochs or stop:
            pred, sigma = predict_split(model, Xva, Covva, lmean, lstd)
            res = eh.evaluate(pred, meta_va["labels"], meta_va["snrg"],
                              meta_va["object_group"], sigma=sigma, split="valid")
            entry["valid_composite"] = res["overall"]["composite"]
            entry["valid_mae_feh"] = res["overall"]["per_param"]["FeH"]["mae"]
            entry["valid_mae_teff"] = res["overall"]["per_param"]["Teff[K]"]["mae"]
            if entry["valid_composite"] < best_comp:
                best, best_comp = res, entry["valid_composite"]
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "args": vars(args), "arch": parse_arch(args.arch)},
                           os.path.join(out_dir, "best.pt"))
            if args.save_preds:
                np.savez(os.path.join(out_dir, "valid_preds.npz"),
                         pred=pred, sigma=sigma, true=meta_va["labels"])
        history.append(entry)
        print(f"[{tag}] epoch {epoch:3d} loss {entry['train_loss']:.4f} "
              f"comp {entry.get('valid_composite', float('nan')):.4f} "
              f"lr {lr:.2e} {entry['epoch_sec']:.0f}s rss {peak_rss:.2f}GB",
              flush=True)
        if stop:
            break

    wall_min = (time.time() - t0) / 60
    vram_gb = torch.cuda.max_memory_allocated() / 2 ** 30
    summary = {
        "tag": tag, "model": args.model, "arch": parse_arch(args.arch),
        "args": vars(args), "n_params": n_params,
        "wall_min": wall_min, "peak_rss_gb": peak_rss,
        "vram_peak_gb": vram_gb, "history": history, "best_valid": best,
        "n_cov": n_cov, "cov_stats": cov_stats,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[{tag}] DONE best composite={best_comp:.4f} "
          f"wall={wall_min:.1f}min rss={peak_rss:.2f}GB vram={vram_gb:.2f}GB", flush=True)
    if best is not None:
        print(eh.format_table(best), flush=True)
    return best


if __name__ == "__main__":
    main()
