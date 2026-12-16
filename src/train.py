"""Bounded-supervised training on train split, model selection on valid ONLY.

Environment guarantees (program.md §0):
  * GPU 0 only; train/valid staged as resident GPU tensors (mmap-streamed).
  * CPU VmRSS logged at start/epoch-peak; aborts if RSS > 8.0 GB.
  * Never touches test_flux.npy (Stage 3 has its own replay script).

Track-B adaptation flags (use ONE per atomic iteration):
  --xfe-head        hierarchical FeH + Δ[X/Fe] output parameterization
  --artifact-gate   learnable gate + soft clip on red-end pixels 3417–3446
  --student-t       heteroscedastic Student-t NLL (learnable ν per param)
  --repeat-lambda   same-object consistency loss on repeat observations
  --delta-weight    direct supervision of the [X/Fe] difference (element - FeH),
                    which is exactly the evaluator's xfe metric; distinct from
                    the absolute element loss under the xfe-head parameterization
  --calib-frac      hold out a fraction of train (by object) to fit σ scaling

Usage:
  python -m src.train --model specte --tag specte_base --epochs 30
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import psutil
import torch
import torch.distributed as dist
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_mmap as dm
from src import eval_harness as eh
from src.models import build_model
from src.models.adapters import XFeHead, ArtifactGate, student_t_nll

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
    p.add_argument("--loss", choices=["pdpl", "huber"], default="pdpl",
                   help="huber: robust median-ish objective aligned with the MAE metric")
    p.add_argument("--nll-weight", type=float, default=0.1,
                   help="auxiliary NLL weight on the variance head when --loss huber")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--arch", action="append", default=[],
                   help="model kwargs, e.g. --arch patch_size=30")
    p.add_argument("--out-root", default="results/runs")
    p.add_argument("--save-preds", action="store_true")
    p.add_argument("--max-steps", type=int, default=0, help="smoke-test cap")
    p.add_argument("--note", default="")
    p.add_argument("--eval-batch", type=int, default=2048)
    p.add_argument("--xfe-head", action="store_true")
    p.add_argument("--artifact-gate", action="store_true")
    p.add_argument("--student-t", action="store_true")
    p.add_argument("--repeat-lambda", type=float, default=0.0)
    p.add_argument("--delta-weight", type=float, default=0.0)
    p.add_argument("--repeat-pairs", type=int, default=128)
    p.add_argument("--calib-frac", type=float, default=0.0)
    p.add_argument("--noise-aug", type=float, default=0.0,
                   help="per-pixel prob of adding N(0, noise_scale^2) after warmup (SpecTE-style)")
    p.add_argument("--noise-scale", type=float, default=1.0)
    p.add_argument("--snr-aug-lo", type=float, default=0.0,
                   help="if >0, additionally add broadband noise to every pixel with "
                        "per-sample sigma = 1/snr_t, snr_t ~ loguniform(lo, --snr-aug-hi) "
                        "(simulates low-S/N observations; targets the S/N<12 slice)")
    p.add_argument("--snr-aug-hi", type=float, default=80.0)
    p.add_argument("--init-from", default=None,
                   help="pretrained trunk checkpoint (src/pretrain_masked.py)")
    p.add_argument("--low-snr-weight", type=float, default=1.0,
                   help="per-sample loss multiplier for snrg < --low-snr-cut")
    p.add_argument("--low-snr-cut", type=float, default=12.0,
                   help="snrg threshold defining the low-S/N upweighted group")
    p.add_argument("--feh-weight", type=float, default=1.0,
                   help="per-sample loss multiplier for FeH < --feh-cut (metal-poor regime)")
    p.add_argument("--feh-cut", type=float, default=-1.0)
    p.add_argument("--param-weights", default="",
                   help="per-target loss weight: csv of 19 floats or 'NaH=3,VH=3'")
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


def pdpl_loss(y, mu, var, w=None, sw=None):
    # SpecTE's heteroscedastic Gaussian NLL (util.util.PDPL_loss, constant dropped)
    nll = 0.5 * torch.log(var) + 0.5 * (y - mu) ** 2 / var
    wt = 1.0
    if w is not None:
        wt = wt * w
    if sw is not None:
        wt = wt * sw[:, None]
    if isinstance(wt, float):
        return nll.mean()
    return (nll * wt).sum() / wt.sum()


def huber_loss(y, mu, var, delta=1.0, nll_weight=0.1):
    """Robust objective (-> conditional median) + small NLL to keep the var head sane."""
    huber = torch.nn.functional.huber_loss(mu, y, delta=delta)
    nll = (0.5 * torch.log(var) + 0.5 * (y - mu.detach()) ** 2 / var).mean()
    return huber + nll_weight * nll


def lr_at(step, total_steps, warmup_steps, lr0, min_lr):
    if step < warmup_steps:
        return lr0 * (step + 1) / max(1, warmup_steps)
    t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (lr0 - min_lr) * (1 + np.cos(np.pi * min(t, 1.0)))


@torch.no_grad()
def predict_split(model, X, cov, y_mean, y_std, batch=2048, log_nu=None,
                  lmean=None, lstd=None):
    """Physical-unit (pred, sigma). sigma accounts for Student-t variance if used."""
    model.eval()
    mus, vars_ = [], []
    for i in range(0, X.shape[0], batch):
        mu, var = model(X[i:i + batch], cov[i:i + batch] if cov is not None else None)
        mus.append(mu)
        vars_.append(var)
    mu = torch.cat(mus).float().cpu().numpy()
    var = torch.cat(vars_).float().cpu().numpy()
    if log_nu is not None:
        nu = 2.0 + torch.nn.functional.softplus(log_nu.detach().cpu())
        var = var * (nu / (nu - 2.0)).numpy()      # t-scale -> variance
    pred = mu * y_std + y_mean
    sigma = np.sqrt(np.clip(var, 0, None)) * y_std
    model.train()
    return pred, sigma


@torch.no_grad()
def fit_calib(model, X, cov, y_std_space, lmean, lstd, batch, log_nu):
    """Per-param σ scale from a TRAIN holdout (never valid/test)."""
    pred, sigma = predict_split(model, X, cov, lmean, lstd, batch, log_nu)
    y_phys = np.asarray(y_std_space) * lstd + lmean      # labels arrive standardized
    z = (y_phys - pred) / sigma
    c = np.clip(np.nanstd(z, axis=0, ddof=1), 0.02, 50.0)
    return c


def build_pair_bank(object_group, fit_rows=None):
    """Consecutive same-object row pairs (i, j) for the consistency loss."""
    og = np.asarray(object_group)
    order = np.argsort(og, kind="stable")
    og_s = og[order]
    starts = np.flatnonzero(np.r_[True, og_s[1:] != og_s[:-1]])
    ends = np.r_[starts[1:], len(og_s)]
    pi, pj = [], []
    for s, e in zip(starts, ends):
        if e - s > 1:
            g = order[s:e]
            pi.append(g[:-1])
            pj.append(g[1:])
    if not pi:
        return None
    pi = np.concatenate(pi)
    pj = np.concatenate(pj)
    if fit_rows is not None:
        keep = np.isin(pi, fit_rows) & np.isin(pj, fit_rows)
        pi, pj = pi[keep], pj[keep]
    return pi, pj


def main(argv=None):
    args = parse_args(argv)
    # --- torchrun DDP (2x A6000): RANK/WORLD_SIZE/LOCAL_RANK set by torchrun
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
    is_main = (not ddp) or (rank == 0)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    assert torch.cuda.is_available(), "GPU required"
    if ddp:
        device = torch.device(f"cuda:{local_rank}")
    tag = args.tag or f"{args.model}_s{args.seed}"
    out_dir = os.path.join(args.out_root, tag)
    os.makedirs(out_dir, exist_ok=True)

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

    # ---- calibration holdout (by object) from TRAIN only
    fit_idx = torch.arange(n, device=device)
    cal_idx = None
    if args.calib_frac > 0:
        og = np.asarray(meta_tr["object_group"])
        uniq = np.unique(og)
        np.random.default_rng(args.seed).shuffle(uniq)   # randomize, not tail-of-sorted
        n_cal = max(1, int(len(uniq) * args.calib_frac))
        cal_objs = uniq[:n_cal]
        cal_mask = np.isin(og, cal_objs)
        cal_idx = torch.tensor(np.where(cal_mask)[0], device=device)
        fit_idx = torch.tensor(np.where(~cal_mask)[0], device=device)
        print(f"[{tag}] calib holdout {len(cal_idx)} rows / {n_cal} objects", flush=True)
    n_fit = len(fit_idx)

    # ---- model (+ optional atomic adaptation wrappers)
    model = build_model(args.model, **parse_arch(args.arch))
    if args.init_from:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        sd = {k: v for k, v in ck["model"].items()
              if not k.endswith((".mu.weight", ".mu.bias", ".var.weight", ".var.bias"))}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[{tag}] init-from {args.init_from}: loaded {len(sd)} keys "
              f"({len(missing)} head keys re-init)", flush=True)
    if args.artifact_gate:
        model = ArtifactGate(model)
    if args.xfe_head:
        model = XFeHead(model)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log_nu = None
    if args.student_t:
        log_nu = nn.Parameter(torch.zeros(dm.N_TARGET, device=device))

    # optional per-target loss weights (weak-line boost etc.)
    param_weights = None
    if args.param_weights:
        w = torch.ones(dm.N_TARGET)
        if "=" in args.param_weights:            # shorthand "Na=3,V=3"
            for kv in args.param_weights.split(","):
                k, v = kv.split("=")
                w[dm.TARGETS.index(k.strip())] = float(v)
        else:                                    # csv of 19 floats
            w = torch.tensor([float(x) for x in args.param_weights.split(",")])
        param_weights = w.to(device)
        print(f"[{tag}] param weights: " +
              " ".join(f"{t}={w[i]:g}" for i, t in enumerate(dm.TARGETS) if w[i] != 1.0),
              flush=True)
    # optional per-sample low-S/N upweighting (stratified-regime target)
    snrw = None
    if args.low_snr_weight != 1.0:
        row_w = torch.ones(len(meta_tr["snrg"]))
        row_w[torch.as_tensor(np.asarray(meta_tr["snrg"]) < args.low_snr_cut)] = args.low_snr_weight
        snrw = row_w.to(device)[fit_idx]
        print(f"[{tag}] low-S/N upweight: w={args.low_snr_weight} for snrg<{args.low_snr_cut} "
              f"({int((snrw != 1.0).sum())}/{n_fit} fit rows)", flush=True)
    if args.feh_weight != 1.0:
        feh_col = torch.as_tensor(np.asarray(meta_tr["labels"])[:, dm.TARGETS.index("FeH")])
        fw = torch.ones(len(meta_tr["snrg"]))
        fw[feh_col < args.feh_cut] = args.feh_weight
        if snrw is None:
            snrw = fw.to(device)[fit_idx]
        else:
            snrw = snrw * fw.to(device)[fit_idx]
        print(f"[{tag}] metal-poor upweight: w={args.feh_weight} for FeH<{args.feh_cut} "
              f"({int((fw != 1.0).sum())} rows)", flush=True)
    raw_model = model
    if ddp:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank])

    # ---- optimizer: weight decay on matmul weights only
    decay, no_decay = [], []
    for name_, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)
    lr0 = args.lr if args.lr is not None else args.blr * args.batch / 256
    world_guess = int(os.environ.get("WORLD_SIZE", "1"))
    steps_per_epoch = (n_fit + args.batch * world_guess - 1) // (args.batch * world_guess)
    total_steps = args.epochs * steps_per_epoch if args.max_steps == 0 else args.max_steps
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    groups = [{"params": decay, "weight_decay": args.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    if log_nu is not None:
        groups.append({"params": [log_nu], "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=lr0, betas=(0.9, 0.95))

    # ---- same-object pair bank
    pair_bank = None
    if args.repeat_lambda > 0:
        fit_rows = fit_idx.cpu().numpy() if cal_idx is not None else None
        pair_bank = build_pair_bank(meta_tr["object_group"], fit_rows)
        if pair_bank is not None:
            pair_bank = (torch.tensor(pair_bank[0], device=device),
                         torch.tensor(pair_bank[1], device=device))
            print(f"[{tag}] repeat pairs: {len(pair_bank[0])}", flush=True)

    if is_main:
        print(f"[{tag}] model={args.model} params={n_params/1e6:.2f}M "
          f"n_fit={n_fit} batch={args.batch} steps/epoch={steps_per_epoch} "
          f"lr0={lr0:.2e} wd={args.weight_decay} rss0={rss_start:.2f}GB", flush=True)

    history = []
    best, best_comp = None, float("inf")
    peak_rss = rss_start
    global_step = 0
    stop = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_fit, device=device)
        t_ep = time.time()
        train_loss, nb = 0.0, 0
        world = dist.get_world_size() if ddp else 1
        my_rank = rank if ddp else 0
        for it in range(steps_per_epoch):
            if args.max_steps and global_step >= args.max_steps:
                stop = True
                break
            shard = perm[it * args.batch * world + my_rank * args.batch:
                         it * args.batch * world + (my_rank + 1) * args.batch]
            if len(shard) == 0:
                continue
            idx = fit_idx[shard]
            x, y = Xtr[idx], Ytr[idx]
            if args.noise_aug > 0 and epoch > args.warmup_epochs:
                corrupt = torch.rand_like(x) < args.noise_aug
                x = x + corrupt * torch.randn_like(x) * args.noise_scale
            if args.snr_aug_lo > 0 and epoch > args.warmup_epochs:
                u = torch.rand(x.shape[0], device=x.device)
                snr_t = torch.exp(
                    math.log(args.snr_aug_lo)
                    + u * (math.log(args.snr_aug_hi) - math.log(args.snr_aug_lo)))
                x = x + torch.randn_like(x) / snr_t[:, None]
            mu, var = model(x, Covtr[idx] if Covtr is not None else None)
            if args.student_t:
                loss = student_t_nll(y, mu, var, log_nu, param_weights, sw=snrw[shard] if snrw is not None else None)
            elif args.loss == "huber":
                loss = huber_loss(y, mu, var, nll_weight=args.nll_weight)
            else:
                loss = pdpl_loss(y, mu, var, param_weights, sw=snrw[shard] if snrw is not None else None)
            if args.delta_weight > 0:
                # evaluator's xfe metric is (pred_i - pred_FeH) vs (true_i - true_FeH)
                dmu = mu[:, 4:] - mu[:, 3:4]
                dy = y[:, 4:] - y[:, 3:4]
                loss = loss + args.delta_weight * torch.abs(dmu - dy).mean()
            if pair_bank is not None:
                r = torch.randint(len(pair_bank[0]), (args.repeat_pairs,),
                                  device=device)
                ii, jj = pair_bank[0][r], pair_bank[1][r]
                mu_i, _ = model(Xtr[ii], Covtr[ii] if Covtr is not None else None)
                mu_j, _ = model(Xtr[jj], Covtr[jj] if Covtr is not None else None)
                loss = loss + args.repeat_lambda * torch.mean((mu_i - mu_j) ** 2)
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
        if ddp:
            dist.barrier()
        if (epoch % args.eval_every == 0 or epoch == args.epochs or stop) and is_main:
            pred, sigma = predict_split(raw_model, Xva, Covva, lmean, lstd,
                                        batch=args.eval_batch, log_nu=log_nu)
            calib_scale = None
            if cal_idx is not None:
                calib_scale = fit_calib(model, Xtr[cal_idx],
                                         Covtr[cal_idx] if Covtr is not None else None,
                                         Ytr[cal_idx].float().cpu().numpy(),
                                         lmean, lstd, args.eval_batch, log_nu)
                sigma = sigma * calib_scale[None, :]
            res = eh.evaluate(pred, meta_va["labels"], meta_va["snrg"],
                              meta_va["object_group"], sigma=sigma, split="valid")
            entry["valid_composite"] = res["overall"]["composite"]
            entry["valid_mae_feh"] = res["overall"]["per_param"]["FeH"]["mae"]
            entry["valid_mae_teff"] = res["overall"]["per_param"]["Teff[K]"]["mae"]
            if entry["valid_composite"] < best_comp:
                best, best_comp = res, entry["valid_composite"]
                torch.save({"model": raw_model.state_dict(), "epoch": epoch,
                            "args": vars(args), "arch": parse_arch(args.arch),
                            "calib_scale": calib_scale,
                            "log_nu": None if log_nu is None else log_nu.detach().cpu()},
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
        "n_cov": 6 if args.covariates else 0,
        "cov_stats": None if cov_stats is None else
            {"mean": cov_stats[0].tolist(), "std": cov_stats[1].tolist()},
    }
    def _json_default(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        if hasattr(o, "item"):
            return o.item()
        return str(o)

    if is_main:
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(summary, f, indent=1, default=_json_default)
        print(f"[{tag}] DONE best composite={best_comp:.4f} "
              f"wall={wall_min:.1f}min rss={peak_rss:.2f}GB vram={vram_gb:.2f}GB",
              flush=True)
        if best is not None:
            print(eh.format_table(best), flush=True)
    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    return best


if __name__ == "__main__":
    main()
