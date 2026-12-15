"""Test-time augmentation: average predictions over K noise-perturbed copies.

Same combination rule as eval_ensemble (mu averaged, sigma^2 = mean(var_i) +
var(mu_i)) but the members are views of ONE model instead of separate runs.
Valid split only; the model, calib_scale and cov stats are loaded from the run.

Usage: python -m src.eval_tta --run results/runs/iter14_timexer_ms --noise 0.05 --reps 8
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_mmap as dm
from src import eval_harness as eh
from src.eval_test import build_from_run, make_cov
from src.train import predict_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--split", default="valid", choices=["valid"])
    a = ap.parse_args()
    device = torch.device("cuda")
    lmean, lstd = dm.train_label_stats()
    X = dm.stage_flux_to_device(a.split, device)
    meta = dm.load_meta(a.split)
    model, metrics, ck = build_from_run(a.run, device)
    args = ck["args"]
    Cov = None
    if args.get("covariates") and metrics.get("cov_stats") is not None:
        Cov = make_cov(X, meta["snrg"], metrics["cov_stats"])
    log_nu = ck.get("log_nu")
    sc = ck.get("calib_scale")
    sc = None if sc is None else torch.as_tensor(np.asarray(sc, dtype=np.float32),
                                                 device=device)

    preds, sigmas = [], []
    for k in range(a.reps):
        xk = X if k == 0 else X + a.noise * torch.randn_like(X)
        pred, sigma = predict_split(model, xk, Cov, lmean, lstd, batch=2048,
                                    log_nu=log_nu)
        if sc is not None:
            sigma = sigma * sc.cpu().numpy()[None, :]
        preds.append(pred.astype(np.float64))
        sigmas.append(sigma.astype(np.float64))
        del xk

    P = np.stack(preds)                     # (K, N, 19)
    S = np.stack(sigmas)
    mu = P.mean(0)
    var = (S ** 2).mean(0) + P.var(0)
    res = eh.evaluate(mu.astype(np.float32), meta["labels"], meta["snrg"],
                      meta["object_group"], sigma=np.sqrt(var).astype(np.float32),
                      split=a.split)
    print(f"== TTA [{a.split}] reps={a.reps} noise={a.noise} "
          f"composite={res['overall']['composite']:.4f} ==")
    print(eh.format_table(res))
    out = os.path.join(a.run, f"tta_valid_r{a.reps}_n{str(a.noise).replace('.', '')}.npz")
    np.savez(out, pred=mu.astype(np.float32), sigma=np.sqrt(var).astype(np.float32),
             true=meta["labels"])
    print(f"saved {out}")


if __name__ == "__main__":
    main()
