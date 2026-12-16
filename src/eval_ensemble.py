"""Ensemble evaluation across runs: mean mu; sigma^2 = mean(var_i) + var(mu_i).

Evaluates on valid (model selection) or test (Stage 3, one shot).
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
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--i-am-in-stage-3", action="store_true",
                    help="required when --split test (test is one-shot, Stage-3 only)")
    a = ap.parse_args()
    if a.split == "test" and not a.i_am_in_stage_3:
        raise SystemExit("refusing: test split is Stage-3 only; pass --i-am-in-stage-3")
    device = torch.device("cuda")
    lmean, lstd = dm.train_label_stats()

    X = dm.stage_flux_to_device(a.split, device)
    meta = dm.load_meta(a.split)
    preds, sigmas = [], []
    for r in a.runs:
        model, metrics, ck = build_from_run(r, device)
        args = ck["args"]
        Cov = None
        if args.get("covariates") and metrics.get("cov_stats") is not None:
            Cov = make_cov(X, meta["snrg"], metrics["cov_stats"])
        log_nu = ck.get("log_nu")
        if log_nu is not None:
            log_nu = log_nu.to(device)
        pred, sigma = predict_split(model, X, Cov, lmean, lstd,
                                    batch=args.get("eval_batch", 2048),
                                    log_nu=log_nu)
        if ck.get("calib_scale") is not None:
            sigma = sigma * np.asarray(ck["calib_scale"])[None, :]
        preds.append(pred)
        sigmas.append(sigma)
        del model
        torch.cuda.empty_cache()

    P = np.stack(preds)                     # (R, N, 19)
    S = np.stack(sigmas)
    mu = P.mean(0)
    var_mix = (S ** 2).mean(0) + P.var(0)   # aleatoric mean + epistemic spread
    sigma = np.sqrt(var_mix)

    res = eh.evaluate(mu, meta["labels"], meta["snrg"], meta["object_group"],
                      sigma=sigma, split=a.split)
    print(eh.format_table(res))
    if a.out:
        eh.save(a.out, res)
    return res


if __name__ == "__main__":
    main()
