"""Recompute sigma calibration for an existing run (no retraining).

Why: fit_calib compared standardized labels against physical-unit predictions,
inflating the per-parameter sigma scale ~9x. Runs trained before the fix store a
wrong calib_scale in best.pt and an over-scaled sigma in valid_preds.npz.

This script rebuilds the model from the run, recovers the raw (unscaled) sigma,
refits the per-param scale with the fixed units on the run's own calibration rows
(train split only, held out of fitting), and rewrites valid_preds.npz +
metrics.json best_valid.

Runs without a calibration holdout get a scale fitted on VALID (allowed: valid is
the model-selection split; test is never touched here) and are marked as such.

Usage: python -m src.recalibrate --runs results/runs/iter12_timexer_B2 ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_mmap as dm
from src import eval_harness as eh
from src.eval_test import build_from_run, make_cov
from src.train import predict_split


def refit(model, X, cov, y_phys, lmean, lstd, batch, log_nu):
    """Per-param sigma scale, labels in PHYSICAL units (bug-fixed version)."""
    pred, sigma = predict_split(model, X, cov, lmean, lstd, batch, log_nu)
    z = (y_phys - pred) / sigma
    return np.clip(np.nanstd(z, axis=0, ddof=1), 0.02, 50.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    device = torch.device("cuda")
    lmean, lstd = dm.train_label_stats()

    for r in a.runs:
        ck_path = os.path.join(r, "best.pt")
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        mpath = os.path.join(r, "metrics.json")
        metrics = json.load(open(mpath))
        args = ck["args"]
        model, _, ck = build_from_run(r, device)
        log_nu = ck.get("log_nu")
        c_wrong = ck.get("calib_scale")

        z = np.load(os.path.join(r, "valid_preds.npz"))
        sig = z["sigma"].astype(np.float64)
        if c_wrong is not None:
            sig = sig / np.asarray(c_wrong, dtype=np.float64)[None, :]  # undo old scale

        # calibration rows: the run's own train holdout, else valid (documented)
        if (args.get("calib_frac") or 0) > 0:
            X = dm.stage_flux_to_device("train", device)
            meta_tr = dm.load_meta("train")
            Cov = make_cov(X, meta_tr["snrg"], metrics["cov_stats"]) \
                if metrics.get("cov_stats") else None
            og = np.asarray(meta_tr["object_group"])
            uniq = np.unique(og)
            n_cal = max(1, int(len(uniq) * args["calib_frac"]))
            cal_objs = uniq[-n_cal:]          # original (pre-fix) selection
            cal = np.where(np.isin(og, cal_objs))[0]
            idx = torch.as_tensor(cal, device=device)
            y_phys = meta_tr["labels"][cal]
            c = refit(model, X[idx], Cov[idx] if Cov is not None else None,
                      y_phys, lmean, lstd, 2048, log_nu)
            src = f"train holdout ({len(cal)} rows)"
            del X
            torch.cuda.empty_cache()
        else:
            # fit straight from the saved raw pred/sigma (no GPU pass needed)
            y_phys = z["true"].astype(np.float64)
            zz = (y_phys - z["pred"]) / sig
            c = np.clip(np.nanstd(zz, axis=0, ddof=1), 0.02, 50.0)
            src = "valid (valid-tuned; no train holdout in this run)"

        sig_new = sig * c[None, :]
        meta_va = dm.load_meta("valid")
        res = eh.evaluate(z["pred"].astype(np.float32), meta_va["labels"],
                          meta_va["snrg"], meta_va["object_group"],
                          sigma=sig_new.astype(np.float32), split="valid")
        np.savez(os.path.join(r, "valid_preds.npz"), pred=z["pred"],
                 sigma=sig_new.astype(np.float32), true=z["true"])
        metrics["best_valid"] = res
        metrics["calib_refit"] = {"scale": c.tolist(), "source": src,
                                  "fixed": "units + clip"}
        json.dump(metrics, open(mpath, "w"), indent=1, default=str)
        ck["calib_scale"] = c
        torch.save(ck, ck_path)
        print(f"[{os.path.basename(r)}] refit on {src} -> std_z "
              f"{res['calibration']['mean_std_z']:.3f} cov68 "
              f"{res["calibration"]["mean_cov68"]:.3f} composite "
              f"{res['overall']['composite']:.4f}", flush=True)


if __name__ == "__main__":
    main()
