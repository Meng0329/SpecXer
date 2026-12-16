"""Spectrum-level multi-epoch co-addition (input-side aggregation).

Standard survey practice: for each object_group with >=2 observations, replace
the individual spectra by their S/N^2-weighted mean FLUX (the co-added
spectrum has higher effective S/N), run the locked model once on the co-added
spectrum, and broadcast the prediction back to every row of the object.
Single-observation objects keep their own spectrum. No labels are used and no
decision is tuned on test (the aggregation rule was chosen on valid in the
prediction-average experiment; flux co-addition uses the same S/N^2 weights).

Usage:
  python3 -m src.spectrum_coadd --split valid --run results/runs/iter23_mpoor3
  python3 -m src.spectrum_coadd --split test --run results/runs/iter23_mpoor3 --i-am-in-stage-3
"""
from __future__ import annotations
import argparse, collections, json, os, sys
import numpy as np
import psutil
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_mmap as dm
from src import eval_harness as eh
from src.train import predict_split
from src.eval_test import build_from_run, make_cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid")
    ap.add_argument("--run", required=True)
    ap.add_argument("--i-am-in-stage-3", action="store_true", dest="i_am_in_stage_3")
    ap.add_argument("--calib-from", default="")
    ap.add_argument("--save-preds", default="")
    a = ap.parse_args()
    if a.split == "test" and not a.i_am_in_stage_3:
        raise SystemExit("refusing: pass --i-am-in-stage-3")

    device = torch.device("cuda")
    model, metrics, ck = build_from_run(a.run, device)
    margs = ck["args"]
    lmean, lstd = dm.train_label_stats()
    meta = dm.load_meta(a.split)
    og = np.asarray(meta["object_group"]); snrg = np.asarray(meta["snrg"], float)
    g = collections.defaultdict(list)
    for i, o in enumerate(og):
        g[o].append(i)
    objs = list(g.keys())
    oid = {o: k for k, o in enumerate(objs)}
    row2obj = np.array([oid[o] for o in og])

    X = dm.stage_flux_to_device(a.split, device)
    n_obj = len(objs)
    Xc = torch.empty((n_obj, X.shape[1]), dtype=X.dtype, device=device)
    snrg_eff = np.empty(n_obj, float)
    for o, rows in g.items():
        k = oid[o]; idx = torch.as_tensor(np.array(rows), device=device)
        if len(rows) == 1:
            Xc[k] = X[idx[0]]
            snrg_eff[k] = snrg[rows[0]]
        else:
            w = torch.as_tensor(snrg[rows] ** 2, dtype=torch.float32, device=device)
            w = w / w.sum()
            Xc[k] = (X[idx] * w[:, None]).sum(0)
            snrg_eff[k] = float(np.sqrt((snrg[rows] ** 2).sum()))
    del X
    torch.cuda.empty_cache()
    print(f"[coadd] {a.split}: {len(og)} rows -> {n_obj} co-added spectra "
          f"({sum(1 for r in g.values() if len(r) >= 2)} multi-obs)", flush=True)

    Cov = None
    if margs.get("covariates") and metrics.get("cov_stats") is not None:
        Cov = make_cov(Xc, snrg_eff, metrics["cov_stats"])
    log_nu = ck.get("log_nu")
    if log_nu is not None:
        log_nu = log_nu.to(device)
    pred_c, sigma_c = predict_split(model, Xc, Cov, lmean, lstd,
                                    batch=margs.get("eval_batch", 2048), log_nu=log_nu)
    if ck.get("calib_scale") is not None:
        sigma_c = sigma_c * np.asarray(ck["calib_scale"])[None, :]
    pred = pred_c[row2obj]; sigma = sigma_c[row2obj]
    if a.calib_from and os.path.exists(a.calib_from):
        fac = json.load(open(a.calib_from))
        sigma = sigma * np.asarray([fac[t] for t in dm.TARGETS])[None, :]
        print(f"[coadd] applied sigma scale {a.calib_from}")
    if a.save_preds:
        np.savez(a.save_preds, pred=pred, sigma=sigma, true=meta["labels"])
    res = eh.evaluate(pred, meta["labels"], meta["snrg"], meta["object_group"],
                      sigma=sigma, split=a.split)
    eh.save(os.path.join(a.run, f"coadd_spectrum_{a.split}_results.json"), res)
    print(eh.format_table(res))
    print(f"[coadd] rss={psutil.Process().memory_info().rss / 2**30:.2f}GB")


if __name__ == "__main__":
    main()
