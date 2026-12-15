"""The Cannon baseline: quadratic-in-labels spectral generation model.

Generative direction (Ness et al. 2015): flux_j = f_j(theta) + noise with
f_j quadratic in the 19 standardized labels. Fit by least squares on train,
then infer labels for valid spectra by Gauss-Newton on the per-spectrum
likelihood. Same eval_harness as everything else. CPU, RSS-cheap.

Usage: python -m src.baseline_cannon --iters 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import psutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_mmap as dm
from src import eval_harness as eh


def quad_features(theta):
    """theta (..., 19) -> Phi (..., 210): [1, t, t*t (upper incl diag)]."""
    one = np.ones((*theta.shape[:-1], 1), dtype=np.float64)
    t = theta.astype(np.float64)
    n = t.shape[-1]
    iu = np.triu_indices(n)
    tt = (t[..., :, None] * t[..., None, :])[..., iu[0], iu[1]]
    return np.concatenate([one, t, tt], axis=-1)


def quad_jac(theta):
    """d Phi / d theta. theta (B, 19) -> JPhi (B, 210, 19)."""
    B, n = theta.shape
    nf = 1 + n + n * (n + 1) // 2
    J = np.zeros((B, nf, n), dtype=np.float64)
    J[:, 1:1 + n, :] = np.eye(n)
    k = 1 + n
    iu = np.triu_indices(n)
    for f, (i, j) in enumerate(zip(iu[0], iu[1])):
        if i == j:
            J[:, k + f, i] = 2.0 * theta[:, i]
        else:
            J[:, k + f, i] = theta[:, j]
            J[:, k + f, j] = theta[:, i]
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--out", default="results/baselines/cannon")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    lmean, lstd = dm.train_label_stats()

    # ---- fit W (210 x 3450) by least squares over train, streaming by chunks
    Xt = np.load("dataset/train_flux.npy", mmap_mode="r")
    Yt = np.load("dataset/membership.csv") if False else None
    meta = dm.load_meta("train")
    theta_tr = (meta["labels"].astype(np.float64) - lmean) / lstd
    n, L = Xt.shape
    G = np.zeros((210, 210))
    H = np.zeros((210, 3450))
    CH = 16384
    for s in range(0, n, CH):
        e = min(s + CH, n)
        Phi = quad_features(theta_tr[s:e])                 # (m, 210)
        Xc = np.asarray(Xt[s:e], dtype=np.float64)
        G += Phi.T @ Phi
        H += Phi.T @ Xc
    G[np.diag_indices_from(G)] += a.ridge * np.trace(G) / 210
    W = np.linalg.solve(G, H)                              # (210, 3450)
    del G, H
    rss = psutil.Process().memory_info().rss / 2 ** 30
    print(f"[cannon] fit done {time.time()-t0:.0f}s rss {rss:.2f}GB", flush=True)

    # ---- infer labels on valid by Gauss-Newton
    Xv = np.load("dataset/valid_flux.npy", mmap_mode="r")
    meta_v = dm.load_meta("valid")
    nv = Xv.shape[0]
    theta = np.zeros((nv, 19), dtype=np.float64)
    B = 1024
    for it in range(a.iters):
        for s in range(0, nv, B):
            e = min(s + B, nv)
            Xc = np.asarray(Xv[s:e], dtype=np.float64)
            for _ in range(1):                             # single inner step
                Phi = quad_features(theta[s:e])            # (b, 210)
                r = Xc - Phi @ W                            # (b, 3450)
                JPhi = quad_jac(theta[s:e])                 # (b, 210, 19)
                J = np.matmul(JPhi.transpose(0, 2, 1), W)    # (b, 19, 3450) GEMM
                JtJ = J @ J.transpose(0, 2, 1)
                Jtr = (J @ r[..., None])[..., 0]
                JtJ[:, np.arange(19), np.arange(19)] += 1e-4
                theta[s:e] += np.linalg.solve(JtJ, Jtr[..., None])[..., 0]
        mae = np.abs(theta * lstd + lmean - meta_v["labels"]).mean()
        print(f"[cannon] GN iter {it+1} meanMAE {mae:.4f} {time.time()-t0:.0f}s", flush=True)

    pred = theta * lstd + lmean
    # honest sigma: GN-infer 20k TRAIN rows, per-param residual std (no valid use)
    sub = np.random.default_rng(0).choice(n, 20000, replace=False)
    th_tr = np.zeros((len(sub), 19))
    Xs = np.asarray(Xt[np.sort(sub)], dtype=np.float64)
    for _ in range(a.iters):
        for ss in range(0, len(th_tr), 1024):
            ee = min(ss + 1024, len(th_tr))
            Phi = quad_features(th_tr[ss:ee])
            r = Xs[ss:ee] - Phi @ W
            JPhi = quad_jac(th_tr[ss:ee])
            J = np.matmul(JPhi.transpose(0, 2, 1), W)
            JtJ = J @ J.transpose(0, 2, 1)
            JtJ[:, np.arange(19), np.arange(19)] += 1e-4
            Jtr = (J @ r[..., None])[..., 0]
            th_tr[ss:ee] += np.linalg.solve(JtJ, Jtr[..., None])[..., 0]
    sig_p = (th_tr * lstd + lmean - meta["labels"][np.sort(sub)]).std(axis=0)
    sigma = np.tile(sig_p, (nv, 1))
    res_v = eh.evaluate(pred.astype(np.float32), meta_v["labels"], meta_v["snrg"],
                        meta_v["object_group"], sigma=sigma.astype(np.float32),
                        split="valid")
    np.savez(os.path.join(a.out, "valid_preds.npz"), pred=pred.astype(np.float32),
             sigma=sigma.astype(np.float32), true=meta_v["labels"])
    np.save(os.path.join(a.out, "W.npy"), W)
    print(eh.format_table(res_v))
    print(f"[cannon] DONE composite={res_v['overall']['composite']:.4f} "
          f"wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
