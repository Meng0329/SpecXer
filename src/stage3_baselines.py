"""Stage 3 test replay for the non-torch baselines (SHBoost-style GBDT, The Cannon).

Runs ONCE under the locked Stage-3 protocol (guard flag required). The Cannon
reuses the W.npy fitted on train during Stage 0-1 (no refit); GBDT refits on
train with the identical deterministic configuration (random_state=0) and
predicts test. No tuning happens here — hyperparameters are frozen from the
valid-phase runs.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import psutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_mmap as dm
from src import eval_harness as eh
from src.baseline_cannon import quad_features, quad_jac


def run_cannon(args):
    t0 = time.time()
    lmean, lstd = dm.train_label_stats()
    W = np.load(os.path.join(args.cannon_dir, "W.npy"))          # (210, 3450)
    # honest sigma: frozen train-side residual std (recomputed on train only)
    Xt = np.load("dataset/train_flux.npy", mmap_mode="r")
    meta = dm.load_meta("train")
    n = Xt.shape[0]
    sub = np.random.default_rng(0).choice(n, 20000, replace=False)
    th_tr = np.zeros((len(sub), 19))
    Xs = np.asarray(Xt[np.sort(sub)], dtype=np.float64)
    for _ in range(8):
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
    del Xs, th_tr
    # ---- infer labels on TEST by Gauss-Newton (read here, once)
    Xv = np.load("dataset/test_flux.npy", mmap_mode="r")
    meta_v = dm.load_meta("test")
    nv = Xv.shape[0]
    theta = np.zeros((nv, 19), dtype=np.float64)
    B = 1024
    for it in range(8):
        for s in range(0, nv, B):
            e = min(s + B, nv)
            Xc = np.asarray(Xv[s:e], dtype=np.float64)
            Phi = quad_features(theta[s:e])
            r = Xc - Phi @ W
            JPhi = quad_jac(theta[s:e])
            J = np.matmul(JPhi.transpose(0, 2, 1), W)
            JtJ = J @ J.transpose(0, 2, 1)
            JtJ[:, np.arange(19), np.arange(19)] += 1e-4
            Jtr = (J @ r[..., None])[..., 0]
            theta[s:e] += np.linalg.solve(JtJ, Jtr[..., None])[..., 0]
        print(f"[cannon-test] GN iter {it+1} {time.time()-t0:.0f}s "
              f"rss {psutil.Process().memory_info().rss/2**30:.2f}GB", flush=True)
    pred = (theta * lstd + lmean).astype(np.float32)
    sigma = np.tile(sig_p, (nv, 1)).astype(np.float32)
    res = eh.evaluate(pred, meta_v["labels"], meta_v["snrg"],
                      meta_v["object_group"], sigma=sigma, split="test")
    np.savez(os.path.join(args.cannon_dir, "test_preds.npz"),
             pred=pred, sigma=sigma, true=meta_v["labels"])
    eh.save(os.path.join(args.cannon_dir, "test_results.json"), res)
    print(eh.format_table(res))
    print(f"[cannon-test] composite={res['overall']['composite']:.4f}", flush=True)


def run_gbdt(args):
    from sklearn.ensemble import HistGradientBoostingRegressor
    t0 = time.time()
    Xtr = np.asarray(np.load("dataset/train_pca.npy", mmap_mode="r"), dtype=np.float32)
    Xte = np.asarray(np.load("dataset/test_pca.npy", mmap_mode="r"), dtype=np.float32)
    meta_tr = dm.load_meta("train")
    meta_te = dm.load_meta("test")
    lmean, lstd = dm.train_label_stats()
    theta_tr = (meta_tr["labels"] - lmean) / lstd
    out = args.gbdt_dir
    os.makedirs(out, exist_ok=True)
    preds, sigmas = [], []
    for k, name in enumerate(dm.TARGETS):
        m = HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.1, max_leaf_nodes=63,
            early_stopping=True, validation_fraction=0.1, random_state=0)
        m.fit(Xtr, theta_tr[:, k])
        th_te = m.predict(Xte)
        th_tr_hat = m.predict(Xtr)
        preds.append(th_te)
        sigmas.append(np.full(len(th_te), max(th_tr_hat.std() * 0.15,
                            np.std(theta_tr[:, k] - th_tr_hat) + 1e-3)))
        print(f"[gbdt-test] {name:8s} {time.time()-t0:.0f}s "
              f"rss {psutil.Process().memory_info().rss/2**30:.2f}GB", flush=True)
    pred = (np.stack(preds, 1) * lstd + lmean).astype(np.float32)
    sigma = (np.stack(sigmas, 1) * lstd).astype(np.float32)
    res = eh.evaluate(pred, meta_te["labels"], meta_te["snrg"],
                      meta_te["object_group"], sigma=sigma, split="test")
    np.savez(os.path.join(out, "test_preds.npz"), pred=pred, sigma=sigma,
             true=meta_te["labels"])
    eh.save(os.path.join(out, "test_results.json"), res)
    print(eh.format_table(res))
    print(f"[gbdt-test] composite={res['overall']['composite']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True, choices=["cannon", "gbdt"])
    ap.add_argument("--cannon-dir", default="results/baselines/cannon")
    ap.add_argument("--gbdt-dir", default="results/baselines/gbdt")
    ap.add_argument("--i-am-in-stage-3", action="store_true", dest="i_am_in_stage_3")
    a = ap.parse_args()
    if not a.i_am_in_stage_3:
        raise SystemExit("refusing: test split is Stage-3 only; pass --i-am-in-stage-3")
    (run_cannon if a.which == "cannon" else run_gbdt)(a)


if __name__ == "__main__":
    main()
