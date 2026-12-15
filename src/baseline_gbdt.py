"""SHBoost-style GBDT baseline (sklearn HistGradientBoostingRegressor).

The SHBoost paper boosts shallow trees on spectral pixels; without xgboost we use
sklearn's HistGradientBoostingRegressor (noted as a substitute) on the dataset's
256-component PCA features (train_pca.npy), one model per target. Same
train/valid split, same eval_harness. CPU, RSS-cheap.

Usage: python -m src.baseline_gbdt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import psutil
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_mmap as dm
from src import eval_harness as eh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--out", default="results/baselines/gbdt")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    Xtr = np.load("dataset/train_pca.npy", mmap_mode="r")
    Xva = np.load("dataset/valid_pca.npy", mmap_mode="r")
    meta_tr = dm.load_meta("train")
    meta_va = dm.load_meta("valid")
    lmean, lstd = dm.train_label_stats()

    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xva = np.asarray(Xva, dtype=np.float32)
    theta_tr = (meta_tr["labels"] - lmean) / lstd

    preds, sigmas = [], []
    for k, name in enumerate(dm.TARGETS):
        m = HistGradientBoostingRegressor(
            max_iter=a.iters, learning_rate=0.1, max_leaf_nodes=63,
            early_stopping=True, validation_fraction=0.1, random_state=0)
        m.fit(Xtr, theta_tr[:, k])
        th_va = m.predict(Xva)
        # residual std on a train holdout via the internal OOB? use train resid
        th_tr_hat = m.predict(Xtr)
        preds.append(th_va)
        sigmas.append(np.full(len(th_va), max(th_tr_hat.std() * 0.15,
                                             np.std(theta_tr[:, k] - th_tr_hat) + 1e-3)))
        print(f"[gbdt] {name:8s} valid_mae_std "
              f"{np.abs(th_va - (meta_va['labels'][:, k] - lmean[k]) / lstd[k]).mean():.4f} "
              f"{time.time()-t0:.0f}s rss {psutil.Process().memory_info().rss/2**30:.2f}GB",
              flush=True)
    pred = np.stack(preds, 1) * lstd + lmean
    sigma = np.stack(sigmas, 1) * lstd
    res = eh.evaluate(pred.astype(np.float32), meta_va["labels"], meta_va["snrg"],
                      meta_va["object_group"], sigma=sigma.astype(np.float32),
                      split="valid")
    np.savez(os.path.join(a.out, "valid_preds.npz"), pred=pred.astype(np.float32),
             sigma=sigma.astype(np.float32), true=meta_va["labels"])
    print(eh.format_table(res))
    print(f"[gbdt] DONE composite={res['overall']['composite']:.4f} "
          f"wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
