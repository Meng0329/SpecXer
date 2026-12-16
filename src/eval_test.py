"""Stage 3 locked-model replay on test_flux.npy (run ONCE per locked model).

Rebuilds the exact model (backbone + adaptation wrappers) from a run's
metrics.json/best.pt, replays test, and writes results/test_<tag>.json.
The test split is read here and only here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import psutil
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_mmap as dm
from src import eval_harness as eh
from src.models import build_model
from src.models.adapters import XFeHead, ArtifactGate
from src.train import predict_split


def build_from_run(run_dir, device):
    metrics = json.load(open(os.path.join(run_dir, "metrics.json")))
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location=device,
                    weights_only=False)
    a = ck["args"]
    model = build_model(a["model"], **ck.get("arch", {}))
    if a.get("artifact_gate"):
        model = ArtifactGate(model)
    if a.get("xfe_head"):
        model = XFeHead(model)
    model = model.to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, metrics, ck


def make_cov(X, snrg, stats):
    s1 = torch.as_tensor(snrg, dtype=torch.float32, device=X.device)
    cols = [torch.stack([X.mean(1), X.std(1), X.amax(1), X.amin(1)], 1),
            torch.stack([s1 / 100.0, torch.log10(1.0 + s1)], 1)]
    c = torch.cat(cols, 1)
    if isinstance(stats, dict):
        cm, cs = stats["mean"], stats["std"]
    else:
        cm, cs = stats
    return (c - torch.as_tensor(cm, device=X.device)) / torch.as_tensor(cs, device=X.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/runs/<tag>")
    ap.add_argument("--out", default=None)
    ap.add_argument("--i-am-in-stage-3", action="store_true",
                    dest="i_am_in_stage_3",
                    help="required acknowledgment: test is one-shot, Stage-3 only")
    a = ap.parse_args()
    if not a.i_am_in_stage_3:
        raise SystemExit("refusing: test split is Stage-3 only; pass --i-am-in-stage-3")
    device = torch.device("cuda")
    model, metrics, ck = build_from_run(a.run, device)
    args = ck["args"]
    lmean, lstd = dm.train_label_stats()

    Xte = dm.stage_flux_to_device("test", device)
    meta = dm.load_meta("test")
    Cov = None
    if args.get("covariates") and metrics.get("cov_stats") is not None:
        Cov = make_cov(Xte, meta["snrg"], metrics["cov_stats"])
    log_nu = ck.get("log_nu")
    if log_nu is not None:
        log_nu = log_nu.to(device)
    pred, sigma = predict_split(model, Xte, Cov, lmean, lstd,
                                batch=args.get("eval_batch", 2048), log_nu=log_nu)
    if ck.get("calib_scale") is not None:
        sigma = sigma * np.asarray(ck["calib_scale"])[None, :]
    res = eh.evaluate(pred, meta["labels"], meta["snrg"], meta["object_group"],
                      sigma=sigma, split="test")
    out = a.out or os.path.join(a.run, "test_results.json")
    eh.save(out, res)
    np.savez(os.path.join(a.run, "test_preds.npz"), pred=pred, sigma=sigma,
             true=meta["labels"])
    print(eh.format_table(res))
    print(f"[test] rss={psutil.Process().memory_info().rss/2**30:.2f}GB -> {out}")


if __name__ == "__main__":
    main()
