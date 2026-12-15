"""Publication-quality diagnostic figures from saved test/valid results.

Reads results/runs/<tag>/test_results.json (+valid_preds.npz where useful) and
writes results/final_figures/*.png at 300 dpi. Palette: validated dataviz slots.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import eval_harness as eh

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TXT, SEC, GRID = "#1f2933", "#52606d", "#e4e7eb"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": SEC, "axes.labelcolor": TXT,
    "text.color": TXT, "xtick.color": SEC, "ytick.color": SEC,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def fig_mae_bars(runs: dict, out):
    """Per-parameter MAE: final vs best baseline."""
    n = len(eh.TARGETS)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    w = 0.8 / len(runs)
    for k, (name, res) in enumerate(runs.items()):
        mae = [res["overall"]["per_param"][t]["mae"] for t in eh.TARGETS]
        ax.bar(np.arange(n) + k * w - 0.4 + w / 2, mae, width=w,
               color=[BLUE, ORANGE, AQUA][k % 3], label=name)
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels([t.replace("[K]", "") for t in eh.TARGETS], rotation=60,
                       ha="right")
    ax.set_ylabel("MAE (physical units)")
    ax.legend(frameon=False)
    ax.set_title("Per-parameter test MAE")
    fig.savefig(out)
    plt.close(fig)


def fig_residual_dists(pred_npz, res, out):
    d = np.load(pred_npz)
    pred, true = d["pred"], d["true"]
    params = ["Teff[K]", "Logg", "FeH", "RV"] + eh.ELEMENTS[:6]
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for ax, t in zip(axes.ravel(), params):
        i = eh.TARGETS.index(t)
        r = pred[:, i] - true[:, i]
        sd = eh.label_normalizers()[1][i]
        ax.hist(r / sd, bins=80, color=BLUE, alpha=0.85)
        ax.axvline(0, color=TXT, lw=1)
        ax.set_title(t.replace("[K]", ""), fontsize=8)
        ax.set_yticks([])
    for ax in axes[-1]:
        ax.set_xlabel("residual / train σ")
    fig.suptitle("Residual distributions (standardized)", y=1.02)
    fig.savefig(out)
    plt.close(fig)


def fig_sn_strat(res, out):
    order = [n for n, _, _ in eh.SNRG_SLICES]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    x = np.arange(len(order))
    comp = [res["slices"]["snrg"][n]["composite"] for n in order]
    n = [res["slices"]["snrg"][n]["n"] for n in order]
    ax.bar(x, comp, color=BLUE, width=0.62)
    for xi, c, ni in zip(x, comp, n):
        ax.text(xi, c, f"n={ni:,}", ha="center", va="bottom", fontsize=7, color=SEC)
    ax.set_xticks(x)
    ax.set_xticklabels([f"S/N {o}" for o in order])
    ax.set_ylabel("composite error")
    ax.set_title("Composite MAE by S/N regime")
    fig.savefig(out)
    plt.close(fig)


def fig_calibration(res, out):
    c = res["calibration"]
    if c is None:
        return
    z = [v["std_z"] for v in c["per_param"].values()]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.bar(np.arange(len(z)), z, color=BLUE, width=0.62)
    ax.axhline(1.0, color=ORANGE, lw=1.4)
    ax.axhspan(0.9, 1.1, color=ORANGE, alpha=0.12)
    ax.set_xticks(np.arange(len(z)))
    ax.set_xticklabels([t.replace("[K]", "") for t in eh.TARGETS], rotation=60,
                       ha="right", fontsize=7)
    ax.set_ylabel("std of standardized residual")
    ax.set_title(f"Uncertainty calibration (cov68={c['mean_cov68']:.2f}, "
                 f"cov95={c['mean_cov95']:.2f})")
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True, help="results/runs/<tag> of final model")
    ap.add_argument("--baseline", default="results/runs/specte_base")
    ap.add_argument("--split", default="test",
                    choices=["test", "valid"])
    a = ap.parse_args()
    out_dir = "results/final_figures"
    os.makedirs(out_dir, exist_ok=True)

    def load(run):
        if a.split == "test":
            return json.load(open(os.path.join(run, "test_results.json")))
        return json.load(open(os.path.join(run, "metrics.json")))["best_valid"]

    final = load(a.final)
    base = load(a.baseline)
    fig_mae_bars({"final": final, "SpecTE (repro)": base},
                 os.path.join(out_dir, "mae_bars.png"))
    fig_sn_strat(final, os.path.join(out_dir, "snr_stratification.png"))
    fig_calibration(final, os.path.join(out_dir, "calibration.png"))
    pn = os.path.join(a.final, "valid_preds.npz")
    if os.path.exists(pn) and a.split == "valid":
        fig_residual_dists(pn, final, os.path.join(out_dir, "residual_dists.png"))
    print("figures ->", out_dir)


if __name__ == "__main__":
    main()
