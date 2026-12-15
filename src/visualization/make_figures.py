#!/usr/bin/env python3
"""Regenerate the analysis figures for the LAMOST dataset summary.

Usage:
    python make_figures.py [--data-dir /data/mzb/lamost/dataset] [--out-dir .]

Figures produced (all 150 dpi PNG, light theme, single-hue sequential):
    fig_labels.png        label distributions + spectra-per-object
    fig_kiel.png          Teff-log g density (Kiel diagram)
    fig_pca_variance.png  scree + cumulative explained variance
    fig_pcs.png           PC0-PC2 colored by Teff, PC1 vs RV
    fig_abund_corr.png    pairwise correlation of the 16 abundance labels

All statistics are computed from the dataset files directly; no values are
hard-coded.
"""
from __future__ import annotations

import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Validated light-mode palette (categorical slots 1-2) + recessive inks
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
TXT = "#191919"
SEC = "#666666"
GRID = "#dddddd"

ABUND = ["FeH", "CH", "NH", "OH", "NaH", "MgH", "AlH", "SiH",
         "SH", "KH", "CaH", "TiH", "VH", "CrH", "MnH", "NiH"]


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc", "axes.labelcolor": TXT,
        "text.color": TXT, "xtick.color": SEC, "ytick.color": SEC,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    })


def fig_labels(m: pd.DataFrame, out: pathlib.Path) -> None:
    per = m.groupby("object_group").size()
    specs = [
        ("Teff[K]", "T_eff [K]", "{:,.0f}"),
        ("Logg", "log g [dex]", "{:.2f}"),
        ("FeH", "[Fe/H] [dex]", "{:+.2f}"),
        ("RV", "v_rad [km/s]", "{:+.1f}"),
        ("snrg", "S/N (g band)", "{:.0f}"),
        (None, "Spectra per object", None),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, (col, lab, fmt) in zip(axes.flat, specs):
        if col is None:
            vals = per.value_counts().sort_index()
            ax.bar(vals.index, vals.values, color=BLUE, width=0.8, linewidth=0)
            ax.set_yscale("log")
            ax.set_xlim(0.3, 36)
            ax.set_xlabel(lab)
            ax.set_ylabel("Objects (log scale)")
            ax.text(0.98, 0.95, f"{int((per > 1).sum())} objects with >1 spectrum",
                    ha="right", va="top", transform=ax.transAxes, fontsize=9)
            continue
        ax.hist(m[col], bins=60, color=BLUE, linewidth=0)
        ax.set_xlabel(lab)
        ax.set_ylabel("Spectra")
        med = m[col].median()
        ax.axvline(med, color=ORANGE, lw=1.4, ls="--")
        ax.text(0.98, 0.95, "median " + fmt.format(med),
                ha="right", va="top", transform=ax.transAxes, fontsize=9)
        if col == "snrg":
            ax.axvline(999, color=SEC, lw=1, ls=":")
    fig.suptitle(
        f"Label and observation-multiplicity distributions — "
        f"{len(m):,} spectra / {m.object_group.nunique():,} objects",
        fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig_labels.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_kiel(m: pd.DataFrame, out: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    hb = ax.hexbin(m["Teff[K]"], m["Logg"], gridsize=140, cmap="Blues",
                   mincnt=1, linewidths=0)
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("Spectra per hexbin", color=SEC)
    cb.ax.tick_params(labelsize=9)
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("T_eff [K]")
    ax.set_ylabel("log g [dex]")
    ax.set_title("Kiel diagram (T_eff–log g density)")
    fig.tight_layout()
    fig.savefig(out / "fig_kiel.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_pca_variance(data: pathlib.Path, out: pathlib.Path) -> None:
    ev = np.load(data / "transforms.npz")["eigenvalues"]
    # total variance == n_pixels for per-pixel-standardised spectra
    tot = float(np.load(data / "transforms.npz")["components"].shape[1])
    cum = np.cumsum(ev) / tot * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(np.arange(1, len(ev) + 1), ev, color=BLUE, lw=1.6)
    a1.set_yscale("log")
    a1.set_xlabel("Principal component index")
    a1.set_ylabel("Eigenvalue (variance)")
    a1.set_title(f"Scree ({len(ev)} PCs)")
    a2.plot(np.arange(1, len(ev) + 1), cum, color=BLUE, lw=1.6)
    for k in [1, 2, 5, 10, 50, 100, len(ev)]:
        a2.plot(k, cum[k - 1], "o", ms=5, color=ORANGE)
        a2.annotate(f"{k} PCs\n{cum[k - 1]:.1f}%", (k, cum[k - 1]),
                    textcoords="offset points", xytext=(6, 8), fontsize=8)
    a2.set_xlabel("Number of PCs")
    a2.set_ylabel("Cumulative variance explained [%]")
    a2.set_title("Cumulative variance captured")
    fig.tight_layout()
    fig.savefig(out / "fig_pca_variance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_pcs(m: pd.DataFrame, data: pathlib.Path, out: pathlib.Path,
            n: int = 20000) -> None:
    sub = m[m.split == "train"].reset_index(drop=True)[:n]
    p = np.asarray(np.load(data / "train_pca.npy", mmap_mode="r")[:n])
    r_teff = np.corrcoef(p[:, 0], sub["Teff[K]"])[0, 1]
    r_rv = np.corrcoef(p[:, 1], sub["RV"])[0, 1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.5))
    s1 = a1.scatter(p[:, 0], p[:, 2], c=sub["Teff[K]"], s=3, cmap="Blues",
                    alpha=.5, linewidths=0)
    cbar = fig.colorbar(s1, ax=a1, pad=0.02, label="T_eff [K]")
    cbar.ax.tick_params(labelsize=9)
    a1.set_xlabel("PC0")
    a1.set_ylabel("PC2")
    a1.set_title(f"PC0–PC2 plane, colored by T_eff  (r = {r_teff:+.2f})")
    a2.scatter(p[:, 1], sub["RV"], s=3, color=AQUA, alpha=.5, linewidths=0)
    a2.set_xlabel("PC1")
    a2.set_ylabel("v_rad [km/s]")
    a2.set_title(f"PC1 vs radial velocity  (r = {r_rv:+.2f})")
    fig.tight_layout()
    fig.savefig(out / "fig_pcs.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_abund_corr(m: pd.DataFrame, out: pathlib.Path) -> None:
    C = m[ABUND].corr().values
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    ax.imshow(C, cmap="Blues", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(len(ABUND)))
    ax.set_yticks(range(len(ABUND)))
    ax.set_xticklabels(ABUND, rotation=45, ha="right")
    ax.set_yticklabels(ABUND)
    for i in range(len(ABUND)):
        for j in range(len(ABUND)):
            v = C[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.82 else TXT)
    ax.set_title("Pairwise label correlations (16 abundances)")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out / "fig_abund_corr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/data/mzb/lamost/dataset")
    ap.add_argument("--out-dir", default=str(pathlib.Path(__file__).parent))
    args = ap.parse_args()

    data = pathlib.Path(args.data_dir)
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    setup_style()
    m = pd.read_csv(data / "membership.csv")
    fig_labels(m, out)
    fig_kiel(m, out)
    fig_pca_variance(data, out)
    fig_pcs(m, data, out)
    fig_abund_corr(m, out)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
