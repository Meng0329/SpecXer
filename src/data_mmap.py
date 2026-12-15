"""Memory-bounded data pipeline for the LAMOST 19-parameter dataset.

FROZEN data contract (Stage 0). Splits are object-level and leak-free; row i of
``<split>_flux.npy`` corresponds to row i of ``membership.csv`` restricted to
``split`` (verified by construction in dataset/manifest.json and
dataset/DATASET_SUMMARY.md).

CPU RSS hard ceiling: 8.0 GB (see program.md). This module never materialises a
full (167522, 3450) float32 array (2.31 GB) in CPU RAM; the recommended path is
``stage_flux_to_device`` which streams the memmap in chunks straight to GPU VRAM
via a small pinned staging buffer.

Usage:
    import src.data_mmap as dm
    Xtr = dm.stage_flux_to_device("train", "cuda")          # (167522, 3450) on GPU
    meta = dm.load_meta("valid")                            # labels/snrg/object ids
    mean, std = dm.train_label_stats()                       # physical units
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

DATA_DIR = os.environ.get("LAMOST_DATA_DIR", "/data/mzb/lamost/dataset")

FLUX_LEN = 3450
TARGETS = [
    "RV", "Teff[K]", "Logg", "FeH",
    "CH", "NH", "OH", "NaH", "MgH", "AlH", "SiH", "SH",
    "KH", "CaH", "TiH", "VH", "CrH", "MnH", "NiH",
]
ELEMENTS = TARGETS[4:]
N_TARGET = len(TARGETS)
SPLITS = ("train", "valid", "test")
RSS_LIMIT_GB = 8.0


def flux_path(split: str) -> str:
    return os.path.join(DATA_DIR, f"{split}_flux.npy")


def open_flux(split: str) -> np.memmap:
    """Open the flux array as a read-only memmap (no RAM cost)."""
    return np.load(flux_path(split), mmap_mode="r")


def read_membership(split: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(DATA_DIR, "membership.csv"))
    if split is not None:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        df = df[df["split"] == split].reset_index(drop=True)
    return df


def load_meta(split: str) -> dict:
    """Labels (physical units), snrg and object ids aligned to flux rows."""
    df = read_membership(split)
    n = open_flux(split).shape[0]
    if len(df) != n:
        raise RuntimeError(
            f"row mismatch for split {split!r}: membership {len(df)} vs flux {n}"
        )
    return {
        "labels": df[TARGETS].to_numpy(np.float32),
        "snrg": df["snrg"].to_numpy(np.float32),
        "object_group": df["object_group"].to_numpy(),
        "obsid": df["obsid"].to_numpy(),
        "n": n,
    }


_STATS_CACHE: dict | None = None


def train_label_stats() -> tuple[np.ndarray, np.ndarray]:
    """Per-target mean/std (physical units) over the *train* split only."""
    global _STATS_CACHE
    if _STATS_CACHE is None:
        df = read_membership("train")
        mean = df[TARGETS].mean().to_numpy(np.float64)
        std = df[TARGETS].std(ddof=1).to_numpy(np.float64)
        _STATS_CACHE = (mean, std)
    mean, std = _STATS_CACHE
    return mean.copy(), std.copy()


def stage_flux_to_device(
    split: str,
    device: str | torch.device,
    dtype: torch.dtype = torch.float32,
    chunk: int = 4096,
) -> torch.Tensor:
    """Stream a flux memmap onto `device` in row chunks (CPU RSS stays ~chunk*FLUX_LEN*4)."""
    arr = open_flux(split)
    n = int(arr.shape[0])
    assert arr.shape[1] == FLUX_LEN, arr.shape
    out = torch.empty((n, FLUX_LEN), dtype=dtype, device=device)
    buf = np.empty((min(chunk, n), FLUX_LEN), dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        buf[: j - i] = arr[i:j]          # memmap read into small buffer
        out[i:j] = torch.from_numpy(buf[: j - i]).to(device)
    return out
