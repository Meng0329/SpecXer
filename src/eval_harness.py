"""FROZEN evaluation harness for the LAMOST 19-parameter task (Stage 0).

*** DO NOT MODIFY DURING STAGE 1 / STAGE 2 RSI ITERATIONS ***

Contract
--------
``evaluate(pred, target, snrg, object_group, sigma=None, split="valid")``

* ``pred``/``target``: (N, 19) arrays in **physical units**, column order
  ``TARGETS`` = RV, Teff[K], Logg, FeH, CH ... NiH.
* ``snrg``: (N,) LAMOST g-band S/N.
* ``object_group``: (N,) object id (same id == same star).
* ``sigma``: optional (N, 19) predicted 1-sigma uncertainty in physical units.

Metrics (program.md §1):
1. Per-parameter MAE / RMSE / residual bias mu / sigma / sigma_MAD (1.4826*MAD).
2. [X/Fe] residual MAE and sigma_MAD for the 15 elements:
   (pred_[X/H]-pred_FeH) - (true_[X/H]-true_FeH).
3. Stratified slices: snrg <12 / 12-30 / 30-60 / 60-120 / >=120;
   FeH <-1.0 / -1.0..-0.5 / -0.5..0.0 / >0.0; Logg dwarf (>=3.8) vs giant (<3.8).
4. Object-level repeat consistency sigma_repeat (within-object std over
   multi-observation stars).
5. Uncertainty calibration: std of standardized residual (target ~1.0) and
   68%/95% empirical coverage when sigma is provided.

Composite Validation Score (lower is better): mean over the 19 parameters of
MAE_p / std_p, where std_p is the TRAIN-split label std (frozen normalizer,
loaded from dataset/membership.csv; identical across all evaluations).
"""
from __future__ import annotations

import datetime
import json
import os

import numpy as np
import pandas as pd

TARGETS = [
    "RV", "Teff[K]", "Logg", "FeH",
    "CH", "NH", "OH", "NaH", "MgH", "AlH", "SiH", "SH",
    "KH", "CaH", "TiH", "VH", "CrH", "MnH", "NiH",
]
N_TARGET = len(TARGETS)
ELEMENTS = TARGETS[4:]
IDX_RV, IDX_TEFF, IDX_LOGG, IDX_FEH = 0, 1, 2, 3

SNRG_SLICES = [("<12", -np.inf, 12.0), ("12-30", 12.0, 30.0),
               ("30-60", 30.0, 60.0), ("60-120", 60.0, 120.0),
               (">=120", 120.0, np.inf)]
FEH_SLICES = [("<-1.0", -np.inf, -1.0), ("-1.0..-0.5", -1.0, -0.5),
              ("-0.5..0.0", -0.5, 0.0), (">0.0", 0.0, np.inf)]
LOGG_SLICES = [("giant_lt3.8", -np.inf, 3.8), ("dwarf_ge3.8", 3.8, np.inf)]

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MEMBERSHIP = os.path.join(_ROOT, "dataset", "membership.csv")
_LABEL_MEAN: np.ndarray | None = None
_LABEL_STD: np.ndarray | None = None


def label_normalizers() -> tuple[np.ndarray, np.ndarray]:
    """(mean, std) per target in physical units, TRAIN split only (frozen)."""
    global _LABEL_MEAN, _LABEL_STD
    if _LABEL_STD is None:
        m = pd.read_csv(_MEMBERSHIP, usecols=["split", *TARGETS])
        tr = m[m["split"] == "train"]
        _LABEL_MEAN = tr[TARGETS].mean().to_numpy(np.float64)
        _LABEL_STD = tr[TARGETS].std(ddof=1).to_numpy(np.float64)
    return _LABEL_MEAN.copy(), _LABEL_STD.copy()


def _as_2d(a, name):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != N_TARGET:
        raise ValueError(f"{name} must be (N, {N_TARGET}), got {a.shape}")
    return a


def _stats(resid: np.ndarray) -> dict:
    if resid.size == 0:
        return {k: float("nan") for k in ("mae", "rmse", "bias", "std", "sigma_mad")}
    med = np.median(resid)
    return {
        "mae": float(np.mean(np.abs(resid))),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "bias": float(np.mean(resid)),
        "std": float(np.std(resid, ddof=1)) if resid.size > 1 else 0.0,
        "sigma_mad": float(1.4826 * np.median(np.abs(resid - med))),
    }


def _xfe_residuals(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """(N, 15) [X/Fe] residual: (pred_X - pred_Fe) - (true_X - true_Fe)."""
    return (pred[:, 4:] - pred[:, [IDX_FEH]]) - (target[:, 4:] - target[:, [IDX_FEH]])


def _slice_block(pred, target, sd):
    mae = np.mean(np.abs(pred - target), axis=0)
    xfe = _xfe_residuals(pred, target)
    xfe_mae = np.mean(np.abs(xfe), axis=0)
    return {
        "n": int(pred.shape[0]),
        "composite": float(np.mean(mae / sd)),
        "mae_per_param": {t: float(v) for t, v in zip(TARGETS, mae)},
        "mae_rv": float(mae[IDX_RV]), "mae_teff": float(mae[IDX_TEFF]),
        "mae_logg": float(mae[IDX_LOGG]), "mae_feh": float(mae[IDX_FEH]),
        "mae_abund_mean": float(np.mean(mae[4:])),
        "mae_xfe_mean": float(np.mean(xfe_mae)),
        "sigma_mad_xfe_mean": float(np.mean(1.4826 * np.median(
            np.abs(xfe - np.median(xfe, axis=0)), axis=0))),
    }


def _repeat_block(pred: np.ndarray, object_group, sd) -> dict | None:
    df = pd.DataFrame(pred, columns=TARGETS)
    df["g"] = np.asarray(object_group)
    counts = df.groupby("g", sort=False).size()
    multi = counts[counts > 1].index
    if len(multi) == 0:
        return None
    sub = df[df["g"].isin(multi)]
    gstd = sub.groupby("g", sort=False)[TARGETS].std(ddof=0)
    per_param = gstd.mean().to_numpy(np.float64)
    return {
        "n_objects": int(len(multi)),
        "n_rows": int(len(sub)),
        "sigma_repeat": {t: float(v) for t, v in zip(TARGETS, per_param)},
        "composite": float(np.mean(per_param / sd)),
        "sigma_repeat_feh": float(per_param[IDX_FEH]),
    }


def _calibration_block(pred, target, sigma) -> dict:
    z = (target - pred) / sigma
    per_param = {}
    for i, t in enumerate(TARGETS):
        zi = z[:, i]
        per_param[t] = {
            "std_z": float(np.std(zi, ddof=1)),
            "cov68": float(np.mean(np.abs(zi) <= 1.0)),
            "cov95": float(np.mean(np.abs(zi) <= 1.96)),
        }
    return {
        "per_param": per_param,
        "mean_std_z": float(np.mean([v["std_z"] for v in per_param.values()])),
        "mean_cov68": float(np.mean([v["cov68"] for v in per_param.values()])),
        "mean_cov95": float(np.mean([v["cov95"] for v in per_param.values()])),
    }


def evaluate(pred, target, snrg, object_group, sigma=None, split="valid") -> dict:
    pred = _as_2d(pred, "pred")
    target = _as_2d(target, "target")
    n = pred.shape[0]
    if target.shape[0] != n:
        raise ValueError("pred/target row mismatch")
    snrg = np.asarray(snrg, dtype=np.float64).reshape(-1)
    _, sd = label_normalizers()

    resid = pred - target
    per_param = {t: _stats(resid[:, i]) for i, t in enumerate(TARGETS)}
    overall = {
        "n": n,
        "composite": float(np.mean([per_param[t]["mae"] for t in TARGETS] / sd)),
        "per_param": per_param,
    }

    xfe = _xfe_residuals(pred, target)
    xfe_block = {
        "mae_per_element": {t: float(np.mean(np.abs(xfe[:, i])))
                            for i, t in enumerate(ELEMENTS)},
        "sigma_mad_per_element": {t: float(1.4826 * np.median(np.abs(
            xfe[:, i] - np.median(xfe[:, i])))) for i, t in enumerate(ELEMENTS)},
    }
    xfe_block["mae_mean"] = float(np.mean(list(xfe_block["mae_per_element"].values())))
    xfe_block["sigma_mad_mean"] = float(
        np.mean(list(xfe_block["sigma_mad_per_element"].values())))

    slices = {"snrg": {}, "feh": {}, "logg": {}}
    for name, lo, hi in SNRG_SLICES:
        m = (snrg >= lo) & (snrg < hi)
        if m.any():
            slices["snrg"][name] = _slice_block(pred[m], target[m], sd)
    feh = target[:, IDX_FEH]
    for name, lo, hi in FEH_SLICES:
        m = (feh >= lo) & (feh < hi)
        if m.any():
            slices["feh"][name] = _slice_block(pred[m], target[m], sd)
    logg = target[:, IDX_LOGG]
    for name, lo, hi in LOGG_SLICES:
        m = (logg >= lo) & (logg < hi)
        if m.any():
            slices["logg"][name] = _slice_block(pred[m], target[m], sd)

    rep = _repeat_block(pred, object_group, sd)

    calib = None
    if sigma is not None:
        sigma = _as_2d(sigma, "sigma")
        calib = _calibration_block(pred, target, sigma)

    return {
        "split": split,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "overall": overall,
        "xfe": xfe_block,
        "slices": slices,
        "repeat": rep,
        "calibration": calib,
    }


def format_table(res: dict) -> str:
    """Human-readable summary (goes to the experiment log / stdout)."""
    o = res["overall"]
    lines = [f"== eval [{res['split']}] n={o['n']} composite={o['composite']:.4f} =="]
    hdr = "param      MAE      RMSE      bias      std     sigMAD"
    lines.append(hdr)
    for t in TARGETS:
        s = o["per_param"][t]
        lines.append(f"{t:<9} {s['mae']:8.4f} {s['rmse']:9.4f} "
                     f"{s['bias']:9.4f} {s['std']:9.4f} {s['sigma_mad']:9.4f}")
    x = res["xfe"]
    lines.append(f"[X/Fe] MAE mean={x['mae_mean']:.4f}  sigma_MAD mean={x['sigma_mad_mean']:.4f}")
    for grp, order in (("snrg", SNRG_SLICES), ("feh", FEH_SLICES), ("logg", LOGG_SLICES)):
        parts = []
        for name, _, _ in order:
            b = res["slices"][grp].get(name)
            if b:
                parts.append(f"{name}: comp={b['composite']:.3f} n={b['n']}")
        lines.append(f"[{grp}] " + " | ".join(parts))
    if res.get("repeat"):
        r = res["repeat"]
        lines.append(f"[repeat] n_obj={r['n_objects']} composite={r['composite']:.4f} "
                     f"sig_rep(FeH)={r['sigma_repeat_feh']:.4f}")
    if res.get("calibration"):
        c = res["calibration"]
        lines.append(f"[calib] mean_std_z={c['mean_std_z']:.3f} "
                     f"cov68={c['mean_cov68']:.3f} cov95={c['mean_cov95']:.3f}")
    return "\n".join(lines)


def save(path: str, res: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    # Self-test with synthetic data (Stage 0 verification).
    rng = np.random.default_rng(0)
    _, sd = label_normalizers()
    n = 4000
    target = rng.normal(0.0, 1.0, (n, N_TARGET)) * sd * 0.0
    base = pd.read_csv(_MEMBERSHIP, usecols=["split", *TARGETS])
    base = base[base["split"] == "valid"].reset_index(drop=True).head(n)
    target = base[TARGETS].to_numpy(np.float64)
    pred = target + rng.normal(0, 0.1, target.shape) * sd
    snrg = np.full(n, 25.0)
    og = np.repeat(np.arange(n // 2), 2)
    sigma = np.full_like(target, 0.15) * sd
    res = evaluate(pred, target, snrg, og, sigma=sigma)
    print(format_table(res))
    print("SELF-TEST OK")
