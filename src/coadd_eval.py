"""Multi-observation (multi-epoch) inference aggregation, evaluation & export.

Rule: for every object_group with >=2 observations, replace each observation's
prediction by the S/N^2-weighted mean of the predictions on all its observations
(single model, no labels used, no test tuning). The rule was selected on VALID
(mean / inverse-sigma / snr^2 / max-S/N compared; max-S/N and snr^2 win, snr^2
best on composite) before being applied once to the saved test predictions.

sigma is propagated as sqrt(sum w_i^2 sigma_i^2) (variance of a weighted mean
under independence). sigma_repeat becomes 0 by construction (all observations of
an object share one prediction) - reported as such, not as a gain.

Usage:
  python3 -m src.coadd_eval --split valid   # rule selection / sanity
  python3 -m src.coadd_eval --split test --i-am-in-stage-3
"""
import argparse, collections, json, os
import numpy as np
import torch
from src import data_mmap as dm
import src.eval_harness as eh

MODELS = [
    ("ours_iter23_mpoor3", "results/runs/iter23_mpoor3"),
    ("ours_iter26_s1", "results/runs/iter26_mpoor3_s1"),
    ("ours_iter27_s3", "results/runs/iter27_mpoor3_s3"),
    ("specte_base", "results/runs/specte_base"),
    ("specte_pretrain", "results/runs/specte_pretr_fair"),
    ("srsnet_fair", "results/runs/srsnet_fair"),
    ("stargrunet_fair", "results/runs/stargru_fair"),
    ("starnet", "results/runs/starnet_base"),
    ("gbdt", "results/baselines/gbdt"),
    ("cannon", "results/baselines/cannon"),
]


def aggregate(pred, sigma, groups, snrg):
    """S/N^2-weighted per-object prediction aggregation."""
    out = pred.copy(); sout = (sigma ** 2).copy()
    for v in groups.values():
        if len(v) < 2:
            continue
        w = np.maximum(snrg[v], 1.0) ** 2
        w = w / w.sum()
        out[v] = (pred[v] * w[:, None]).sum(0)
        sout[v] = (sigma[v] ** 2 * (w ** 2)[:, None]).sum(0)
    return out, np.sqrt(sout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--i-am-in-stage-3", action="store_true", dest="i_am_in_stage_3")
    ap.add_argument("--out", default="results/export_for_plots")
    ap.add_argument("--fit-calib", action="store_true",
                    help="fit per-parameter sigma scale on this split and save it")
    ap.add_argument("--calib-from", default="",
                    help="path to per-param sigma scale (json) to apply")
    a = ap.parse_args()
    if a.split == "test" and not a.i_am_in_stage_3:
        raise SystemExit("refusing to touch test without --i-am-in-stage-3")

    meta = dm.load_meta(a.split)
    og = np.asarray(meta["object_group"]); snrg = np.asarray(meta["snrg"], float)
    g = collections.defaultdict(list)
    for i, o in enumerate(og):
        g[o].append(i)
    groups = {o: np.array(v) for o, v in g.items() if len(v) >= 2}
    print(f"[coadd] {a.split}: {len(og)} rows, {len(g)} objects, "
          f"{len(groups)} multi-obs objects, "
          f"{sum(len(v) for v in groups.values())} rows aggregated")

    # calibration factors: coadd sigma assumes independent errors, but repeat
    # observations share ONE label, so the weight-reduced sigma is overconfident.
    # The per-param scale is fitted on VALID only and then applied unchanged.
    calib = None
    if a.calib_from and os.path.exists(a.calib_from):
        calib = {k: float(v) for k, v in json.load(open(a.calib_from)).items()}
        print(f"[coadd] applying sigma scale from {a.calib_from}")

    rows = []
    for name, run in MODELS:
        fp = os.path.join(run, "test_preds.npz" if a.split == "test" else "valid_preds.npz")
        if not os.path.exists(fp):
            print(f"[coadd] skip {name}: {fp} missing"); continue
        d = np.load(fp)
        pred, sigma, true = d["pred"], d.get("sigma"), d["true"]
        if sigma is None:
            sigma = np.ones_like(pred)
        pb = eh.evaluate(pred, meta["labels"], meta["snrg"], meta["object_group"],
                         sigma=sigma, split=a.split)
        pa, sa = aggregate(pred, sigma, groups, snrg)
        if calib is not None:
            sa = sa * np.array([calib[t] for t in dm.TARGETS])[None, :]
        ra = eh.evaluate(pa, meta["labels"], meta["snrg"], meta["object_group"],
                         sigma=sa, split=a.split)
        for tag, r in (("per_row", pb), ("coadd", ra)):
            pp = r["overall"]["per_param"]
            rows.append(dict(model=name, mode=tag,
                             composite=round(r["overall"]["composite"], 4),
                             teff=round(pp["Teff[K]"]["mae"], 3),
                             logg=round(pp["Logg"]["mae"], 4),
                             rv=round(pp["RV"]["mae"], 3),
                             feh=round(pp["FeH"]["mae"], 4),
                             na=round(pp["NaH"]["mae"], 4),
                             v=round(pp["VH"]["mae"], 4),
                             cr=round(pp["CrH"]["mae"], 4),
                             xfe=round(r["xfe"]["mae_mean"], 4),
                             snrg_lt12=round(r["slices"]["snrg"]["<12"]["composite"], 4),
                             feh_ltm1=round(r["slices"]["feh"]["<-1.0"]["composite"], 4),
                             repeat=round(r["repeat"]["composite"], 4),
                             std_z=round(r["calibration"]["mean_std_z"], 3)))
        print(f"[coadd] {name}: per_row {pb['overall']['composite']:.4f} -> "
              f"coadd {ra['overall']['composite']:.4f}")
        json.dump({"per_row": pb, "coadd": ra},
                  open(os.path.join(a.out, f"coadd_{a.split}_{name}.json"), "w"), indent=1)
        if a.fit_calib and name == "ours_iter23_mpoor3":
            fac = {t: v["std_z"] for t, v in ra["calibration"]["per_param"].items()}
            fp = os.path.join(a.out, f"coadd_calib_{a.split}.json")
            json.dump(fac, open(fp, "w"), indent=1)
            print(f"[coadd] sigma scale fitted on {a.split}: {fp}")

    import csv
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"coadd_{a.split}.csv")
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[coadd] wrote {fp}")


if __name__ == "__main__":
    main()
