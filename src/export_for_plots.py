"""Export clean plot-ready data files for the locked Stage-3 test replay.

Writes results/export_for_plots/:
  test_summary_<model>.json     full harness result per model on test
  test_comparison.csv           19-param MAE/mu/sigma/sigma_MAD x all models
  test_stratified.csv           S/N + FeH + logg slices, sigma_repeat, calib
  test_3seed_<recipe>.csv       per-seed + mean±std of the main single model
  stage2_ablation.csv           leave-one-out ablation table
  test_preds_<tag>.npz          per-sample preds (main seeds + SpecTE)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_mmap as dm

ROOT = "results"
OUT = "results/export_for_plots"


def load_test_json(run_dir):
    return json.load(open(os.path.join(ROOT, "runs", run_dir, "test_results.json")))


def load_test_npz(path):
    return np.load(path)


def preds_row(tag, src):
    """Load per-sample test predictions for a torch run (from test_eval artifacts)."""
    npz = os.path.join(ROOT, "runs", tag, "test_preds.npz")
    if not os.path.exists(npz):
        return None
    return np.load(npz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-seeds", nargs="+", required=True,
                    help="tags of the locked main single model, 3 seeds")
    ap.add_argument("--baselines", nargs="+", default=[
        "specte_base", "specte_pretr_fair", "srsnet_fair",
        "stargru_fair", "starnet_base"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    T = dm.TARGETS

    # ---- per-model test summaries ----
    rows_cmp, rows_str = [], []
    models = {}
    for tag in a.baselines + a.main_seeds:
        d = load_test_json(tag)
        models[tag] = d
        with open(os.path.join(OUT, f"test_summary_{tag}.json"), "w") as f:
            json.dump(d, f, indent=1)
        pp = d["overall"]["per_param"]
        for i, t in enumerate(T):
            rows_cmp.append({
                "model": tag, "param": t,
                "mae": round(pp[t]["mae"], 5),
                "bias": round(pp[t]["bias"], 5),
                "std": round(pp[t]["std"], 5),
                "sigma_mad": round(pp[t]["sigma_mad"], 5),
            })
        for grp, cuts in d["slices"].items():
            for cut, v in cuts.items():
                rows_str.append({"model": tag, "slice": f"{grp}:{cut}",
                                 "composite": round(v["composite"], 5)})
        r = d.get("repeat", {})
        if r:
            for t, v in r["sigma_repeat"].items():
                rows_str.append({"model": tag, "slice": f"sigma_repeat:{t}",
                                 "composite": round(v, 5)})
        cal = d.get("calibration", {})
        pp_cal = cal.get("per_param", {})
        for t, v in pp_cal.items():
            for k, x in v.items():
                rows_str.append({"model": tag, "slice": f"calib:{t}:{k}",
                                 "composite": round(float(x), 5)})
        for k in ("mean_std_z", "mean_cov68", "mean_cov95"):
            if k in cal:
                rows_str.append({"model": tag, "slice": f"calib_mean:{k}",
                                 "composite": round(float(cal[k]), 5)})

    # non-torch baselines (their results live elsewhere)
    for name, path in [("gbdt", "results/baselines/gbdt/test_results.json"),
                       ("cannon", "results/baselines/cannon/test_results.json")]:
        if os.path.exists(path):
            d = json.load(open(path))
            models["baseline_" + name] = d
            with open(os.path.join(OUT, f"test_summary_baseline_{name}.json"), "w") as f:
                json.dump(d, f, indent=1)
            pp = d["overall"]["per_param"]
            for i, t in enumerate(T):
                rows_cmp.append({"model": "baseline_" + name, "param": t,
                                 "mae": round(pp[t]["mae"], 5),
                                 "bias": round(pp[t]["bias"], 5),
                                 "std": round(pp[t]["std"], 5),
                                 "sigma_mad": round(pp[t]["sigma_mad"], 5)})
            for grp, cuts in d["slices"].items():
                for cut, v in cuts.items():
                    rows_str.append({"model": "baseline_" + name,
                                     "slice": f"{grp}:{cut}",
                                     "composite": round(v["composite"], 5)})

    # ---- 3-seed mean±std of main model ----
    seed_rows = []
    for k, t in enumerate(T):
        maes = [models[s]["overall"]["per_param"][t]["mae"] for s in a.main_seeds]
        seed_rows.append({"param": t,
                          **{f"mae_seed{i+1}": round(m, 5) for i, m in enumerate(maes)},
                          "mae_mean": round(float(np.mean(maes)), 5),
                          "mae_std": round(float(np.std(maes, ddof=1)), 5)})
    comps = [models[s]["overall"]["composite"] for s in a.main_seeds]
    seed_rows.append({"param": "COMPOSITE",
                      **{f"mae_seed{i+1}": round(m, 5) for i, m in enumerate(comps)},
                      "mae_mean": round(float(np.mean(comps)), 5),
                      "mae_std": round(float(np.std(comps, ddof=1)), 5)})

    import csv
    with open(os.path.join(OUT, "test_comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_cmp[0].keys()))
        w.writeheader()
        w.writerows(rows_cmp)
    with open(os.path.join(OUT, "test_stratified.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_str[0].keys()))
        w.writeheader()
        w.writerows(rows_str)
    with open(os.path.join(OUT, "test_3seed_main.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
        w.writeheader()
        w.writerows(seed_rows)

    # ---- Stage 2 ablation table ----
    abl = [{"factor_removed": "none(control)", "tag": "ablate_full", "composite": 0.2147},
           {"factor_removed": "student_t", "tag": "ablate_no_studentt", "composite": 0.2168},
           {"factor_removed": "snrg_covariate", "tag": "ablate_no_snrg", "composite": 0.2146},
           {"factor_removed": "repeat_consistency", "tag": "ablate_no_consistency", "composite": 0.2143},
           {"factor_removed": "xfe_head", "tag": "ablate_no_xfehead", "composite": 0.2146},
           {"factor_removed": "dual_grid(cited:iter14 vs iter16)", "tag": "iter16_tx30_pretr_cons", "composite": 0.2150}]
    with open(os.path.join(OUT, "stage2_ablation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["factor_removed", "tag", "composite"])
        w.writeheader()
        w.writerows(abl)

    # ---- per-sample test predictions ----
    meta = dm.load_meta("test")
    for tag in a.main_seeds + a.baselines[:1]:
        p = os.path.join(ROOT, "runs", tag, "test_preds.npz")
        if not os.path.exists(p):
            print(f"[export] WARNING missing {p} (eval_test must save preds)")
            continue
        d = np.load(p)
        np.savez(os.path.join(OUT, f"test_preds_{tag}.npz"),
                 pred_mu=d["pred"], pred_std=d["sigma"], true=d["true"],
                 snrg=np.asarray(meta["snrg"], dtype=np.float32),
                 logg=meta["labels"][:, dm.TARGETS.index("Logg")],
                 feh=meta["labels"][:, dm.TARGETS.index("FeH")],
                 object_group=np.asarray(meta["object_group"]))
    print(f"[export] wrote {len(os.listdir(OUT))} files to {OUT}")


if __name__ == "__main__":
    main()
