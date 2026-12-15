"""Append a run to results.tsv (Stage 0 log) from its metrics.json."""
import argparse
import fcntl
import json
import os
import subprocess

COLUMNS = ["stage", "iter", "tag", "model", "change", "epochs", "batch", "lr",
           "seed", "val_composite", "mae_teff", "mae_logg", "mae_rv", "mae_feh",
           "mae_xfe", "comp_snrg_lt12", "comp_feh_ltm1", "repeat_comp",
           "calib_stdz", "wall_min", "peak_rss_gb", "vram_gb",
           "decision", "note", "commit"]


def row_from(tag, stage, it, change, decision, note, root="results/runs"):
    m = json.load(open(os.path.join(root, tag, "metrics.json")))
    b = m["best_valid"]
    pp = b["overall"]["per_param"]
    get = lambda grp, key: b["slices"][grp].get(key, {}).get("composite", float("nan"))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    a = m["args"]
    row = {
        "stage": stage, "iter": it, "tag": tag, "model": m["model"],
        "change": change, "epochs": a.get("epochs"), "batch": a.get("batch"),
        "lr": a.get("lr") or a.get("blr"), "seed": a.get("seed"),
        "val_composite": f"{b['overall']['composite']:.4f}",
        "mae_teff": f"{pp['Teff[K]']['mae']:.3f}",
        "mae_logg": f"{pp['Logg']['mae']:.4f}",
        "mae_rv": f"{pp['RV']['mae']:.3f}",
        "mae_feh": f"{pp['FeH']['mae']:.4f}",
        "mae_xfe": f"{b['xfe']['mae_mean']:.4f}",
        "comp_snrg_lt12": f"{get('snrg', '<12'):.4f}",
        "comp_feh_ltm1": f"{get('feh', '<-1.0'):.4f}",
        "repeat_comp": f"{b['repeat']['composite']:.4f}" if b.get("repeat") else "nan",
        "calib_stdz": f"{b['calibration']['mean_std_z']:.3f}" if b.get("calibration") else "nan",
        "wall_min": f"{m['wall_min']:.1f}",
        "peak_rss_gb": f"{m['peak_rss_gb']:.2f}",
        "vram_gb": f"{m['vram_peak_gb']:.2f}",
        "decision": decision, "note": note, "commit": commit,
    }
    return row


def append(row, path="results.tsv"):
    new = not os.path.exists(path)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            if new:
                f.write("\t".join(COLUMNS) + "\n")
            f.write("\t".join(str(row[c]) for c in COLUMNS) + "\n")
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--stage", default="1")
    ap.add_argument("--iter", default="")
    ap.add_argument("--change", default="")
    ap.add_argument("--decision", default="keep")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    row = row_from(a.tag, a.stage, a.iter, a.change, a.decision, a.note)
    append(row)
    print("\t".join(str(row[c]) for c in COLUMNS))
