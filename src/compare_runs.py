"""Compare runs (valid or test) against the user's target lines.

Targets: main params explicit; per-element = user's SpecTE-derived ranges
(≈0.84x reproduced SpecTE, matching the quoted SpecTE numbers 0.039–0.055 /
0.062–0.098 / 0.118 / 0.153 / 0.209).
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import eval_harness as eh

TARGETS = {
    "RV": 3.10, "Teff[K]": 38.0, "Logg": 0.068, "FeH": 0.031,
    "CH": 0.041, "NH": 0.082, "OH": 0.053, "NaH": 0.175, "MgH": 0.034,
    "AlH": 0.046, "SiH": 0.035, "SH": 0.061, "KH": 0.064, "CaH": 0.038,
    "TiH": 0.078, "VH": 0.128, "CrH": 0.098, "MnH": 0.046, "NiH": 0.038,
}


def load_result(run, split="valid"):
    if split == "test":
        return json.load(open(os.path.join(run, "test_results.json")))
    return json.load(open(os.path.join(run, "metrics.json")))["best_valid"]


def compare(runs: dict, split="valid", baseline="specte_base"):
    lines = [f"{'param':<9} {'target':>7} " +
             " ".join(f"{name:>12}" for name in runs)]
    win = {k: 0 for k in runs}
    base = None
    if baseline and baseline in runs:
        base = runs[baseline]
    for t in eh.TARGETS:
        row = [f"{t:<9} {TARGETS[t]:>7} "]
        for name, res in runs.items():
            mae = res["overall"]["per_param"][t]["mae"]
            mark = ""
            if mae < TARGETS[t]:
                mark = "*"
                win[name] += 1
            row.append(f"{mae:>11.4f}{mark}")
        if base is not None:
            lines.append(" ".join(row))
        else:
            lines.append(" ".join(row))
    head = f"{'param':<9} {'target':>7} " + " ".join(f"{n:>12}" for n in runs)
    lines[0] = head
    lines.append("-" * len(head))
    extra = []
    for name, res in runs.items():
        o = res["overall"]
        x = res["xfe"]
        s = res["slices"]["snrg"]["<12"]["composite"]
        f = res["slices"]["feh"]["<-1.0"]["composite"]
        r = res["repeat"]["composite"] if res.get("repeat") else float("nan")
        c = res["calibration"]["mean_std_z"] if res.get("calibration") else float("nan")
        extra.append(f"{name:>19}: composite={o['composite']:.4f} xfe={x['mae_mean']:.4f} "
                     f"snrg<12={s:.3f} feh<-1={f:.3f} repeat={r:.4f} stdz={c:.2f} "
                     f"targets_met={win[name]}/19")
    return "\n".join(lines + [""] + extra)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run tags under results/runs")
    ap.add_argument("--split", default="valid")
    a = ap.parse_args()
    runs = {}
    for tag in a.runs:
        runs[tag] = load_result(os.path.join("results/runs", tag), a.split)
    print(compare(runs, a.split))
