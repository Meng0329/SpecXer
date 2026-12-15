#!/bin/bash
# Stage 2 GPU1 ablation queue (auto-chain: waits for iter21_repeat15)
cd /data/mzb/lamost
until grep -q "mean_std_z" results/runs/iter21_repeat15.log 2>/dev/null; do sleep 60; done
run() { # gpu tag extra-args...
  local gpu=$1 tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu python3 -m src.train --model timexer --tag "$tag" \
    --epochs 60 --batch 512 --blr 0.001 --seed 1 --weight-decay 0.05 \
    --noise-aug 0.05 --save-preds "$@" > "results/runs/${tag}.log" 2>&1
}

COMMON="--covariates --xfe-head --artifact-gate --student-t --calib-frac 0.05 --arch patch_len=30 --arch d_model=160 --arch depth=6 --init-from results/pretrain/pretr_star_tx30/trunk.pt --repeat-lambda 0.05"

run 1 ablate_no_studentt      ${COMMON/--student-t/}
run 1 ablate_no_consistency   ${COMMON/--repeat-lambda 0.05/}
echo "ABLATE GPU1 DONE"
