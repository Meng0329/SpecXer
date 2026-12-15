#!/bin/bash
# Stage 2 GPU0 ablation queue (auto-chain: waits for iter22_lsnrw3)
cd /data/mzb/lamost
until grep -q "mean_std_z" results/runs/iter22_lsnrw3.log 2>/dev/null; do sleep 60; done
run() { # gpu tag extra-args...
  local gpu=$1 tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu python3 -m src.train --model timexer --tag "$tag" \
    --epochs 60 --batch 512 --blr 0.001 --seed 1 --weight-decay 0.05 \
    --noise-aug 0.05 --save-preds "$@" > "results/runs/${tag}.log" 2>&1
}

COMMON="--covariates --xfe-head --artifact-gate --student-t --calib-frac 0.05 --arch patch_len=30 --arch d_model=160 --arch depth=6 --init-from results/pretrain/pretr_star_tx30/trunk.pt --repeat-lambda 0.05"

run 0 ablate_full            $COMMON
run 0 ablate_no_snrg          ${COMMON/--covariates/}
run 0 ablate_no_xfehead       ${COMMON/--xfe-head/}
echo "ABLATE GPU0 DONE"
