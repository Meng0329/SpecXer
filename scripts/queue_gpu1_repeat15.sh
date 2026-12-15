#!/bin/bash
# GPU1 chain after iter19b: stronger same-star consistency (sigma_repeat target >=15%)
cd /data/mzb/lamost
until grep -q "mean_std_z" results/runs/iter19b_rvalign_trunkRV.log 2>/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=1 python3 -m src.train --model timexer --tag iter21_repeat15 \
  --epochs 60 --batch 512 --blr 0.001 --seed 2 --weight-decay 0.05 \
  --covariates --noise-aug 0.05 --xfe-head --artifact-gate --student-t --calib-frac 0.05 \
  --arch patch_len=30 --arch d_model=160 --arch depth=6 \
  --init-from results/pretrain/pretr_star_tx30/trunk.pt --repeat-lambda 0.15 \
  --save-preds > results/runs/iter21_repeat15.log 2>&1
echo "GPU1 repeat15 DONE"
