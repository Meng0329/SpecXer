#!/bin/bash
cd /data/mzb/lamost
until grep -q "mean_std_z" results/runs/iter25_mpoor5_s3.log 2>/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=1 python3 -m src.train --model timexer --tag iter27_mpoor3_s3 \
  --epochs 60 --batch 512 --blr 0.001 --seed 3 --weight-decay 0.05 \
  --covariates --noise-aug 0.05 --xfe-head --artifact-gate --student-t --calib-frac 0.05 \
  --arch patch_len=30 --arch d_model=160 --arch depth=6 \
  --init-from results/pretrain/pretr_star_tx30/trunk.pt --repeat-lambda 0.05 \
  --feh-weight 3.0 --save-preds > results/runs/iter27_mpoor3_s3.log 2>&1
echo "GPU1 final seed DONE"
