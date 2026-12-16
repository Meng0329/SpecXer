#!/bin/bash
# Final clean lineup: iter23 recipe (mpoor weight 3) x seeds 1 and 3
# (seed 2 = existing iter23_mpoor3). Locked 3-seed ensemble for Stage 3.
cd /data/mzb/lamost
until grep -q "mean_std_z" results/runs/iter24_snraug.log 2>/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=0 python3 -m src.train --model timexer --tag iter26_mpoor3_s1 \
  --epochs 60 --batch 512 --blr 0.001 --seed 1 --weight-decay 0.05 \
  --covariates --noise-aug 0.05 --xfe-head --artifact-gate --student-t --calib-frac 0.05 \
  --arch patch_len=30 --arch d_model=160 --arch depth=6 \
  --init-from results/pretrain/pretr_star_tx30/trunk.pt --repeat-lambda 0.05 \
  --feh-weight 3.0 --save-preds > results/runs/iter26_mpoor3_s1.log 2>&1
echo "GPU0 final seed DONE"
