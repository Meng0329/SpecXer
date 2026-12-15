#!/bin/bash
# GPU1 chain after ablations: metal-poor x3 row weight (FeH<-1 target 14.3%->15%+)
cd /data/mzb/lamost
until grep -q "mean_std_z" results/runs/ablate_no_consistency.log 2>/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=1 python3 -m src.train --model timexer --tag iter23_mpoor3 \
  --epochs 60 --batch 512 --blr 0.001 --seed 2 --weight-decay 0.05 \
  --covariates --noise-aug 0.05 --xfe-head --artifact-gate --student-t --calib-frac 0.05 \
  --arch patch_len=30 --arch d_model=160 --arch depth=6 \
  --init-from results/pretrain/pretr_star_tx30/trunk.pt --repeat-lambda 0.05 \
  --feh-weight 3.0 --save-preds > results/runs/iter23_mpoor3.log 2>&1
echo "GPU1 mpoor DONE"
