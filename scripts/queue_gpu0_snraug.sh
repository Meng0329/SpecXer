#!/bin/bash
# GPU0 chain after ablations: broadband S/N augmentation (S/N<12 target 8.3%->15%+)
cd /data/mzb/lamost
until grep -q "mean_std_z" results/runs/ablate_no_xfehead.log 2>/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=0 python3 -m src.train --model timexer --tag iter24_snraug \
  --epochs 60 --batch 512 --blr 0.001 --seed 2 --weight-decay 0.05 \
  --covariates --noise-aug 0.05 --xfe-head --artifact-gate --student-t --calib-frac 0.05 \
  --arch patch_len=30 --arch d_model=160 --arch depth=6 \
  --init-from results/pretrain/pretr_star_tx30/trunk.pt --repeat-lambda 0.05 \
  --snr-aug-lo 6 --snr-aug-hi 60 --save-preds > results/runs/iter24_snraug.log 2>&1
echo "GPU0 snraug DONE"
