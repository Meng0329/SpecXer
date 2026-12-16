#!/bin/bash
cd /data/mzb/lamost
until grep -q "GPU1 fair baselines DONE" results/baselines/gpu1_queue.log 2>/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=1 python3 -m src.train --model rvalign --tag iter19b_rvalign_trunkRV --epochs 60 --batch 512 --blr 0.001 --seed 1 --weight-decay 0.05 --covariates --noise-aug 0.05 --xfe-head --artifact-gate --student-t --calib-frac 0.05 --arch patch_len=30 --arch patch_len_coarse=230 --arch d_model=160 --arch depth=6 --save-preds > results/runs/iter19b_rvalign_trunkRV.log 2>&1
echo ITER19B-DONE
