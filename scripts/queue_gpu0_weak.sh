#!/bin/bash
cd /data/mzb/lamost
until grep -q "[calib]" results/runs/iter18_ms_cap256.log 2>/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=0 python3 -m src.train --model timexer_ms --tag iter20_weakline_w \
  --epochs 60 --batch 512 --blr 0.001 --seed 1 --weight-decay 0.05 \
  --covariates --noise-aug 0.05 --xfe-head --artifact-gate --student-t --calib-frac 0.05 \
  --param-weights "NaH=3,VH=3,CrH=3,NH=2,TiH=2" \
  --arch patch_len=50 --arch patch_len_coarse=230 --arch d_model=160 --arch depth=6 \
  --save-preds > results/runs/iter20_weakline_w.log 2>&1
echo ITER20-DONE
