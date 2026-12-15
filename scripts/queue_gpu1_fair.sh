#!/bin/bash
# GPU1 queue: fair baselines after iter19 (rvalign) finishes.
set -e
cd /data/mzb/lamost
until grep -q DONE results/runs/iter19_rvalign.log 2>/dev/null; do sleep 60; done
echo "[queue] iter19 done -> SpecTE star-pair pretrain"
CUDA_VISIBLE_DEVICES=1 python3 -m src.pretrain_star_specte --tag pretr_star_specte --epochs 15 > results/pretrain/pretr_star_specte.log 2>&1
echo "[queue] SpecTE fair finetune (60ep, pretrained)"
CUDA_VISIBLE_DEVICES=1 python3 -m src.train --model specte --tag specte_pretr_fair --epochs 60 --batch 512 --blr 0.001 --seed 1 --weight-decay 0.05 --noise-aug 0.05 --init-from results/pretrain/pretr_star_specte/trunk.pt --save-preds > results/runs/specte_pretr_fair.log 2>&1
echo "[queue] StarGRUNet fair 60ep"
CUDA_VISIBLE_DEVICES=1 python3 -m src.train --model stargru --tag stargru_fair --epochs 60 --batch 512 --blr 0.001 --seed 1 --weight-decay 0.05 --noise-aug 0.05 --save-preds > results/runs/stargru_fair.log 2>&1
echo "[queue] SRSNet fair 60ep"
CUDA_VISIBLE_DEVICES=1 python3 -m src.train --model srsnet --tag srsnet_fair --epochs 60 --batch 512 --blr 0.001 --seed 1 --weight-decay 0.05 --noise-aug 0.05 --save-preds > results/runs/srsnet_fair.log 2>&1
echo "[queue] GPU1 fair baselines DONE"
