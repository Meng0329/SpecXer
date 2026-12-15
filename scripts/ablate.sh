#!/bin/bash
# Stage 2: leave-one-out ablations on the winning config (defaults to the
# timexer patch30 + pretrain + consistency recipe of iter-16).
# Usage: bash scripts/ablate.sh <gpu0> <gpu1>
# Each factor is removed one at a time; the full config is the control.
set -e
cd /data/mzb/lamost
G0=${1:-0}; G1=${2:-1}
BASE_TAG=ablate_full
NO() { echo "ablate_no_$1"; }

run() { # gpu tag extra-args...
  local gpu=$1 tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu python3 -m src.train --model "$MODEL" --tag "$tag" \
    --epochs 60 --batch 512 --blr 0.001 --seed 1 --weight-decay 0.05 \
    --noise-aug 0.05 --save-preds "$@" > "results/runs/${tag}.log" 2>&1
}

MODEL=timexer
COMMON="--covariates --xfe-head --artifact-gate --student-t --calib-frac 0.05 \
  --arch patch_len=30 --arch d_model=160 --arch depth=6 \
  --init-from results/pretrain/pretr_star_tx30/trunk.pt --repeat-lambda 0.05"

# GPU0 queue: full control, then drop snrg, then drop xfe-head
run $G0 ablate_full            $COMMON
run $G0 ablate_no_snrg          ${COMMON/--covariates/}
run $G0 ablate_no_xfehead       ${COMMON/--xfe-head/}

# GPU1 queue: drop student-t, then drop consistency, then single-grid
run $G1 ablate_no_studentt      ${COMMON/--student-t/}
run $G1 ablate_no_consistency   ${COMMON/--repeat-lambda 0.05/}
run $G1 ablate_no_dualgrid      ${COMMON} --model timexer
echo "ablations DONE"
