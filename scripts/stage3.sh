#!/bin/bash
# Stage 3 ONE-SHOT test replay (supervisor-authorized, single-model protocol).
# Evaluates all baselines + the locked main single model (3 seeds) on test_flux.npy,
# then exports plot-ready CSV/JSON (no figures on server).
set -e
cd /data/mzb/lamost
mkdir -p results/final_figures results/export_for_plots

echo "=== Stage 3 test replay $(date) ==="
echo "--- torch baselines ---"
for r in specte_base specte_pretr_fair srsnet_fair stargru_fair starnet_base; do
  echo "[stage3] $r"
  CUDA_VISIBLE_DEVICES=0 python3 -m src.eval_test --run results/runs/$r --i-am-in-stage-3 \
    > results/runs/$r/test_eval.log 2>&1
  python3 -c "import json; d=json.load(open('results/runs/$r/test_results.json')); print('  $r test composite %.4f' % d['overall']['composite'])"
done

echo "--- main single model: 3 seeds ---"
for r in $MAIN_SEEDS; do
  echo "[stage3] $r"
  CUDA_VISIBLE_DEVICES=0 python3 -m src.eval_test --run results/runs/$r --i-am-in-stage-3 \
    > results/runs/$r/test_eval.log 2>&1
  python3 -c "import json; d=json.load(open('results/runs/$r/test_results.json')); print('  $r test composite %.4f' % d['overall']['composite'])"
done

echo "--- non-torch baselines ---"
mkdir -p results/baselines/gbdt results/baselines/cannon
python3 -m src.stage3_baselines --which gbdt --i-am-in-stage-3 \
  > results/baselines/gbdt/test_eval.log 2>&1
tail -2 results/baselines/gbdt/test_eval.log
python3 -m src.stage3_baselines --which cannon --i-am-in-stage-3 \
  > results/baselines/cannon/test_eval.log 2>&1
tail -2 results/baselines/cannon/test_eval.log

echo "--- export plot data ---"
python3 -m src.export_for_plots --main-seeds $MAIN_SEEDS

echo "=== Stage 3 test replay + export complete $(date) ==="
