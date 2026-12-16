#!/bin/bash
# Stage 3 ONE-SHOT test replay (supervisor-authorized).
# Run only after: (a) 3-seed lineup locked, (b) results.tsv final, (c) git clean.
# Evaluates all baselines + our best single + 3-seed ensemble on test_flux.npy.
set -e
cd /data/mzb/lamost
mkdir -p results/final_figures

echo "=== Stage 3 test replay $(date) ==="
echo "--- torch baselines ---"
for r in specte_base specte_pretr_fair srsnet_fair stargru_fair starnet_base; do
  echo "[stage3] $r"
  CUDA_VISIBLE_DEVICES=0 python3 -m src.eval_test --run results/runs/$r --i-am-in-stage-3 \
    > results/runs/$r/test_eval.log 2>&1
  python3 -c "import json; d=json.load(open('results/runs/$r/test_results.json')); print('  $r test composite %.4f' % d['overall']['composite'])"
done

echo "--- best single (iter23 recipe, seed 2) ---"
CUDA_VISIBLE_DEVICES=0 python3 -m src.eval_test --run results/runs/iter23_mpoor3 --i-am-in-stage-3 \
  > results/runs/iter23_mpoor3/test_eval.log 2>&1
python3 -c "import json; d=json.load(open('results/runs/iter23_mpoor3/test_results.json')); print('  iter23_mpoor3 test composite %.4f' % d['overall']['composite'])"

echo "--- 3-seed locked ensemble ---"
CUDA_VISIBLE_DEVICES=0 python3 -m src.eval_ensemble \
  --runs results/runs/iter26_mpoor3_s1 results/runs/iter23_mpoor3 results/runs/iter27_mpoor3_s3 \
  --split test --i-am-in-stage-3 --out results/test_ensemble3.json \
  > results/test_ensemble3.log 2>&1
python3 -c "import json; d=json.load(open('results/test_ensemble3.json')); print('  ensemble3 test composite %.4f' % d['overall']['composite'])"

echo "--- non-torch baselines ---"
python3 -m src.stage3_baselines --which gbdt --i-am-in-stage-3 \
  > results/baselines/gbdt/test_eval.log 2>&1
tail -2 results/baselines/gbdt/test_eval.log
python3 -m src.stage3_baselines --which cannon --i-am-in-stage-3 \
  > results/baselines/cannon/test_eval.log 2>&1
tail -2 results/baselines/cannon/test_eval.log

echo "--- figures ---"
python3 src/make_final_figures.py || echo "figures need updating for final tags"

echo "=== Stage 3 test replay complete $(date) ==="
