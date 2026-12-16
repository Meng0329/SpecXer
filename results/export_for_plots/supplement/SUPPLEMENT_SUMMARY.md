# Supplement export — reviewer-response bundle (2026-12-16)

All files in this directory; SHA-256 manifest in `SHA256SUMS.json`.
Single-process runs; peak VmRSS measured: 1.28 GB (gate/attention export,
/usr/bin/time -v), 1.10–1.13 GB (spectrum co-add, printed per run), <0.3 GB
(calibration, provenance) — all under the 8 GB ceiling. The gate/attention
export was re-run once for this measurement and reproduced all outputs
bit-identically (SHA-256 unchanged).
Frozen files (`src/eval_harness.py`, `src/data_mmap.py`) untouched; no figures
produced (data exports only). Test split was only re-forwarded with frozen
weights (no tuning, no new evaluation protocol).

## 1. Provenance & data audit (reviewer gaps #1/#2)

- **Wavelength grid: NOT available.** No pixel→wavelength table exists anywhere
  in `dataset/` (manifest lists only the two upstream inputs; membership.csv has
  27 metadata columns, none wavelength; transforms.npz holds PCA/statistics
  arrays only). Spectra are 3450-pixel flux vectors on a fixed common grid;
  absolute wavelength solution must come from the upstream LAMOST pipeline.
  Recorded as `wavelength_grid_available: false` in `catalog_provenance.json`,
  which also contains all file SHA-256, split row/object counts (object-level,
  verified zero cross-split overlap), and transforms keys.
- **snrg sentinel audit (`snrg_extreme_audit.csv`)**: exactly 69 rows across
  splits (train 53 / valid 8 / test 8) carry `snrg == 999.0` — a single-value
  sentinel, not a measured S/N. These rows belong to 34 objects; their flux
  statistics are ordinary (amplitude and red-edge within population ranges) and
  same-star siblings have normal S/N (median ≈ 526; 427 sibling rows), with
  high flux correlation to siblings (median r = 0.94). Conclusion: pipeline
  cap/flag encoding, not corrupted spectra. Per-row detail (labels, flux stats,
  sibling correlation) in the CSV.
- **Checkpoint alignment (`best_valid_alignment.json`, `best_valid_preds_*.npz`)**:
  `best.pt` epochs are seed1=59, seed2=60, seed3=57 (log-derived best composite
  epochs). The training-loop `valid_preds.npz` files are overwritten every epoch
  and therefore hold **last-epoch (60)** predictions: for seeds 1/3 they differ
  from the best-epoch weights (mean |Δpred| 0.062 / 0.122 normalized; re-eval
  composite 0.2140 / 0.2141 vs best-epoch 0.2140 / 0.2139). Exported
  `best_valid_preds_{iter26_s1,iter23_s2,iter27_s3}.npz` are strict re-forwards
  of each frozen `best.pt` on valid (pred_mu, pred_std, true, object_group,
  snrg, log_nu, calib_scale, best_epoch, ckpt_sha256) — composites reproduce
  the recorded best-valid values exactly (0.2140/0.2141/0.2139).
- **Baseline fairness (`baseline_fairness_summary.csv`)**: config, epochs, batch,
  lr, parameter count, wall-minutes, RSS/VRAM, valid+test composite for all 7
  baselines + ours under one table (ours 2.51M params, 64 min — comparable to
  SpecTE's 2.52M; every torch baseline given 60-epoch fair tuning where its
  original recipe used 30).

## 2. Visit-stratified coadd calibration, cross-validated (gap #3)

`coadd_calibration_cv.csv` (5-fold by object, out-of-fold) and
`coadd_calibration_3seed_test.csv` (valid 5-fold-averaged scales transferred
to the 3 locked seeds' test predictions; no test tuning):

- Pooled per-parameter quantile calibration is **self-consistent out-of-fold**
  (cov68 = 0.680 by construction, cov95 = 0.910) but **badly undercovers
  high-visit stars**: >=10-visit coverage at 68% is only **0.30** (all seeds).
- Visit-stratified calibration (frozen bins 1,2,3,4,5,6-9,>=10) restores
  >=10-visit coverage out-of-fold to **0.68** (seed-mean 0.676-0.679) and
  improves the 68% symmetric interval score (3.71 -> 3.60), with median
  half-width ratio ≈ 1.000 vs pooled (no overall widening — it redistributes
  width across visit counts).
- **Transfer to test**: identical picture — pooled >=10-visit cov68 0.28-0.29,
  stratified 0.65-0.67; overall cov68 0.678-0.680, cov95 0.908-0.914.
  The reviewer's diagnosis is confirmed and the fix generalises without test
  tuning.

## 3. ArtifactGate causal ablation & attention (gaps #8/#9)

`gate_ablation_test.csv` (18 extreme red-end rows: |flux| max in pixels
3417-3446 > learned soft-clip t = 16.921 — count verified — plus 500
S/N-stratified normal rows; conditions (a) gate active, (b) identity+original
covariates, (c) identity+covariates recomputed from the gated spectrum):

- **The learned gate is near-identity and causally negligible**: gate value
  ≈ 0.977 inside the band vs 0.982 outside (init 0.982). On the 18 extreme
  rows mean composite error is 0.3409 with the gate vs 0.3402/0.3404 with it
  disabled (delta = -0.0007, i.e. the gate is marginally *harmful* there); on
  500 normal rows the three conditions agree to 4 decimals (0.2098).
  Conclusion: the Stage-1 robustness gain attributed to the gate is in fact
  carried by the Student-t loss; the gate is a no-op in the deployed recipe
  (this refines, not contradicts, the leave-one-out table, which did not
  include the gate).
- `attention_maps.npz` (6 layers × 150 samples: 50 extreme-red, 50 high-S/N,
  50 low-S/N) with per-sample cross-attention (global→6 covariates) and
  self-attention global-token rows (115 patches + global); summary in
  `attention_summary.json`. Findings: cross-attention is layer-structured and
  non-uniform (layer 0 concentrates on X.amax ≈ 0.71; layers 3-5 on X.amin
  ≈ 0.40-0.46; the two snrg covariates receive modest weight 0.04-0.23);
  self-attention entropy 5.50 bits (uniform would be 6.86) — broadly spread
  with layer-specific hot patches (top-5 patch indices + pixel ranges in the
  summary; wavelength labels unavailable, see #1).

## 4. Spectrum-level coadd per-star detail (gap #9)

`flux_coadd_per_star.npz`: per test star (12,894 objects): object_group,
n_obs, true[19], plus for each of the 3 seeds the spectrum-level S/N^2 co-add
prediction, the prediction-level S/N^2 co-add prediction, and the raw per-row
prediction, and the 3-seed means of the first two.
`flux_vs_pred_coadd_paired.csv` (paired per-star test):

- prediction-level co-add is **significantly better** than flux-level co-add
  (star-weighted composite 0.1999 vs 0.2005-0.2011; mean paired diff
  0.0006-0.0008; Wilcoxon p ≈ 1e-17 - 1e-18 per seed), consistent with the
  row-level result: averaging predictions also removes per-spectrum model
  noise that a co-added input spectrum still carries.
- Note: star-weighted composites here (equal weight per object) differ
  slightly from the row-weighted harness numbers (0.1984 vs 0.1969); both
  conventions are in the exports.
