# Autonomous Research Program (`program.md`) — LAMOST 19-Parameter CS-to-Astro Method Transfer & RSI Loop

You are an autonomous ML & astrophysics research agent operating in `/data/mzb/lamost`.
Your mission: **systematically transfer, benchmark, and domain-adapt proven 2024–2025 CS time-series/sequence architectures already in `/data/mzb/lamost/docs/experiment/`** (`SRSNet`, `TimeMixer`, `TimeXer`, `SST`, `Timer-XL`) against `SpecTE`, then add targeted, low-risk stellar-physics adaptations (covariant `S/N` handling, `[Fe/H] + Δ[X/Fe]` residual head, same-star repeat consistency, heteroscedastic uncertainty) to **decisively beat SOTA across all 19 parameters and stratified regimes** at **ApJ / MNRAS / A&A** publication quality.

Do NOT invent high-risk, unverified custom backbones from scratch. Build on the proven CS repos in `docs/experiment/` and let `valid` metrics decide the winner.

---

## 0. Verified Environment & Hard Guardrails

- **Compute**: `CUDA_VISIBLE_DEVICES=0` (NVIDIA RTX A6000, ~42 GB free VRAM). Python 3.12.3 (`/usr/bin/python3`) with `torch 2.10.0+cu128`, `numpy 2.2.6`, `pandas 2.3.3`, `scipy 1.17.1`, `sklearn 1.9.1`, `einops 0.8.2`, `psutil 7.2.2`.
  - Note: `mamba_ssm` and `timm` are **NOT** installed. For `SST` or Mamba-style blocks, use pure-PyTorch equivalents without `pip install` or modifying system Python.
- **RAM Hard Ceiling (< 8 GB RSS)**:
  - Never copy full `.npy` arrays into CPU RAM or spawn heavy multi-worker `DataLoader`s.
  - Use `np.load(..., mmap_mode="r")` with vectorized batch indexing (`num_workers=0`) OR stage normalized `train`/`valid` tensors (~3.0 GB total) directly on GPU 0 VRAM.
  - Every training script MUST log `psutil.Process().memory_info().rss` at startup and peak, aborting if RSS > 8.0 GB.
- **Data & Split Integrity**:
  - Only use `/data/mzb/lamost/dataset/` (`train_flux.npy`, `valid_flux.npy`, `test_flux.npy`, `membership.csv`). No external unlabeled spectra.
  - Strictly preserve the object-level split (`object_group` zero-leakage).
  - **NEVER tune, select models, or iterate on `test_flux.npy`.** All RSI iterations evaluate **only on `valid`**. `test` is touched **once** in Stage 3 after locking the final model and ablations.
- **Reference Codebases & Papers Already on Disk**:
  - Baseline: `/data/mzb/lamost/docs/experiment/SpecTE/` (`2_SpecTE/models/SpecTE_estimator.py`, `SpecTE_pretrain.py`, `3_Model_evaluation/`)
  - CS Transfer Candidates: `/data/mzb/lamost/docs/experiment/{SRSNet,TimeMixer,TimeXer,SST,Timer-XL}/`
  - Project & Data Docs: `/data/mzb/lamost/docs/LAMOST_19params_project_kickoff.md`, `/data/mzb/lamost/dataset/DATASET_SUMMARY.md`, `/data/mzb/lamost/docs/paper/Zhao_2025_ApJS_278_41.pdf`.

---

## 1. Quantitative SOTA Benchmark & Hard Target Thresholds

All target thresholds below are **lower-is-better** (`MAE` and `σ`, with `|μ| ≈ 0`), anchored to **SpecTE Table 1** (`Zhao et al. 2025, ApJS 278:41`). Your Stage 1/2 model must **beat BOTH the reproduced SpecTE baseline on this exact split AND the published SpecTE Table 1 targets below**:

| Parameter | SpecTE Paper (`μ` / `σ` / `MAE`) | **Target `MAE` (Must Beat)** | **Target `σ` (Must Beat)** |
|---|---:|---:|---:|
| `Teff` [K] | +0.198 / 90.23 / **45.10** | **< 38.0 K** | **< 78.0 K** |
| `Logg` [dex] | -0.000 / 0.160 / **0.0802** | **< 0.068 dex** | **< 0.138 dex** |
| `RV` [km/s] | +0.023 / 9.88 / **3.87** | **< 3.10 km/s** | **< 8.20 km/s** |
| `FeH` [dex] | +0.001 / 0.064 / **0.0367** | **< 0.031 dex** | **< 0.055 dex** |
| `MgH` [dex] | +0.001 / 0.063 / **0.0389** | **< 0.033 dex** | **< 0.054 dex** |
| `SiH` [dex] | +0.000 / 0.065 / **0.0401** | **< 0.034 dex** | **< 0.056 dex** |
| `CaH` [dex] | +0.001 / 0.073 / **0.0442** | **< 0.037 dex** | **< 0.062 dex** |
| `NiH` [dex] | +0.000 / 0.073 / **0.0435** | **< 0.037 dex** | **< 0.062 dex** |
| `CH` [dex] | +0.000 / 0.081 / **0.0483** | **< 0.041 dex** | **< 0.069 dex** |
| `AlH` [dex] | -0.001 / 0.088 / **0.0533** | **< 0.045 dex** | **< 0.075 dex** |
| `MnH` [dex] | +0.001 / 0.094 / **0.0546** | **< 0.046 dex** | **< 0.080 dex** |
| `OH` [dex] | +0.000 / 0.096 / **0.0623** | **< 0.052 dex** | **< 0.082 dex** |
| `SH` [dex] | +0.002 / 0.108 / **0.0708** | **< 0.060 dex** | **< 0.092 dex** |
| `KH` [dex] | -0.001 / 0.133 / **0.0766** | **< 0.064 dex** | **< 0.112 dex** |
| `TiH` [dex] | +0.002 / 0.150 / **0.0921** | **< 0.078 dex** | **< 0.128 dex** |
| `NH` [dex] | +0.001 / 0.171 / **0.0983** | **< 0.082 dex** | **< 0.145 dex** |
| `CrH` [dex] | +0.001 / 0.206 / **0.1177** | **< 0.098 dex** | **< 0.175 dex** |
| `VH` [dex] | -0.000 / 0.234 / **0.1526** | **< 0.128 dex** | **< 0.198 dex** |
| `NaH` [dex] | +0.001 / 0.334 / **0.2091** | **< 0.175 dex** | **< 0.280 dex** |

**Additional Mandatory Targets (vs. Reproduced SpecTE on `valid`)**:
- **All 19/19 parameters** must beat reproduced SpecTE simultaneously (zero parameter left behind).
- **`S/N < 12` & `FeH < -1.0` tails**: ≥ **15%** relative MAE reduction vs. reproduced SpecTE.
- **`[X/Fe]` residual MAE**: ≥ **10–15%** improvement across the 15 elements.
- **Repeat consistency (`σ_repeat`)**: ≥ **15%** lower within-object prediction dispersion across multi-observation stars.
- **Uncertainty calibration**: Standardized residual `(y - μ_pred) / σ_pred` std in `[0.90, 1.10]`.

---

## 2. Frozen Evaluator Rule (Anti-Gaming Contract)

In **Stage 0**, build and verify `src/eval_harness.py`, commit it, and **FREEZE IT** (`eval_harness.py` MUST NOT be modified during Stage 1/2 RSI iterations). It must compute and output JSON + table summaries for all 19 parameters (`MAE`, `RMSE`, `μ`, `σ`, `σ_MAD`), `[X/Fe]` residual MAE, `snrg` / `FeH` / `Logg` stratified slices, `σ_repeat`, and uncertainty calibration.

---

## 3. Two-Stage Method Transfer + Low-Risk Physics Adaptation Strategy

- **Track A (CS Backbone Benchmarking)**: Port `SRSNet`, `TimeMixer`, `TimeXer`, and pure-PyTorch `SST`/`Timer-XL` from `docs/experiment/` and benchmark fairly against reproduced `SpecTE` and `1D-CNN`.
- **Track B (Low-Risk Domain Adaptations on Winning Backbones)**:
  1. Red-end artifact gating/soft-clipping (`pixels 3417–3446`, `|z| > 50`);
  2. Hierarchical `[Fe/H] + Δ[X/Fe]` residual head (`[X/H] = FeH + Δ[X/Fe]`);
  3. Heteroscedastic Student-t / Huber-Gaussian NLL `(μ, log σ²)` + tail weighting (`S/N < 10`, `FeH < -1.0`);
  4. Same-star repeat-observation consistency loss across `object_group` pairs (`43.2%` of stars);
  5. Optional in-domain denoising/masked pretraining strictly on `train_flux.npy`.

---

## 4. Autonomous RSI Loop Protocol (Git + Experiment Log Discipline)

- **Stage 0**: Init `git` (`.gitignore` excluding `*.npy`, `*.npz`, `*.pt`, `*.pth`, `*.ckpt`, `docs/paper/*.pdf`, `__pycache__/`), freeze `src/eval_harness.py` + `src/data_mmap.py` (`VmRSS < 8 GB`), reproduce `SpecTE` & `1D-CNN`, log to `results.tsv` + `docs/RSI_EXPERIMENT_LOG.md`, commit.
- **Stage 1**: Atomic RSI iterations (`iter-01`, `iter-02`, ...). One hypothesis per run → log `VmRSS`, VRAM, wall time, full `valid` metrics → **Keep** (`git commit`) if `valid` improves; **Discard** (`git checkout -- src/`) if not (still log negative results in `results.tsv` + `docs/RSI_EXPERIMENT_LOG.md`). Do not stop until the Section 1 targets are met or cleanly plateaued after ≥8–12 meaningful iterations.
- **Stage 2 & 3**: Leave-One-Out ablations on `valid`, then 3-seed locked `test_flux.npy` replay + publication-ready figures (`results/final_figures/`) + `docs/FINAL_REPORT.md`.

Begin **Stage 0** now.
