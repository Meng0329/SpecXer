# Autonomous Research Program (`program.md`) — LAMOST 19-Parameter CS-to-Astro Method Transfer & Dual-GPU RSI Loop

You are an autonomous ML & astrophysics research agent operating in `/data/mzb/lamost`.
Your mission: **transfer, adapt, and benchmark 2024–2026 top-tier CS sequence/spectral architectures** (bringing in **2026 SOTA** mechanisms alongside `docs/experiment/`) plus targeted, low-risk stellar-physics adaptations to **decisively beat SpecTE across all 19 parameters and stratified regimes** at **ApJ / MNRAS / A&A** publication quality.

---

## 0. Dual-GPU Compute & Hard Guardrails

- **Dual-GPU Acceleration (`GPU 0 + GPU 1`, 2× RTX A6000 48GB)**:
  - Both GPU 0 and GPU 1 are available (~42–48 GB VRAM each).
  - **RSI Exploration / Ablation Mode (2× Throughput)**: Run **2 independent experiments in parallel**, pinning one to `CUDA_VISIBLE_DEVICES=0` and one to `CUDA_VISIBLE_DEVICES=1` (separate `--tag` & log files; never collide on `results.tsv` writes—use file lock or `record_result.py`).
  - **DDP Mode (Heavy/Final Runs)**: Support `torchrun --nproc_per_node=2 -m src.train --ddp ...` for long pretraining, large-model sweeps, and Stage 3 multi-seed test replays.
- **RAM Hard Ceiling (< 8 GB Total RSS across concurrent jobs)**:
  - Python 3.12.3 + `torch 2.10.0+cu128` + `einops 0.8.2` + `psutil 7.2.2` (no `mamba_ssm`/`timm`; pure PyTorch only; no `pip install`).
  - Continue chunked GPU tensor staging / `mmap_mode="r"` (`num_workers=0`). Since each process uses ~1.5 GB RSS, 2 parallel GPU jobs use ~3.0 GB total (< 8 GB ceiling). Always log `peak_rss_gb`.
- **Data & Split Integrity**:
  - Only `/data/mzb/lamost/dataset/` (`train_flux.npy`, `valid_flux.npy`, `test_flux.npy`, `membership.csv`). Object-level split only.
  - **NEVER tune or select on `test_flux.npy`.** All RSI iterations evaluate only on `valid`.

---

## 1. Quantitative SOTA Benchmark & Hard Target Thresholds

Lower is better (`MAE` & `σ`, `|μ| ≈ 0`), anchored to **SpecTE Table 1** (`Zhao et al. 2025, ApJS 278:41`):

| Parameter | SpecTE Paper (`μ` / `σ` / `MAE`) | **Target `MAE`** | **Target `σ`** |
|---|---:|---:|---:|
| `Teff` [K] | +0.198 / 90.23 / **45.10** | **< 38.0 K** | **< 78.0 K** |
| `Logg` [dex] | -0.000 / 0.160 / **0.0802** | **< 0.068 dex** | **< 0.138 dex** |
| `RV` [km/s] | +0.023 / 9.88 / **3.87** | **< 3.10 km/s** | **< 8.20 km/s** |
| `FeH` [dex] | +0.001 / 0.064 / **0.0367** | **< 0.031 dex** | **< 0.055 dex** |
| `MgH/SiH/CaH/NiH/CH/AlH/MnH` | **0.0389–0.0546** | **< 0.033–0.046** | **< 0.054–0.080** |
| `OH/SH/KH/TiH/NH` | **0.0623–0.0983** | **< 0.052–0.082** | **< 0.082–0.145** |
| `CrH / VH / NaH` | **0.1177 / 0.1526 / 0.2091** | **< 0.098 / 0.128 / 0.175** | **< 0.175 / 0.198 / 0.280** |

**Additional Mandatory Targets (vs. Reproduced SpecTE on `valid`)**:
- **19/19 parameters** beat reproduced SpecTE simultaneously.
- **`S/N < 12`**, **`FeH < -1.0`**, and **`σ_repeat`**: ≥ **15%** improvement vs. reproduced SpecTE.
- **`[X/Fe]` residual MAE**: ≥ **10–15%** improvement.
- **Calibration `std_z`**: in `[0.90, 1.10]`.

---

## 2. 2026 + 2024–2025 CS SOTA Architectures & Domain Adaptations

### Track A: 2026 CS SOTA Backbones (Pure PyTorch, Priority Exploration)
1. **Kairos-Spec (NeurIPS 2026 — `foundation-model-research/Kairos`)**:
   - *Mixture-of-Size Encoder* (Top-K multi-granularity router with null experts: fine patches for dense absorption-line regions, coarse patches for smooth continuum, null routing for edge artifacts) + *Dynamic Rotary Position Embedding (DRoPE)* modulated by instance spectral features.
2. **MixLinear-Spec (ICLR 2026 — `aitianma/MixLinear`)**:
   - *Dual-Domain Time + Frequency*: Segment-based local trend/line extraction in pixel domain + *Adaptive Low-Rank Spectral Filtering in FFT domain* (`torch.fft.rfft`), cleanly separating broadband continuum from narrow lines in $O(n)$.
3. **PAMod-Spec (NeurIPS 2026)**:
   - *Phase-Amplitude Modulation*: Explicitly decouples phase shifts (Doppler `RV`) from amplitude modulation (line depth / `Teff, Logg, [X/H]`).
4. **DAG / TimeXer-MultiScale (ICML 2026 / NeurIPS 2024)**:
   - Dual correlation with exogenous `snrg` + global continuum tokens, combining SpecTE-scale global context with SRSNet-style fine-grained windows (which already cut `RV` MAE to `4.01` vs SpecTE `4.54`).

### Track B: Low-Risk Astrophysical Adaptations (On Winning Backbones)
1. Red-end artifact gating (`pixels 3417–3446`, `|z| > 50`);
2. Hierarchical `[Fe/H] + Δ[X/Fe]` residual head (`[X/H] = FeH + Δ[X/Fe]`);
3. Heteroscedastic Student-t / Huber-Gaussian NLL `(μ, log σ²)` + tail weighting (`S/N < 10`, `FeH < -1.0`);
4. Same-star repeat-observation consistency loss (`43.2%` repeat objects in `train`);
5. In-domain masked/denoising pretraining strictly on `train_flux.npy`.

---

## 3. Frozen Evaluator & Atomic RSI Protocol

- `src/eval_harness.py` (SHA-256 `ce160abc...`) is **FROZEN**. Never touch `test_flux.npy` in Stage 1/2.
- Every atomic iteration must update `results.tsv`, `docs/RSI_EXPERIMENT_LOG.md`, and `git commit` on improvement (or `git checkout -- src/` on regression).
- Complete Stage 2 Leave-One-Out ablations on `valid`, then Stage 3 3-seed `test` replay + `results/final_figures/` + `docs/FINAL_REPORT.md`.
