# RSI Experiment Log — LAMOST 19-Parameter CS-to-Astro Transfer

Protocol: `program.md` (Stage 0–3). Composite = mean over 19 params of MAE / train-σ (lower is better).
All model selection on `valid` only; `test` untouched until Stage 3.
Frozen evaluator: `src/eval_harness.py` (SHA-256 in `docs/FROZEN_EVAL_SHA256.txt`).
Target lines (user-set, valid unless noted): Teff<38 K, logg<0.068, RV<3.10 km/s, FeH<0.031,
strong-line elements <0.033–0.046 dex, medium <0.052–0.082, Cr<0.098 / V<0.128 / Na<0.175;
19/19 over reproduced SpecTE; S/N<12 & FeH<-1 slices and σ_repeat improve ≥15%; [X/Fe] ≥10–15%;
calibration std_z ∈ [0.90, 1.10].

## Environment notes
- GPU 0 = RTX A6000 (~42 GB free of 47 GB; other user processes ~5.7 GB resident).
- CPU RSS ceiling 8 GB: all runs stage flux straight to GPU VRAM in 4096-row chunks; observed peaks ~1.3–1.6 GB.
- Pure PyTorch only (no timm/mamba_ssm); no pip installs.

## Stage 0 — Setup & baselines

**Harness.** `src/eval_harness.py` implements per-param MAE/RMSE/bias/σ/σ_MAD, [X/Fe] residuals,
snrg / FeH / Logg stratified slices, object-level σ_repeat, uncertainty calibration (std_z, 68/95%
coverage), composite score. Verified by synthetic self-test (noise injected at 0.1σ → composite
≈0.080 as expected). **FROZEN** at commit 0027a6b (hash ce160abc…).

**SpecTE reproduction** (`specte_base`, run `results/runs/specte_base/`):
paper architecture re-implemented in pure torch (ViT patch-230/160/8L/16H, CLS token, sin-cos PE,
mu+softplus-var heads, PDPL heteroscedastic NLL on standardized labels, AdamW wd=0.4,
blr=1e-3·bs/256, 3-epoch warmup + per-step cosine, 30 epochs, batch 512, seed 1).
Note: SpecTE's *denoising pretrain* stage needs paired low/high-S/N spectra of the same star,
which this dataset does not contain; the supervised fine-tune path is therefore the baseline
(masked pretraining is treated as an in-domain adaptation, Track B item 5).
Valid composite 0.2213; MAE Teff 46.16 K / logg 0.0789 / RV 4.54 / FeH 0.0374 — within ~1–17%
of the SpecTE numbers quoted in the project targets (45.10 / 0.0802 / 3.87 / 0.0367), so the
reproduction is faithful.

**StarNet-style 1D-CNN** (`starnet_base`): 4×(conv+BN+GELU) stride-2 stack, mean+max pooling,
2-layer MLP; same optimizer/loss. (numbers appended below)

## Stage 1 — CS backbone transfer iterations

(iteration log follows)

### Stage 0 results (valid, seed 1, 30 epochs)

| model | composite | Teff | logg | RV | FeH | [X/Fe] | S/N<12 | FeH<-1 | σ_repeat | std_z | wall | RSS | VRAM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| specte (repro) | **0.2213** | 46.16 | 0.0789 | 4.542 | 0.0374 | 0.0699 | 0.385 | 0.642 | 0.0848 | 1.64 | 6.8m | 1.5GB | 3.6GB |
| starnet (CNN) | 0.2663 | 64.72 | 0.1207 | 5.287 | 0.0550 | 0.0751 | 0.540 | 0.782 | 0.1271 | 1.75 | 11.6m | 1.5GB | 6.2GB |

Conclusion: SpecTE repro is the Stage-0 SOTA reference. Both models' uncertainty is
over-confident on valid (std_z 1.6–1.8) — calibration is a Track B target.

## Stage 1 — backbone transfer iterations

**iter-01 srsnet** — soft selective patching + dynamic reassembly (patch 50/stride 25,
candidate stride 10, 3L Transformer d=128). Hypothesis: adaptive selection of informative
absorption-line windows beats fixed coarse patching.
**iter-03 timexer** — patch tokens + global token cross-attending to 6 exogenous tokens
(snrg/100, log10(1+snrg), row mean/std/max/min; train-stats standardized). Hypothesis:
S/N-aware global context helps low-S/N regimes.
**iter-04 sst** — long (gated dilated conv, patch 115) + short (Transformer, patch 25)
experts with router. Hypothesis: explicit continuum/line scale division helps.
**iter-02 timemixer** — DISCARDED (runtime): Linear mixing on 3450-length activations
OOMs at batch 512; rescheduled with lighter config (scales (2,8), batch 256) if slots open.
**iter-00 specte patch30** — DISCARDED (runtime): 213 s/epoch under GPU contention;
to re-run as patch 50 when GPU is free.

### Stage 1 backbone results (valid, seed 1)

| run | composite | Teff | logg | RV | FeH | [X/Fe] | S/N<12 | FeH<-1 | σ_repeat | std_z | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| specte_base | **0.2213** | 46.16 | 0.0789 | 4.542 | 0.0374 | 0.0699 | 0.385 | 0.642 | 0.0848 | 1.64 | reference |
| iter-01 srsnet | 0.2282 | 50.45 | 0.0885 | **4.007** | 0.0401 | 0.0708 | 0.429 | 0.621 | 0.0924 | 1.53 | discard (RV win noted) |
| iter-03 timexer | 0.2231 | 48.64 | 0.0846 | 4.220 | 0.0375 | 0.0707 | 0.406 | **0.617** | **0.0834** | **1.21** | keep |
| iter-04 sst | 0.2336 | ~ | ~ | ~ | ~ | ~ | ~ | ~ | ~ | 1.48 | discard |

Insights: coarse global attention (SpecTE patch 230) is strong for Teff/FeH; fine patching helps RV
(SRSNet 4.01 vs 4.54); snrg covariates stabilize TimeXer (best calibration 1.21, best metal-poor
slice, best repeat). Next: TimeXer with multi-scale coarse+fine patching, then the 2026 transfers
(Kairos-Spec Top-K multi-granularity + Null expert + DRoPE; MixLinear-Spec dual-domain
segmentation + FFT low-rank; PAMod/DAG phase-amplitude decoupling).

### Stage 1 continued — noise augmentation + 2026 transfers (valid, seed 1)

| run | composite | note |
|---|---|---|
| iter-05 timexer+noise5% | **0.2211** | first to edge past SpecTE (0.2213); FeH<-1 slice -7% (0.597), σ_repeat -6% (0.0795), std_z 1.13 |

In flight: iter-07 Kairos-Spec (Top-K MoS patches + null expert + DRoPE, 50 ep),
iter-08 MixLinear-Spec (pixel segmentation + FFT low-rank filter fusion, 50 ep),
iter-09 PAMod-Spec (phase–amplitude decoupling + snrg covariates, 50 ep),
iter-10 Track-B① on the current best (timexer+noise + artifact gate + FeH+Δ[X/Fe] head).
