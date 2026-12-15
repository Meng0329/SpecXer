# Architecture Decision Log

## Stage 0
- **Framework**: single `src/train.py` + registry (`src/models/`); data resident on GPU 0
  (train 2.31 GB + valid 0.63 GB fp32), CPU RSS ~1.5 GB peak (limit 8 GB).
- **Labels**: standardized with train-split mean/σ (physical); eval unstandardizes.
- **Objective**: SpecTE's PDPL heteroscedastic Gaussian NLL shared by all models
  (0.5·log σ² + 0.5·(y−μ)²/σ² on z-scored targets), var head = softplus + 1e-4.
- **SpecTE port**: timm ViT replaced by `nn.TransformerEncoder` (identical math for the
  supervised path; pre-norm=False as in timm default blocks).
- **Schedule**: per-step cosine with 3-epoch warmup, lr0 = blr·batch/256 (SpecTE convention).

## Stage 1 transfer deviations from reference repos (documented per program.md §2)
- **SRSNet**: hard argmax selective patching → differentiable softmax over candidate windows
  (soft reassembly); the reference's score-renormalization no-op is dropped. Candidate windows
  strided by 10 (memory), patch 50/stride 25, + vanilla Transformer encoder + attn-pool head.
- **TimeMixer**: forecasting head → attn/mean-pool regression head; scales (2,8,32) avg-pool
  (batch-512 VRAM: the original (1,4,16) OOMs at Linear(3450→862) on (B,D,T)).
- **TimeXer**: exogenous tokens = standardized [snrg/100, log10(1+snrg), row mean/std/max/min]
  (6); global token cross-attends each layer; head reads global token.
- **SST**: mamba long expert (unavailable) → gated dilated-conv long expert; short expert =
  Transformer over fine patches; router = softmax gate over pooled experts; fusion by gated
  concat on the fine grid.
