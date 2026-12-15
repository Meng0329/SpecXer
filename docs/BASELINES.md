# Comparison baselines (valid split, frozen eval_harness)

All baselines use the identical train/valid object split, the frozen evaluator
(SHA-256 ce160abc…) and stay under the 8 GB RSS red line.

| baseline | model family | composite | Teff | RV | notes |
|---|---|---|---|---|---|
| StarNet (1D-CNN) | CNN | 0.2663 | ~ | ~ | Stage-0 locked reference |
| SpecTE (reproduction) | ViT | 0.2213 | 46.16 | 4.542 | Stage-0 locked reference |
| The Cannon | quadratic generative + Gauss-Newton | **0.7627** | — | — | GN 8 iters, valid-inferred |
| SHBoost-style GBDT | HistGradientBoostingRegressor (xgboost substitute) | **0.2703** | 66.46 | 4.130 | 256 PCA comps, 600 iters |
| StarGRUNet | BiGRU + additive attention (stad831.pdf) | 0.2529 | 60.92 | 5.387 | fair 60 ep + noise-aug; 0/19 beats SpecTE reproduction |
| SpecTE + same-star pretrain | ViT + 45,529-pair denoise pretrain | 0.2225 | 46.64 | 3.878 | fair 60 ep finetune; pretrain cuts RV 4.54→3.88 but Teff/FeH slightly worse; best-SpecTE reference stays 0.2213 |
| SRSNet fair tuning | soft selective patches | 0.2228 | 47.43 | 3.732 | fair 60 ep + noise-aug; best baseline RV, 1/19 beats SpecTE reproduction |

Main-line reference: iter-14 dual-grid 0.2154 single / 0.2098 three-run ensemble.
