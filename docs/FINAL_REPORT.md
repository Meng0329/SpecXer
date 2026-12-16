# LAMOST 19-Parameter Regression — CS-to-Astro Transfer & RSI Final Report

(Stage 3 locked replay. Filled after Stage 2 ablations and the one-shot test replay.)

## 1. Question
Can proven 2024–2025 CS time-series/sequence architectures, transferred to 1D LAMOST spectra
plus low-risk stellar-physics adaptations, decisively beat the SpecTE SOTA on all 19 parameters
and in stratified regimes (S/N, [Fe/H], giants/dwarfs, repeat observations)?

## 2. Protocol
- Object-level 70/20/10 split, zero leakage; all development on `valid`; `test` touched once.
- Frozen evaluator `src/eval_harness.py` (hash ce160abc…), composite = mean_p MAE_p / σ_p(train).
- Target lines: Teff<38 K, logg<0.068, RV<3.10, FeH<0.031; elements ≈0.84× SpecTE; 19/19 win;
  S/N<12 & [Fe/H]<-1 slices and σ_repeat ≥15% better; [X/Fe] ≥10–15%; calibration std_z∈[0.9,1.1].

## 3. Baselines (valid, seed 1, identical split + frozen evaluator)

| model | composite | Teff | logg | RV | FeH |
|---|---|---|---|---|---|
| SpecTE (repro) | 0.2213 | 46.16 | 0.0789 | 4.542 | 0.0374 |
| SpecTE + same-star pretrain (fair) | 0.2225 | 46.64 | 0.0792 | 3.878 | 0.0375 |
| StarGRUNet (BiGRU+attn, stad831) | 0.2529 | 60.92 | 0.1217 | 5.387 | 0.0488 |
| SRSNet (fair 60ep) | 0.2228 | 47.43 | 0.0825 | 3.732 | 0.0380 |
| StarNet-style CNN | 0.2663 | 64.72 | 0.1207 | 5.287 | 0.0550 |
| SHBoost-style GBDT (HistGBR, sklearn) | 0.2704 | 66.46 | 0.1294 | 4.130 | 0.0533 |
| The Cannon (quadratic generative + GN) | 0.7627 | ~ (see baselines dir) | | | |

Note: xgboost is not installed (red line forbids pip), so the SHBoost baseline uses
sklearn's HistGradientBoostingRegressor on the dataset's 256-component PCA features.

## 4. Backbone transfers (valid, all frozen evaluator)

Backbone chain (Stage 1): StarNet CNN 0.2663 → SST 0.2336 → SRSNet 0.2282 (naive) /
0.2228 (fair; best baseline RV 3.73) → TimeMixer 0.2311 (killed) → TimeXer 0.2231 →
TimeXer patch30 + noise-aug 0.2211 (beat SpecTE reproduction 0.2213). 2026 transfers
(Kairos 0.2308, MixLinear 0.2311 killed, PAMod underfit) were negative — noted as
negative results. Dual-grid TimeXerMS 0.2154, rvalign front-end 0.2151 (tie with
plain trunk; RV fixed but no net gain).

## 5. Adaptations and ablations (valid)

Factor accumulation chain to the locked recipe:
SpecTE 0.2213 → TimeXer 0.2211 → patch30 0.2174 → +same-star pretrain+consistency
0.2150 → +metal-poor ×3 0.2141 (locked, iter23).

Leave-one-out ablations at the locked base (control 0.2147):
| factor removed | composite | Δ |
|---|---|---|
| Student-t NLL → PDPL | 0.2168 | +0.0021 (real) |
| snrg covariate | 0.2146 | −0.0001 (neutral single-model) |
| repeat-consistency λ | 0.2143 | −0.0004 (neutral single-model) |
| xfe-head | 0.2146 | −0.0001 (neutral; kept for physics) |
| dual-grid | 0.2150 vs 0.2154 | −0.0004 (neutral, cited) |

Negative results worth reporting: weak-line loss weighting (0.2189), low-S/N row
weighting (0.2149, S/N<12 slice unchanged), repeat-λ 0.15 (identical), post-hoc
affine de-shrink (worse everywhere — weak-line error is a label-noise floor, flat
across S/N bins), d256 capacity push 0.2198, rvalign v1/v2, TTA no gain.

## 6. Locked test results (to be filled)

## 7. Discussion & limitations (to be filled)
