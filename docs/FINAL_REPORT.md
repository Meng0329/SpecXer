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

## 3. Baselines (valid, seed 1)
| model | composite | Teff | logg | RV | FeH | [X/Fe] |
|---|---|---|---|---|---|---|
| SpecTE (repro) | 0.2213 | 46.16 | 0.0789 | 4.542 | 0.0374 | 0.0699 |
| StarNet-style CNN | 0.2663 | 64.72 | 0.1207 | 5.287 | 0.0550 | 0.0751 |

## 4. Backbone transfers (to be filled)

## 5. Adaptations and ablations (to be filled)

## 6. Locked test results (to be filled)

## 7. Discussion & limitations (to be filled)
