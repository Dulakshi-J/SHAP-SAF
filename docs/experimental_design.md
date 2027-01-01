# Experimental design and parameters

Full description: Section 4 of the paper. Summary of what the code implements (`study1/src/shap_saf_study1.py`).

## Protocol
- 1,200 s per participant, 1 observation per second, 200 participants per dataset (240,000 rows).
- Stressor s(t): 0 for t < 300; sigmoid `1/(1+exp(-10((t-300)/600-0.5)))` for 300 <= t < 900; `exp(-(t-900)/60)` afterwards.
- Stressor onsets for `eda_peak`: t = 350, 450, 550, 650, 750.
- Target: Low (s < 0.33), Medium (0.33 <= s < 0.67), High (s >= 0.67); class shares 65.9% / 10.6% / 23.5%.
- Per seed: participants split 160 train / 40 test (same indices for S and R).

## Real-world-like data R (also the `control` simulator)
| Quantity | Distribution (clipping) |
|---|---|
| resting HR | N(70, 12^2) [45, 100] |
| peak HR | N(115, 15^2) [100, 160] |
| baseline RMSSD | N(55, 20^2) [10, 120] |
| baseline EDA | N(2.0, 0.8^2) [0.5, 6.0] |
| baseline reaction time | N(350, 60^2) [200, 600] |
| baseline pupil | N(4.0, 0.5^2) [2.5, 6.0] |
| optimal stress level s* | N(0.5, 0.1^2) [0.2, 0.8] |
| curvature k | N(0.8, 0.2^2) |
| maximum performance | N(0.85, 0.1^2) |

Signals: HR sigmoid response, noise SD 3; RMSSD `HRV0 (1 - 0.6 s^0.8)`, noise SD 5; EDA `max(0.1, EDA0 (1 + 2.5 s) + noise)`, noise SD 0.1; reaction time `RT0 (1 + k (s - s*)^2)`, noise SD 20;
performance `PM (1 - |s - s*|/(1 - s*))`, noise SD 0.05; respiration `15 + 8 s`, noise SD 1.5; pupil `PU0 + 1.5 s`, noise SD 0.1.

## Artefacts (flags in `gen(rng, smooth, linear, nostartle, homog)`)
| Config | Flags | Effect |
|---|---|---|
| control | none | S generated exactly as R (independent participants) |
| A1 | smooth | Gaussian smoothing (sigma = 3 s) of noise-free HR/RMSSD/EDA, noise SD 0.5/0.5/0.05 |
| A2 | linear | linear HR, RMSSD, reaction time (`RT0 (1 + 0.5 s)`), performance (`0.85 (1 - 0.7 s)`); noise SD 5 (RT), 0.02 (performance) |
| A3 | nostartle | `eda_peak` = 0 |
| A4 | homog | narrow baselines: HR0 N(70,3^2), HRmax N(115,5^2), HRV0 N(55,5^2), EDA0 N(2,0.2^2), RT0 N(350,15^2), PU0 N(4,0.1^2); no clipping |
| all | all four | original simulator |

## Model, SHAP, diagnostics
- XGBoost: 300 trees, depth 6, learning rate 0.05, subsample 0.8, colsample 0.8, `mlogloss`, class-balanced weights, `random_state` = seed.
- Exact TreeSHAP via XGBoost `pred_contribs` (identical to `shap.TreeExplainer`); 5,000 observations per evaluation set; mean |SHAP| over observations and classes.
- Shift = MAS(R-test) - MAS(S-test). Rule: artefact if shift < -delta, fully transferable if |shift| <= delta/2, else partially transferable (delta = 0.005 primary).
- Curve distance (High class): RMS difference of ten-bin mean-SHAP curves (decile bins of S-test values) divided by mean |SHAP| of the feature on S-test.

## Design labels (ground truth)
Partially transferable: hr, hrv_rmssd, eda_level, eda_slope, pupil (pupil only because A4 narrows its baseline distribution in S). Simulator artefact: eda_peak, rt, perf_score. Fully transferable: rr (the only feature with an identical generating process in S and R). The trivial all-partial rule therefore scores 5/9 = 55.6%.
