# Research Protocol v2.1 — ForecastGen

**Status:** v2.1 internal-validation design frozen for outer-test confirmation. The validation findings below were observed without reading the official M3 outer horizon. This protocol does not yet claim outer-test success.

## 1. Research question

Does adding quality-screened FGAN-generated univariate windows improve a global forecaster on short monthly series, relative to real-only training and a matched Moving Block Bootstrap (MBB) augmentation baseline? How does the effect vary with the synthetic-to-real ratio?

## 2. Dataset and task

- Source: public M3 Monthly TSF data, 1,428 series.
- Selected cohort: 342 series with development histories of 48–61 months after reserving the official 18-month horizon.
- Univariate monthly forecast: context 12, horizon 18; complete window length 30.
- `m3_monthly_short_development.json` physically excludes outer-test values and is used for internal selection.
- `m3_monthly_short_cohort.json` contains the reserved outer horizon and is reserved for the final evaluator only.

## 3. Temporal protocol

1. Internal validation uses the final 18 observations of each development history. Earlier observations alone form internal training.
2. All real windows are wholly contained in the internal training partition. Internal training yields 1,501 windows across 342 series.
3. Per-series normalization statistics are fitted using internal training history only.
4. FCM descriptor scaling and cluster centers are fitted from internal training windows only.
5. FGAN and all augmentation methods use training windows only. Validation labels are used only to choose the synthetic-to-real ratio.
6. Final evaluation refits models on the full development history and forecasts the official 18-month outer horizon. No outer-test value may affect model selection, training, normalization, FCM, synthetic filtering, or alpha choice.

## 4. FGAN

- Global conditional residual 1D CNN generator and critic.
- Each generated sample is a 30-point univariate window.
- Conditions: three FCM memberships derived from nine descriptors: window mean, log standard deviation, trend slope, log first-difference standard deviation, and ACF at lags 1, 2, 3, 6, and 12.
- FCM: 3 clusters, fuzzifier 2; all descriptor scaling and centers fitted from training windows only.
- Training objective: conditional WGAN-GP (`create_graph=True`), 3 critic updates per generator update, EMA generator weights, plus batch-level ACF and first-difference moment matching.
- Validation FGAN training: 1,600 generator updates, batch size 64, critic steps 3, width 64; seeds 11, 29, 47. Final refit: 1,800 updates and 10 seeds.
- Temporal auxiliary losses are not Lyapunov exponent losses and do not imply a formal stability theorem.

## 5. Training-only synthetic quality filter

For both FGAN and MBB candidate pools:

1. Compute nine descriptors for each real training window.
2. Standardize descriptors using only the real training-window mean and standard deviation.
3. Compute real leave-one-out nearest-neighbour distances in descriptor space.
4. Compute each synthetic candidate's nearest-real distance.
5. Retain candidates with distance between the 10th and 90th percentiles of real leave-one-out nearest-neighbour distances.

The lower threshold suppresses near-duplicates; the upper threshold suppresses out-of-support candidates. This is a heuristic, not a validity or privacy guarantee. FGAN and MBB use exactly the same filter.

## 6. MBB comparator and pool matching

- Six-observation contiguous moving blocks are concatenated within one series; blocks never cross series.
- MBB generates the same candidate count per series, matching FGAN's owner-balanced sampling rather than weighting longer histories more heavily.
- The filtered FGAN and MBB pools are downsampled without replacement to equal size before their direct Real+ augmentation comparisons.
- Synthetic-only uses the full filtered FGAN pool, not the downsampled comparison pool.

## 7. Predictor

One global ResidualMLP is used in all forecasting arms:

- input: 12 values; hidden layers: 64 and 64; GELU activations; LayerNorm; dropout 0.1; output: 18 values;
- a residual path adds the final context value back to the forecast;
- AdamW learning rate 0.001, weight decay 0.001, gradient clipping 1.0;
- same number of optimizer updates and batch size across arms.

The predictor architecture is fixed for this v2.0 validation and final test. It was chosen after internal validation showed that augmentation utility depended on predictor architecture; this selection is disclosed and the outer horizon remains the independent confirmation.

## 8. Experimental arms

- Real-only.
- Real+FGAN at alpha in `{0.25, 0.5, 1, 2}`.
- Synthetic-only using the full filtered FGAN pool.
- Real+MBB at each matched positive alpha.
- Raw-FGAN augmentation at alpha 0.25 as a filter ablation.

`alpha = N_synthetic / N_real`; alpha 0 is Real-only. In each mixed training batch, the expected synthetic fraction is `alpha / (1 + alpha)`.

## 9. Internal selection rule

The cohort-level alpha is selected from `{0, 0.25, 0.5, 1, 2}` using internal validation only. The candidate with the lowest mean MASE is eligible, but a positive alpha is retained only when its paired mean improvement over Real-only exceeds one paired standard error across series. Otherwise alpha 0 is retained. The rule does not select per-series alpha.

## 10. Metrics and inference

- Primary metric: seasonal MASE, period 12, scaled using each series' training history.
- Secondary metric: sMAPE.
- Report per-series effects, seed means, medians, win rates, bootstrap 95% CIs (resampling series), Wilcoxon paired tests, and Holm correction for the declared pairwise validation comparisons.
- Internal validation uses three model seeds. Outer confirmation uses ten new seeds.
- No domain subgroup analysis is allowed: the included TSF export has no verified M3 domain labels.

## 11. Internal validation findings (not outer confirmation)

Across 342 series and three seeds:

| Arm | Mean MASE |
|---|---:|
| Real-only | 0.95108 |
| Real+FGAN, alpha 0.25 | 0.93321 |
| Real+FGAN, alpha 0.50 | 0.94470 |
| Real+FGAN, alpha 1.00 | 0.94598 |
| Real+FGAN, alpha 2.00 | 0.96017 |
| Real+MBB, alpha 0.25 | 0.93823 |
| Synthetic-only | 0.97620 |

The selected alpha is 0.25. Paired mean MASE difference (FGAN alpha 0.25 minus Real-only) is -0.017865, bootstrap 95% CI [-0.023214, -0.012582], series win rate 65.8%, Wilcoxon p=1.41e-11 (Holm-adjusted p=7.03e-11). MBB alpha 0.25 also improves over Real-only (mean paired difference -0.012850; Holm-adjusted p=1.13e-9). FGAN minus matched MBB is -0.005014 MASE, but its Holm-adjusted p=0.0995; do not claim confirmed FGAN superiority over MBB from this validation. Synthetic-only is worse on mean MASE than Real-only.

The initial NLinear/raw-FGAN validation run selected alpha 0.0. The v2.1 ResidualMLP was selected after architecture-dependent validation exploration; this is explicitly part of the model-selection history. The outer test, not another validation adjustment, must determine whether the selected pipeline generalizes.

## 12. Final outer-test protocol

After the alpha selection file is frozen:

- refit FGAN and the predictor on full development histories;
- evaluate the selected adaptive policy (Real+FGAN at alpha 0.25) as primary;
- report Real-only, Synthetic-only, MBB at matching ratios, the predeclared positive alpha dose-response grid, and raw-FGAN filter ablation as secondary comparisons;
- no alpha or model setting may be changed after inspecting the outer horizon;
- report every predeclared arm and adjust any inferential comparisons for multiplicity.

## 13. Limitations

This is a short-series cohort experiment and does not establish results for all time-series data or forecasting architectures. MASE and sMAPE can behave differently for intermittent or low-volume series; report distributions rather than only averages. The training-only nearest-neighbour filter is heuristic. MBB is one classical comparator at block length six, not an exhaustive comparison against all augmentation methods. The internal result is promising but must not be described as externally confirmed until the outer evaluation is complete.
