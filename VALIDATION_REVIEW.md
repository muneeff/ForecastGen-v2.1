> **Historical record:** this file documents the internal-validation stage before the completed outer-horizon evaluation. For the definitive outer-test evidence, use `OUTER_TEST_RESULTS.md` and `results/outer_test_v1/`.

# ForecastGen v2.1 — Internal validation review

**Scope:** internal validation only. The official M3 18-month outer horizon was not read to produce this report.

## Experimental setup

- 342 short M3 Monthly series.
- Internal train/validation split: last 18 development observations are validation; earlier observations form training.
- 1,501 real training windows, each length 30 (12 context + 18 target).
- FGAN: three completed seeds (11, 29, 47), each checkpoint trained on internal training windows for 1,600 updates, batch 64, three critic steps, width 64.
- Predictor: ResidualMLP; 400 optimizer updates per arm, batch size 64.
- Candidate alpha: 0, 0.25, 0.5, 1, 2.
- Filter: nine time-series window descriptors, training-only standardization, nearest-neighbour q10–q90 band.
- MBB: six-point blocks, equal number of candidate windows per series. FGAN/MBB candidate pools are matched to the same size for direct comparisons. Synthetic-only uses the full filtered FGAN pool.

## Alpha grid

| Arm | Alpha | Mean MASE | Median MASE |
|---|---:|---:|---:|
| Real-only | 0 | 0.951077 | 0.771408 |
| Real+FGAN filtered | 0.25 | **0.933212** | 0.757839 |
| Real+FGAN filtered | 0.50 | 0.944696 | 0.759773 |
| Real+FGAN filtered | 1.00 | 0.945980 | 0.762208 |
| Real+FGAN filtered | 2.00 | 0.960166 | 0.778548 |
| Real+MBB filtered | 0.25 | 0.938226 | 0.765179 |
| Real+MBB filtered | 0.50 | 0.956361 | 0.757315 |
| Real+MBB filtered | 1.00 | 0.957060 | 0.751847 |
| Real+MBB filtered | 2.00 | 0.980577 | 0.775385 |
| Synthetic-only (full filtered FGAN pool) | — | 0.976196 | 0.775575 |
| Real+FGAN raw (no filter) | 0.25 | 0.937822 | 0.763449 |

The conservative one-standard-error rule selected `alpha=0.25`. Its paired mean difference versus Real-only was -0.017865 MASE, with paired standard error 0.002700. The result was consistent in all three training seeds:

| Seed | Real-only | Filtered FGAN, alpha 0.25 | Filtered MBB, alpha 0.25 |
|---:|---:|---:|---:|
| 11 | 0.941169 | 0.930632 | 0.933914 |
| 29 | 0.956434 | 0.941316 | 0.945419 |
| 47 | 0.955627 | 0.927688 | 0.935347 |

## Paired effects across 342 series

Each series' score was averaged across the three seeds before paired inference. Bootstrap intervals resample series (30,000 replicates). Wilcoxon signed-rank p-values are two-sided; Holm correction covers the five declared paired comparisons in the table.

| Comparison (first minus second) | Mean MASE delta | Median delta | Series win rate (negative) | Bootstrap 95% CI | Wilcoxon p, Holm |
|---|---:|---:|---:|---:|---:|
| Filtered FGAN 0.25 vs Real-only | -0.017865 | -0.013373 | 65.8% | [-0.023214, -0.012582] | 1.41e-11, 7.03e-11 |
| Filtered MBB 0.25 vs Real-only | -0.012850 | -0.010139 | 65.5% | [-0.016853, -0.008870] | 2.82e-10, 1.13e-9 |
| Filtered FGAN 0.25 vs matched filtered MBB 0.25 | -0.005014 | -0.001469 | 53.5% | [-0.009454, -0.000584] | 0.0332, 0.0995 |
| Filtered FGAN 0.25 vs raw FGAN 0.25 | -0.004610 | +0.000496 | 49.1% | [-0.008421, -0.000938] | 0.1157, 0.2314 |
| Synthetic-only vs Real-only | +0.025119 | -0.004792 | 53.2% | [+0.006069, +0.045338] | 0.7321, 0.7321 |

## Interpretation

1. On this internal validation cohort, filtered FGAN augmentation at alpha 0.25 improved mean MASE relative to Real-only by about 1.88% of the Real-only baseline. The paired interval excludes zero and the result appeared in all three training seeds.
2. MBB at the same nominal alpha also improved over Real-only. Therefore the existence of an augmentation benefit is not unique to FGAN.
3. FGAN's average score was lower than matched filtered MBB by 0.0050 MASE, but this difference did not survive Holm correction (adjusted p=0.0995). Do not claim statistically confirmed superiority over MBB from these results.
4. The synthetic-only arm had worse mean MASE than Real-only. Synthetic windows appear to be more appropriate as an augmentation source than as a full replacement for real training windows.
5. The filter-vs-raw FGAN mean difference had a bootstrap interval below zero, but median and win-rate were not favorable and the Wilcoxon test was not significant. The filter is retained as a training-only heuristic and its incremental value remains uncertain.
6. The first NLinear/raw-FGAN experiment selected alpha 0.0. The present validation uses ResidualMLP, chosen after observing architecture-dependent validation behavior. This model selection is disclosed; the untouched outer horizon is necessary to test the whole selected pipeline without reusing validation evidence.

## Limits

- Three FGAN training seeds are available. Series-level bootstrapping does not fully capture between-training-seed uncertainty.
- These are internal validation results, not outer-test confirmation.
- Alpha was selected on this validation cohort; no further model/ratio changes should be made after inspecting the outer horizon.
- Results apply to this short M3 cohort, context 12, horizon 18, ResidualMLP, and specified training budget. Do not generalize to all time-series tasks or architectures.
