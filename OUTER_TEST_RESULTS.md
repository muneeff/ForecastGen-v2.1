# ForecastGen v2.1 — Outer-test results

**Status:** completed outer-horizon evaluation; analysis uses the predeclared v2.1 design. The M3 outer horizon has now been inspected and must not be treated as an untouched test set in subsequent tuning.

## Design and analysis unit

- 342 short M3 Monthly series.
- Development history lengths: 48–61 observations.
- Context: 12 months; forecast horizon: 18 months.
- Primary metric: seasonal MASE, period 12; lower is better.
- Selected cohort-level synthetic-to-real ratio from internal validation: `alpha = 0.25`.
- Ten new model-training seeds: 101–110.
- Eleven learned arms and eleven predeclared inferential comparisons.
- For paired inference, each series' MASE was averaged over the ten seeds. The independent analysis units in the paired tests are the 342 series, not 3,420 seed-series rows.
- Two-sided Wilcoxon signed-rank tests; Holm correction across the complete family of eleven comparisons.
- 95% percentile paired-bootstrap confidence intervals resample series (30,000 replicates). Intervals are pointwise, not simultaneous.

## Arm-level performance

| Arm | Mean series-average MASE | Median series-average MASE | SD of seed mean MASE | Mean sMAPE |
|---|---:|---:|---:|---:|
| Real-only | 0.760431 | 0.699315 | 0.010368 | 23.753974 |
| Filtered Real+FGAN, alpha 0.25 | 0.753044 | 0.682491 | 0.012318 | 23.413410 |
| Filtered Real+MBB, alpha 0.25 | 0.752290 | 0.687890 | 0.013616 | 23.352952 |
| Filtered Real+FGAN, alpha 0.50 | 0.754166 | 0.676605 | 0.010868 | 23.367088 |
| Filtered Real+MBB, alpha 0.50 | 0.757405 | 0.686128 | 0.014359 | 23.390425 |
| Filtered Real+FGAN, alpha 1.00 | 0.762986 | 0.684855 | 0.012174 | 23.466705 |
| Filtered Real+MBB, alpha 1.00 | 0.761691 | 0.685314 | 0.010713 | 23.352838 |
| Filtered Real+FGAN, alpha 2.00 | 0.776352 | 0.688796 | 0.010831 | 23.640800 |
| Filtered Real+MBB, alpha 2.00 | 0.773338 | 0.695792 | 0.014627 | 23.333241 |
| Raw Real+FGAN, alpha 0.25 | 0.757705 | 0.683421 | 0.011236 | 23.386196 |
| Synthetic-only | 0.821221 | 0.722668 | 0.018756 | 24.279796 |

Fixed non-learned baselines, reported descriptively and excluded from the eleven learned-arm tests:

| Baseline | Mean MASE | Median MASE | Mean sMAPE |
|---|---:|---:|---:|
| Naive | 1.013239 | 0.829465 | 29.526035 |
| SeasonalNaive12 | 0.968429 | 0.900708 | 28.657342 |

## Predeclared paired comparisons

`Delta MASE` is tested arm minus reference arm. Negative values favour the tested arm. The confidence interval is for the mean paired difference across series.

| Comparison | Mean delta | Median delta | Series win rate | 95% paired-bootstrap CI | Holm-adjusted p |
|---|---:|---:|---:|---:|---:|
| Synthetic-only vs Real-only | +0.060790 | +0.002214 | 49.12% | [+0.034856, +0.087845] | 0.435084 |
| FGAN 0.25 vs Real-only | −0.007387 | −0.006717 | 63.45% | [−0.011850, −0.002849] | 0.000004 |
| MBB 0.25 vs Real-only | −0.008141 | −0.008126 | 64.91% | [−0.012704, −0.003462] | 0.000003 |
| FGAN 0.50 vs Real-only | −0.006265 | −0.010217 | 62.28% | [−0.011806, −0.000774] | 0.000056 |
| MBB 0.50 vs Real-only | −0.003026 | −0.006036 | 58.48% | [−0.009064, +0.003202] | 0.044689 |
| FGAN 1.00 vs Real-only | +0.002555 | −0.007236 | 56.43% | [−0.005956, +0.011247] | 0.186378 |
| MBB 1.00 vs Real-only | +0.001260 | −0.005731 | 57.60% | [−0.007944, +0.010650] | 0.388770 |
| FGAN 2.00 vs Real-only | +0.015921 | −0.006564 | 53.22% | [+0.002877, +0.029487] | 1.000000 |
| MBB 2.00 vs Real-only | +0.012907 | −0.006565 | 55.26% | [−0.001650, +0.027735] | 1.000000 |
| Raw FGAN 0.25 vs Real-only | −0.002726 | −0.006389 | 59.65% | [−0.009328, +0.003995] | 0.005732 |
| FGAN 0.25 vs MBB 0.25 | +0.000754 | +0.000224 | 48.25% | [−0.001334, +0.002909] | 1.000000 |

## Interpretation

1. Filtered FGAN augmentation at the internally selected alpha of 0.25 reduced mean series-average seasonal MASE relative to Real-only; the two-sided Wilcoxon result remained significant after Holm correction.
2. Matched filtered MBB at alpha 0.25 also improved relative to Real-only.
3. The direct FGAN-versus-MBB comparison at alpha 0.25 was not significant after Holm correction. The experiment therefore does not establish FGAN superiority over the matched MBB comparator; non-significance is not proof of equivalence.
4. FGAN at alpha 0.50 also improved relative to Real-only after Holm correction. Larger ratios did not show statistically supported improvements.
5. Synthetic-only had a higher mean MASE than Real-only. Synthetic windows should not be presented as a replacement for real training data in this experiment.
6. The raw-FGAN arm was statistically different from Real-only, but the predeclared comparison family did not include a direct filtered-FGAN-versus-raw-FGAN test. Do not claim the filter's incremental benefit is established by these tests.

## Seed variability and inference limits

The ten seeds are not treated as independent series observations in the primary paired tests. Seed-level outputs are descriptive. The mean MASE improvement for FGAN at alpha 0.25 was not in the favourable direction in every seed; therefore, avoid claiming consistent improvement across training seeds.

The paired-bootstrap intervals and Wilcoxon tests quantify variation across the selected 342 series conditional on the ten fitted seeds. They do not quantify generalization across independent datasets and do not fully capture training-seed uncertainty. The intervals are pointwise, not simultaneous. Fixed Naive and SeasonalNaive12 baselines are descriptive and were excluded from the eleven inferential comparisons.

## Reproducibility artifacts

- Raw per-series/seed results: `results/outer_test_v1/final_per_series.csv`
- Outer-run manifest: `results/outer_test_v1/experiment_manifest.json`
- Per-arm summary: `results/outer_test_v1/statistical_analysis/final_arm_summary.csv`
- Inferential comparisons: `results/outer_test_v1/statistical_analysis/final_statistical_tests.csv`
- Seed summaries: `results/outer_test_v1/statistical_analysis/final_per_seed_summary.csv`
- Seed-level paired effects: `results/outer_test_v1/statistical_analysis/final_per_seed_effects.csv`
- Analysis manifest: `results/outer_test_v1/statistical_analysis/analysis_manifest.json`
