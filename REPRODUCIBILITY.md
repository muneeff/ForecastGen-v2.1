# Reproducibility and data note

## Canonical analysis outputs

- `results/outer_test_v1/final_per_series.csv`: canonical 342-series × 10-seed outer results (including fixed baselines).
- `results/outer_test_v1/statistical_analysis/`: statistics regenerated from that CSV using `scripts/analyze_final.py` and the accompanying experiment manifest.
- `results/validation_internal/`: cohort-level alpha-selection evidence and selected-alpha artifact.
- `supplementary/phase3_statistical_benchmarks/`: contextual ETS, Theta, and Fourier OLS benchmark outputs and scripts.
- `supplementary/quality_diagnostics/`: Phase 2 quality/diversity and duplicate-diagnostic arrays/metadata.

## Reproduction limits

1. Final outer-stage generator/forecaster checkpoints for every seed 101–110 are not included. Aggregate per-series/per-seed predictions and their statistical analysis are included; complete reconstruction from all final trained weights is not possible from this release alone.
2. The quality/duplicate candidate-pool arrays were reconstructed from saved checkpoints and seeds because the original raw candidate arrays were not archived. Recorded candidate, retained, and matched counts were checked, but bytewise identity to the original unarchived arrays is not claimed.
3. The 342-series cohort is derived from M3 Monthly Dataset Version 2 (Zenodo DOI `10.5281/zenodo.3898398`). The full cohort contains the reserved outer horizon; use the development-only JSON for internal selection.
4. The outer horizon has already been inspected. Rerunning analysis on included results is an audit/reproduction check, not a new independent confirmation. Do not tune alpha, filtering, or model settings using outer-test outcomes.
5. Numerical reruns can differ across Python/PyTorch/BLAS/hardware versions. Record the runtime used for any fresh run.
6. `experiment_manifest.json` records the design fields needed by the analysis code. It is not a full hardware/runtime log or per-seed training manifest.

## Historical outputs and fixed-baseline comparisons

- `results/outer_test_v1/statistical_analysis/fixed_baseline_effects.csv` contains the two fixed-baseline comparisons (`Naive` and `SeasonalNaive12` against `Real-only`). They are descriptive only and are not included in the current 11-comparison Holm family.
- `scripts/build_fixed_baseline_effects.py` reconstructs this table from the preserved historical `paired_effects.csv` under `results/outer_test_v1/legacy_reference/`. It no longer depends on the current Git `HEAD`.
- `results/outer_test_v1/legacy_reference/` preserves the historical `final_summary.csv` and `paired_effects.csv`. Its `legacy_reference_manifest.json` records the source commit, SHA-256 hashes, file sizes, and historical bootstrap settings.
- The legacy tables used 3,000 bootstrap replicates; the current primary analysis uses 30,000 replicates and the seed recorded in `statistical_analysis/analysis_manifest.json`. Interval endpoints can differ because the replicate count and random-number procedure differ. Point estimates were independently cross-checked.
