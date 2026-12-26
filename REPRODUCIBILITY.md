# Reproducibility and Data Note

## Canonical Analysis Outputs

- `results/outer_test_v1/final_per_series.csv`: Canonical 342-series × 10-seed outer-test results, including fixed baselines.
- `results/outer_test_v1/statistical_analysis/`: Statistical results generated from the canonical CSV using `scripts/analyze_final.py` and the accompanying experiment manifest.
- `results/validation_internal/`: Cohort-level alpha-selection evidence and the selected-alpha artifact.
- `supplementary/phase3_statistical_benchmarks/`: Contextual ETS, Theta, and Fourier OLS benchmark outputs and scripts.
- `supplementary/quality_diagnostics/`: Phase 2 quality, diversity, and duplicate-diagnostic arrays and metadata.
- `supplementary/outer_test_run_artifacts/`: Retained outer-stage FGAN generator checkpoints, per-seed configuration manifests, and associated FGAN diagnostics for seeds 101–110.

## Reproduction Limits

1. **Generator and forecaster checkpoints:** Outer-stage FGAN generator checkpoints for all ten seeds (101–110) are included under `supplementary/outer_test_run_artifacts/`, together with per-seed manifests and generator diagnostics. However, the final trained global ResidualMLP forecaster weights are not included. Therefore, the release does not contain the complete set of final trained weights required to reconstruct the entire forecasting pipeline solely from model checkpoints. Aggregate per-series and per-seed predictions, together with their statistical analysis, are included.

2. **Candidate-pool reconstruction:** The quality and duplicate-diagnostic candidate-pool arrays were reconstructed from saved checkpoints and seeds because the original raw candidate arrays were not archived. Recorded candidate, retained, and matched counts were checked; however, bytewise identity with the original unarchived arrays is not claimed.

3. **Dataset scope:** The 342-series cohort is derived from M3 Monthly Dataset Version 2 (Zenodo DOI: `10.5281/zenodo.3898398`). The full processed cohort contains the reserved outer horizon. The development-only JSON should be used for internal model selection and development procedures.

4. **Outer-test reuse:** The official outer horizon has already been evaluated and inspected. Re-running the analysis on the included results is an audit and reproducibility check, not a new independent confirmation. Alpha, filtering procedures, and model settings must not be tuned using the outer-test outcomes.

5. **Numerical variability:** Numerical reruns may differ across Python, PyTorch, BLAS, and hardware environments. The runtime environment should be documented for any fresh execution.

6. **Experiment manifests and runtime records:** `results/outer_test_v1/experiment_manifest.json` records the design fields required by the analysis code. Per-seed files named `final_seed_manifest.json`, located under `supplementary/outer_test_run_artifacts/seed_101/` through `seed_110/`, record selected training configuration fields for the corresponding seeds. These manifests do not constitute complete hardware/runtime logs or comprehensive per-seed training traces.

## Historical Outputs and Fixed-Baseline Comparisons

- `results/outer_test_v1/statistical_analysis/fixed_baseline_effects.csv` contains the two fixed-baseline comparisons (`Naive` and `SeasonalNaive12` against `Real-only`). These comparisons are descriptive only and are not included in the current 11-comparison Holm correction family.

- `scripts/build_fixed_baseline_effects.py` reconstructs this table from the preserved historical `paired_effects.csv` under `results/outer_test_v1/legacy_reference/`. It no longer depends on the current Git `HEAD`.

- `results/outer_test_v1/legacy_reference/` preserves the historical `final_summary.csv` and `paired_effects.csv`. Its `legacy_reference_manifest.json` records the source commit, SHA-256 hashes, file sizes, and historical bootstrap settings.

- The legacy tables used 3,000 bootstrap replicates, whereas the current primary analysis uses 30,000 replicates and the seed recorded in `results/outer_test_v1/statistical_analysis/analysis_manifest.json`. Confidence-interval endpoints may differ because the replicate counts and random-number procedures differ. Point estimates were independently cross-checked.
