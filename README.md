# ForecastGen v2.1 — Short Monthly Time-Series Forecasting

This repository contains the ForecastGen v2.1 implementation, the frozen experimental protocol, the processed M3 Monthly cohort, aggregate validation and outer-test results, supplementary statistical benchmarks, and reproducibility and audit records.

> **Study status:** The predeclared 18-month outer horizon has already been evaluated and inspected. Re-running analyses on the included data is a reproducibility check, not a new independent confirmation. The outer-test results must not be used to tune the method, select hyperparameters, or change the synthetic-to-real ratio.

## Main Study Design

- **Dataset:** M3 Monthly Dataset, Version 2; 1,428 source series.
- **Selected cohort:** 342 short monthly series with 48–61 development observations after reserving the official 18-month outer horizon.
- **Forecasting task:** 12-month input context and 18-month forecast horizon; complete window length of 30 observations.
- **Forecaster:** One global ResidualMLP (12 → 64 → 64 → 18), held fixed across the learned training arms.
- **Primary metric:** Seasonal Mean Absolute Scaled Error (MASE), seasonal period 12.
- **Secondary metric:** Symmetric Mean Absolute Percentage Error (sMAPE).
- **Internal selection:** The synthetic-to-real ratio was selected as alpha = 0.25 using internal temporal validation only.
- **Outer evaluation:** Ten model-training seeds (101–110).
- **Comparator:** Moving Block Bootstrap (MBB), using matched candidate-pool sizes and the same quality-screening procedure as FGAN.

## Principal Outer-Test Results

Lower MASE indicates better forecasting performance. The reported values first average each series' MASE across the ten training seeds and then summarize the 342 series.

| Training arm | Mean series-average MASE |
|---|---:|
| Real-only | 0.760431 |
| Real + FGAN, alpha = 0.25 | 0.753044 |
| Real + MBB, alpha = 0.25 | 0.752290 |
| Real + FGAN, alpha = 0.50 | 0.754166 |
| Synthetic-only | 0.821221 |

At alpha = 0.25, both filtered FGAN and matched MBB augmentation achieved lower MASE than Real-only after Holm correction.

However, the direct FGAN-versus-MBB comparison did not show a statistically significant difference (mean FGAN minus MBB = +0.000754; Holm-adjusted p = 1.000). This result does not establish FGAN superiority over MBB, nor does it establish statistical equivalence.

At alpha = 0.50, both FGAN and MBB also retained corrected evidence of improvement relative to Real-only. Larger synthetic-to-real ratios did not show the same consistent evidence of improvement.

Synthetic-only training performed worse than Real-only, indicating that the generated windows should not be interpreted as a replacement for real training data in this experiment.

Full outer-test results, inferential comparisons, seed-level summaries, and confidence intervals are documented in:

- `OUTER_TEST_RESULTS.md`
- `results/outer_test_v1/statistical_analysis/`

## Repository Structure

The principal project components are organized as follows:

- `src/forecastgen/`: Model, data-processing, augmentation, and forecasting implementation.
- `scripts/`: Cohort construction, internal selection, final evaluation, statistical analysis, and diagnostic entry points.
- `data/processed/`: Derived M3 cohort data and the development-only dataset.
- `results/validation_internal/`: Selected-alpha artifact and internal-validation evidence.
- `results/outer_test_v1/`: Canonical outer-test results, experiment manifests, per-series outputs, and statistical analysis tables.
- `supplementary/`: Supplementary statistical benchmarks, quality diagnostics, and retained experiment artifacts.
- `reports/`: Audit reports, build-status documentation, and reproducibility records.
- `PROTOCOL_v2.1.md`: Frozen experimental protocol.
- `OUTER_TEST_RESULTS.md`: Detailed outer-test results and statistical interpretation.
- `REPRODUCIBILITY.md`: Reproducibility scope, retained artifacts, and known limitations.
- `TESTING.md`: Software testing and analysis verification records.
- `DATA_LICENSE.md`: Attribution and licensing information for the derived dataset.
- `MANIFEST_SHA256.json`: File-integrity manifest.

The public repository does not include the manuscript or its LaTeX source files while the work is under journal consideration.

## Installation and Software Testing

The project requires Python 3.10 or later.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the software checks:

```bash
python -m py_compile src/forecastgen/*.py scripts/*.py
python -m pytest -q tests
python scripts/smoke_test.py data/processed/m3_monthly_short_development.json
```

The recorded software verification on 2026-12-26 reported:

- Python compilation: passed.
- Unit tests: 14 passed.
- Smoke test: passed.
- Recorded outer-test statistical analysis: passed for 342 series, ten seeds, eleven learned arms, and eleven predeclared comparisons.

These checks verify the packaged implementation and the recorded analysis workflow. They do not constitute a new independent forecasting experiment or an independent confirmation of the reported results.

See `TESTING.md` for the recorded testing details.

## Reproducing the Recorded Statistical Analysis

The statistical analysis can be regenerated from the archived per-series outer-test results using:

```bash
python scripts/analyze_final.py \
  --input results/outer_test_v1/final_per_series.csv \
  --out results/outer_test_v1/statistical_analysis_reproduction \
  --manifest results/outer_test_v1/experiment_manifest.json \
  --bootstrap-reps 30000 \
  --seed 20261225
```

This command regenerates the statistical summaries and inferential analysis from the recorded outer-test results.

The `run_final.py` entry point can rerun the original outer evaluation using the already-inspected M3 outer horizon. Such a run is not a fresh independent test and must not be described as independent confirmation.

Before running computationally expensive training or evaluation jobs, consult:

- `PROTOCOL_v2.1.md`
- `REPRODUCIBILITY.md`
- `OUTER_TEST_RESULTS.md`

The outer-test horizon has already been inspected. Any subsequent experimentation using it should be clearly identified as exploratory or supplementary rather than independent confirmation.

## Data Source and Attribution

The study uses the M3 Monthly Dataset, Version 2:

Godahewa, R., Bergmeir, C., & Webb, G. (2020). *M3 Monthly Dataset (Version 2).* Zenodo.

https://doi.org/10.5281/zenodo.3898398

The processed cohort is derived from this publicly available dataset and retains the applicable CC BY 4.0 attribution requirements.

Further attribution and licensing information is provided in `DATA_LICENSE.md`.

**Important distinction:** The full processed cohort contains the reserved outer-horizon observations. The development-only file, `m3_monthly_short_development.json`, should be used for internal model selection and development procedures. The reserved outer horizon must not be used for further tuning or selection.

## Software License and Public Repository Notice

No software license has been added to this repository because the author has not yet selected one.

Making a GitHub repository public does not, by itself, grant users permission to reuse, modify, or redistribute its software.

The licensing status of the project code is separate from the licensing and attribution requirements of the derived M3 dataset. Refer to `DATA_LICENSE.md` for information about the dataset.

## Reproducibility Scope and Limitations

The repository provides the implementation, experimental protocol, processed cohort, recorded results, analysis scripts, and selected experiment artifacts needed to inspect the study and regenerate its reported statistical summaries.

Nevertheless, some limitations should be considered when interpreting the available reproducibility materials:

1. **Dataset scope:** The evaluation is conditional on the selected 342-series M3 Monthly cohort. Generalization to other datasets and forecasting domains has not been established.

2. **Forecaster scope:** The study uses one fixed global ResidualMLP architecture. The findings should not be generalized automatically to other forecasting architectures.

3. **Training-seed uncertainty:** The ten training seeds provide evidence about variability across the fitted runs, but the primary paired series-level inference does not fully quantify all sources of training-seed uncertainty.

4. **Generator checkpoints:** Outer-stage FGAN generator checkpoints for seeds 101–110 are retained under `supplementary/outer_test_run_artifacts/`.

5. **Forecaster weights:** Final ResidualMLP forecaster weights are not included in the public release.

6. **Candidate-pool reconstruction:** Raw candidate arrays from the original run were not archived. Diagnostic pool arrays were reconstructed; therefore, bytewise identity with every original intermediate artifact is not claimed.

7. **Quality screening:** The training-only nearest-neighbour screening procedure is a heuristic for identifying candidate windows relative to the observed training-window descriptor distribution. It is not a formal validity guarantee, a privacy mechanism, or a privacy guarantee.

8. **Independent confirmation:** The official M3 outer horizon has already been evaluated and inspected. Re-running the analysis or evaluation on the same horizon cannot provide an independent confirmation of the findings.

For further details, consult `REPRODUCIBILITY.md` and `reports/FINAL_AUDIT_AR.md`.

## Historical Tables and Fixed-Baseline Comparisons

The current primary inferential analysis contains eleven predeclared comparisons among the learned training arms.

The `Naive` and `SeasonalNaive12` fixed-baseline comparisons are reported separately in:

`results/outer_test_v1/statistical_analysis/fixed_baseline_effects.csv`

These fixed-baseline comparisons are descriptive and are excluded from the eleven-comparison Holm correction family.

Historical tables retained under:

`results/outer_test_v1/legacy_reference/`

were recovered from source commit:

`3accdf714c150a02968de7ffb2bd1acefdd7ef8f`

They are accompanied by `legacy_reference_manifest.json`, which records their hashes and file sizes.

These historical tables are preserved for traceability and reference purposes. They are not replacements for the current canonical analysis outputs.

The historical tables used 3,000 bootstrap replicates, whereas the current primary analysis uses 30,000 replicates and the random-number seed recorded in `analysis_manifest.json`.

Consequently, confidence-interval endpoints may differ between the historical and current tables. Point estimates were independently cross-checked, but historical confidence intervals should not be presented as if they were generated by the current analysis.

## Integrity and Audit Records

The repository includes `MANIFEST_SHA256.json` to support file-integrity verification.

The manifest can be used to check whether the files covered by it match their recorded SHA-256 hashes. This verifies file integrity relative to the manifest; it does not independently establish the scientific validity of the methods, results, or conclusions.

For the experimental design, recorded results, testing evidence, and known reproducibility limitations, consult the protocol, results, testing, and audit documents listed above.
