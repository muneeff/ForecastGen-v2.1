# ForecastGen v2.1 — Short monthly time-series forecasting

This repository contains one canonical manuscript, the ForecastGen v2.1 implementation, the frozen protocol, the processed M3 Monthly cohort, aggregate validation and outer-test results, supplementary statistical benchmarks, and audit records.

> **Study status:** the predeclared 18-month outer horizon has already been evaluated and inspected. Re-running analyses on the included data is a reproducibility check, not a new independent confirmation. Do not tune the method or alpha using these outer-test outcomes.

## Main study design

- Dataset: M3 Monthly Dataset Version 2; 1,428 source series.
- Cohort: 342 short series; 48–61 development observations after reserving the official 18-month horizon.
- Forecast task: 12-month input context and 18-month forecast horizon; window length 30.
- Forecaster: one global ResidualMLP (12 → 64 → 64 → 18), held fixed across the learned arms.
- Primary metric: seasonal MASE (period 12); secondary metric: sMAPE.
- Internal selection: alpha = 0.25 using internal temporal validation only.
- Outer evaluation: ten seeds (101–110).

## Principal outer-test results

Lower MASE is better. These values average each series over the ten seeds, then summarize the 342 series.

| Training arm | Mean series-average MASE |
|---|---:|
| Real-only | 0.760431 |
| Real + FGAN, alpha 0.25 | 0.753044 |
| Real + MBB, alpha 0.25 | 0.752290 |
| Real + FGAN, alpha 0.50 | 0.754166 |
| Synthetic-only | 0.821221 |

At alpha 0.25, FGAN and matched MBB each had lower MASE than Real-only after Holm correction. The direct FGAN–MBB contrast was not significant (mean FGAN minus MBB = +0.000754; adjusted p = 1.000). This does not establish FGAN superiority or equivalence. Alpha 0.50 also retained corrected evidence of improvement for both methods.

Full results are in `OUTER_TEST_RESULTS.md` and `results/outer_test_v1/statistical_analysis/`.

## Canonical file map

- `manuscript/main.tex`: the **only** canonical LaTeX manuscript.
- `manuscript/references.bib`: the **only** canonical bibliography.
- `manuscript/figures/`: the seven figures referenced by the paper.
- `src/forecastgen/`: current model/data/augmentation/predictor code.
- `scripts/`: cohort, selection, final-evaluation, and analysis entry points.
- `data/processed/`: attributed derived cohort and development-only dataset.
- `results/validation_internal/`: current selected-alpha artifact and internal-validation evidence.
- `results/outer_test_v1/`: canonical outer-test CSV, design manifest, and regenerated analysis tables.
- `supplementary/`: Phase 3 statistical benchmarks and Phase 2 quality/duplicate diagnostics.
- `reports/`: final Stage 5 audits and the explicit build-status note.

## Install and test

Use Python 3.10 or later.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m py_compile src/forecastgen/*.py scripts/*.py
python -m pytest -q tests
python scripts/smoke_test.py data/processed/m3_monthly_short_development.json
```

## Reproduce the recorded statistical analysis

```bash
python scripts/analyze_final.py --input results/outer_test_v1/final_per_series.csv --out results/outer_test_v1/statistical_analysis_reproduction --manifest results/outer_test_v1/experiment_manifest.json --bootstrap-reps 30000 --seed 20261225
```

The `run_final.py` entry point reruns the original outer evaluation on the already-inspected M3 horizon. It is not a fresh test and must not be reported as independent confirmation. See `PROTOCOL_v2.1.md` and `REPRODUCIBILITY.md` before running expensive training jobs.

## LaTeX manuscript

Open `manuscript/main.tex`. The local manuscript folder contains the Wiley class/bibliography files plus locally supplied `lettersp.sty`, `images/openaccess`, and `Wiley_logo.eps` support assets. These Wiley template files and assets are excluded from Git commits pending confirmation of distribution permissions. The PDF build has **not yet been rerun** after the local support files were added; see `reports/BUILD_STATUS.md`.

## Data source and attribution

The derived cohort is based on Godahewa, R., Bergmeir, C., & Webb, G. (2020), *M3 Monthly Dataset* (Version 2), Zenodo, https://doi.org/10.5281/zenodo.3898398. The included processed data are derived from this public dataset and retain its CC BY 4.0 attribution; see `DATA_LICENSE.md`. The full cohort JSON contains the reserved outer horizon; use `m3_monthly_short_development.json` for internal selection.

## Software license and public-repository note

No software license has been added because the author has not selected one. Making a GitHub repository public does not, by itself, grant others permission to reuse or redistribute the project code. Select a license deliberately before inviting reuse. The derived M3 data attribution is separate from the software license.

## Limitations

The analysis is conditional on the selected 342-series M3 Monthly cohort, the one fixed global ResidualMLP, and the ten fitted seeds. The paired series-level tests do not fully quantify training-seed uncertainty or generalization to independent datasets. The training-only nearest-neighbour screen is a heuristic, not a privacy guarantee. Outer-stage FGAN generator checkpoints for seeds 101-110 are retained under `supplementary/outer_test_run_artifacts/`, but final ResidualMLP forecaster weights are not included; raw candidate arrays from the original run were not archived and the diagnostic pool arrays were reconstructed, so bytewise identity is not claimed. See `REPRODUCIBILITY.md` and `reports/FINAL_AUDIT_AR.md`.

## Historical tables and fixed-baseline contrasts

The current primary inferential analysis contains 11 predeclared comparisons among the learned arms. The `Naive` and `SeasonalNaive12` fixed-baseline comparisons are reported separately in `results/outer_test_v1/statistical_analysis/fixed_baseline_effects.csv`; they are descriptive only and are excluded from the 11-comparison Holm family.

The historical tables preserved under `results/outer_test_v1/legacy_reference/` were recovered from source commit `3accdf714c150a02968de7ffb2bd1acefdd7ef8f` and are accompanied by `legacy_reference_manifest.json`, which records their hashes and sizes. They are retained as historical references, not as replacements for the current canonical analysis outputs.

The historical tables used 3,000 bootstrap replicates. The current primary analysis uses 30,000 replicates and the random-number seed recorded in `analysis_manifest.json`. Confidence-interval endpoints may consequently differ. Point estimates were independently cross-checked; the historical intervals should not be presented as if they were generated by the current analysis.
