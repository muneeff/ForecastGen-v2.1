# Software tests — ForecastGen v2.1

Verified during clean-package preparation on 2026-12-26:

- `python -m py_compile src/forecastgen/*.py scripts/*.py`: passed.
- `python -m pytest -q tests`: **14 passed**.
- `python scripts/smoke_test.py data/processed/m3_monthly_short_development.json`: **SMOKE TEST PASS**.
- `python scripts/analyze_final.py --input results/outer_test_v1/final_per_series.csv --out results/outer_test_v1/statistical_analysis --manifest results/outer_test_v1/experiment_manifest.json --bootstrap-reps 30000 --seed 20261225`: **OUTER-TEST ANALYSIS PASS** for 342 series, 10 seeds, 11 learned arms, and 11 predeclared comparisons.

These tests verify the packaged code and recorded results; they do not create a new independent test set. The official M3 outer horizon has already been inspected.

## Historical fixed-baseline reproduction

- `py -3 scripts/build_fixed_baseline_effects.py`: **FIXED BASELINE EFFECTS: PASS 2/2**. The two historical fixed-baseline values were reproduced within `1e-12` using the archived reference table, without reading the current Git `HEAD`.
- The resulting fixed-baseline comparisons are descriptive only and remain excluded from the 11-comparison Holm inferential family.
