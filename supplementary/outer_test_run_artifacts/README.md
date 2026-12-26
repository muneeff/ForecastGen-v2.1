# Outer-test run artifacts - scope note

This folder preserves the per-seed FGAN generator checkpoints, seed manifests, and FGAN diagnostics for outer seeds 101-110 that were present in the pre-cleanup project. These are generator-side artifacts only. They are **not** the trained global ResidualMLP forecaster checkpoints, and their presence does not make the complete forecasting pipeline reproducible from model weights alone. The canonical per-series outcomes remain in `../../results/outer_test_v1/final_per_series.csv`.
