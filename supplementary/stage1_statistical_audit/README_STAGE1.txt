ForecastGen Stage 1 audit package

1) The manuscript revised for statistical interpretation is in 01_Manuscript/.
2) The Arabic statistical audit and manuscript changelog are in 02_Reports/ and 01_Manuscript/.
3) The original per-series test output used as input is included in 03_Analysis/final_per_series.csv.
4) stage1_audit_reproduce.py regenerates the Stage-1 CSV and JSON outputs.

Reproduce with Python, NumPy, Pandas and SciPy:
python stage1_audit_reproduce.py --input final_per_series.csv --outdir outputs

The crossed bootstrap is exploratory and does not retrain the global model. The audit reanalyzes saved forecast errors; it does not rerun FGAN/ResidualMLP training.
