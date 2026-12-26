#!/usr/bin/env python3
"""Aggregate and validate Phase 3 statistical-forecasting benchmark chunks.

Expected chunks (1-based series positions): 1-100, 101-200, 201-300, 301-342.
Run from the ForecastGen project root after phase3_forecast_baselines_reproduce.py.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

CHUNKS = [(1, 100), (101, 200), (201, 300), (301, 342)]
MODELS = {"Naive", "SeasonalNaive12", "ETS_AICc", "Theta", "Fourier_OLS_K2"}


def read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/processed/m3_monthly_short_cohort.json")
    ap.add_argument("--chunks", default="results/statistical_baselines_phase3")
    ap.add_argument("--out", default="results/statistical_baselines_phase3")
    args = ap.parse_args()

    cohort = json.loads(Path(args.cohort).read_text(encoding="utf-8"))
    expected_ids = [str(x["series_id"]) for x in cohort["series"]]
    if len(expected_ids) != 342 or len(set(expected_ids)) != 342:
        raise ValueError(f"Expected 342 unique cohort series; found {len(expected_ids)}")

    chunk_dir, out_dir = Path(args.chunks), Path(args.out)
    frames, specs, failures = [], [], []
    for start, end in CHUNKS:
        stem = f"{start:03d}_{end:03d}"
        result_path = chunk_dir / f"statistical_baselines_{stem}.csv"
        spec_path = chunk_dir / f"ets_selected_specs_{stem}.csv"
        fail_path = chunk_dir / f"statistical_baseline_failures_{stem}.csv"
        frame = pd.read_csv(result_path)
        spec = pd.read_csv(spec_path)
        fail = read_optional_csv(fail_path)
        if not fail.empty:
            failures.append(fail)
        frames.append(frame)
        specs.append(spec)

    if failures:
        bad = pd.concat(failures, ignore_index=True)
        bad.to_csv(out_dir / "statistical_baseline_failures_all.csv", index=False)
        raise RuntimeError(f"Cannot aggregate: {len(bad)} baseline failures. See statistical_baseline_failures_all.csv")

    result = pd.concat(frames, ignore_index=True)
    selected = pd.concat(specs, ignore_index=True)
    if result.duplicated(["series_id", "model"]).any():
        raise ValueError("Duplicate series/model forecast rows found")
    if selected["series_id"].astype(str).duplicated().any():
        raise ValueError("Duplicate ETS selected-spec rows found")

    ids = result["series_id"].astype(str).drop_duplicates().tolist()
    if set(ids) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(ids))
        extra = sorted(set(ids) - set(expected_ids))
        raise ValueError(f"Series coverage mismatch. Missing={missing[:10]}, extra={extra[:10]}")
    counts = result.groupby("model")["series_id"].nunique().to_dict()
    if set(counts) != MODELS or any(counts.get(m) != 342 for m in MODELS):
        raise ValueError(f"Expected exactly 342 forecasts per model for {sorted(MODELS)}; got {counts}")
    if len(result) != 342 * len(MODELS):
        raise ValueError(f"Expected {342 * len(MODELS)} forecast rows; got {len(result)}")

    if len(selected) != 342 or not selected.get("selected_converged", pd.Series(dtype=bool)).astype(bool).all():
        raise ValueError("ETS selected-spec table must contain 342 converged selected fits")
    if selected.get("fallback_nonconverged", pd.Series(dtype=bool)).astype(bool).any():
        raise ValueError("A non-converged ETS fallback was recorded")

    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "statistical_baselines_all_342.csv", index=False)
    selected.to_csv(out_dir / "ets_selected_specs_all_342.csv", index=False)
    print("PHASE 3 BASELINE AGGREGATION PASS")
    print(f"Series: {len(ids)} | Forecast rows: {len(result)} | Models: {len(counts)}")
    print(f"ETS converged: {len(selected)}/342 | Failures: 0")
    print(f"Output: {out_dir / 'statistical_baselines_all_342.csv'}")


if __name__ == "__main__":
    main()
