#!/usr/bin/env python3
"""Reproduce the Stage-1 statistical audit for ForecastGen v2.1.

Input: final_per_series.csv exported by the outer-test experiment.
Outputs: validated arm summaries, 11 paired tests, per-seed effects, and a
crossed two-way bootstrap sensitivity analysis.

The primary analysis follows the manuscript's original estimand: average MASE
across the 10 predeclared seeds within each series, followed by paired inference
across the 342 selected series. Series-bootstrap intervals are pointwise and
conditional on the fitted seeds. The crossed series-by-seed bootstrap is an
exploratory sensitivity analysis; it does not propagate uncertainty from
refitting the global learner or sampling independent benchmark datasets.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon, t

SEEDS = list(range(101, 111))
ALPHA_GRID = [0.25, 0.5, 1.0, 2.0]
ARMS = [
    "real_only", "synthetic_only",
    "real_plus_fgan_alpha_0.25", "real_plus_mbb_alpha_0.25",
    "real_plus_fgan_alpha_0.5", "real_plus_mbb_alpha_0.5",
    "real_plus_fgan_alpha_1", "real_plus_mbb_alpha_1",
    "real_plus_fgan_alpha_2", "real_plus_mbb_alpha_2",
    "real_plus_fgan_raw_alpha_0.25",
]
COMPARISONS = [
    ("synthetic_only", "real_only", "Synthetic-only - Real-only"),
    ("real_plus_fgan_alpha_0.25", "real_only", "FGAN 0.25 - Real-only"),
    ("real_plus_mbb_alpha_0.25", "real_only", "MBB 0.25 - Real-only"),
    ("real_plus_fgan_alpha_0.5", "real_only", "FGAN 0.50 - Real-only"),
    ("real_plus_mbb_alpha_0.5", "real_only", "MBB 0.50 - Real-only"),
    ("real_plus_fgan_alpha_1", "real_only", "FGAN 1.00 - Real-only"),
    ("real_plus_mbb_alpha_1", "real_only", "MBB 1.00 - Real-only"),
    ("real_plus_fgan_alpha_2", "real_only", "FGAN 2.00 - Real-only"),
    ("real_plus_mbb_alpha_2", "real_only", "MBB 2.00 - Real-only"),
    ("real_plus_fgan_raw_alpha_0.25", "real_only", "Raw FGAN 0.25 - Real-only"),
    ("real_plus_fgan_alpha_0.25", "real_plus_mbb_alpha_0.25", "FGAN 0.25 - MBB 0.25"),
]


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="mergesort")
    out = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[idx]))
        out[idx] = running
    return out


def series_bootstrap_ci(values: np.ndarray, reps: int, rng: np.random.Generator) -> tuple[float, float]:
    boot = np.empty(reps, dtype=float)
    done = 0
    while done < reps:
        batch = min(2000, reps - done)
        indices = rng.integers(0, len(values), size=(batch, len(values)))
        boot[done:done + batch] = values[indices].mean(axis=1)
        done += batch
    return tuple(np.quantile(boot, [0.025, 0.975]).astype(float))


def crossed_bootstrap_ci(matrix: np.ndarray, reps: int, rng: np.random.Generator,
                         batch_size: int = 1000) -> tuple[float, float]:
    """Pigeonhole/crossed bootstrap: independently resample series and seeds.

    The same row and column indices are applied to the paired contrast matrix,
    preserving pairing between the two training arms.
    """
    n_series, n_seeds = matrix.shape
    boot = np.empty(reps, dtype=float)
    done = 0
    while done < reps:
        batch = min(batch_size, reps - done)
        row_idx = rng.integers(0, n_series, size=(batch, n_series))
        seed_idx = rng.integers(0, n_seeds, size=(batch, n_seeds))
        samples = matrix[row_idx[:, :, None], seed_idx[:, None, :]]
        boot[done:done + batch] = samples.mean(axis=(1, 2))
        done += batch
    return tuple(np.quantile(boot, [0.025, 0.975]).astype(float))


def validate_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    required = {"series_id", "arm", "MASE", "sMAPE", "alpha", "seed", "evaluation_role"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    x = df.copy()
    x["series_id"] = x.series_id.astype(str).str.strip()
    x["arm"] = x.arm.astype(str).str.strip()
    x["MASE"] = pd.to_numeric(x.MASE, errors="coerce")
    x["sMAPE"] = pd.to_numeric(x.sMAPE, errors="coerce")
    if x[["series_id", "arm", "seed", "evaluation_role"]].isna().any().any():
        raise ValueError("Missing identifiers or roles.")
    learned = x[x.evaluation_role != "fixed_baseline"].copy()
    fixed = x[x.evaluation_role == "fixed_baseline"].copy()
    learned["seed_num"] = pd.to_numeric(learned.seed, errors="coerce")
    if learned.seed_num.isna().any():
        raise ValueError("Non-numeric seed in learned arms.")
    learned["seed_num"] = learned.seed_num.astype(int)
    if sorted(learned.seed_num.unique().tolist()) != SEEDS:
        raise ValueError("The learned-arm seed set does not match 101--110.")
    if sorted(learned.arm.unique().tolist()) != sorted(ARMS):
        raise ValueError("The set of learned arms does not match the declared design.")
    series = sorted(learned.loc[learned.arm == "real_only", "series_id"].unique().tolist())
    if len(series) != 342:
        raise ValueError(f"Expected 342 unique series, observed {len(series)}.")
    keys = ["series_id", "arm", "seed_num"]
    if learned.duplicated(keys).any():
        raise ValueError("Duplicate (series, arm, seed) rows detected.")
    expected_n = 342 * len(ARMS) * len(SEEDS)
    if len(learned) != expected_n:
        raise ValueError(f"Expected {expected_n} learned rows, observed {len(learned)}.")
    if not np.isfinite(learned[["MASE", "sMAPE"]].to_numpy()).all():
        raise ValueError("Non-finite MASE/sMAPE values in learned arms.")
    if not np.isfinite(fixed[["MASE", "sMAPE"]].to_numpy()).all():
        raise ValueError("Non-finite values in fixed baselines.")
    expected = {(sid, arm, seed) for sid in series for arm in ARMS for seed in SEEDS}
    observed = set(zip(learned.series_id, learned.arm, learned.seed_num))
    if expected != observed:
        raise ValueError(f"Panel incomplete: missing={len(expected-observed)}, extra={len(observed-expected)}.")
    # Explicit alpha consistency checks.
    expected_alpha = {
        "real_only": None, "synthetic_only": None,
        "real_plus_fgan_alpha_0.25": 0.25, "real_plus_mbb_alpha_0.25": 0.25,
        "real_plus_fgan_alpha_0.5": 0.5, "real_plus_mbb_alpha_0.5": 0.5,
        "real_plus_fgan_alpha_1": 1.0, "real_plus_mbb_alpha_1": 1.0,
        "real_plus_fgan_alpha_2": 2.0, "real_plus_mbb_alpha_2": 2.0,
        "real_plus_fgan_raw_alpha_0.25": 0.25,
    }
    for arm, a in expected_alpha.items():
        vals = pd.to_numeric(learned.loc[learned.arm == arm, "alpha"], errors="coerce")
        if a is None and vals.notna().any():
            raise ValueError(f"Unexpected alpha values for {arm}.")
        if a is not None and (vals.isna().any() or not np.allclose(vals, a, atol=1e-12, rtol=0)):
            raise ValueError(f"Alpha mismatch in {arm}.")
    if len(fixed) != 684 or set(fixed.arm.unique()) != {"Naive", "SeasonalNaive12"}:
        raise ValueError("Fixed-baseline panel is inconsistent with the two 342-series references.")
    if fixed.duplicated(["series_id", "arm"]).any():
        raise ValueError("Duplicate fixed-baseline series/arm row.")
    return learned, series, fixed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--series-bootstrap-reps", type=int, default=30000)
    ap.add_argument("--series-bootstrap-seed", type=int, default=20261225)
    ap.add_argument("--crossed-bootstrap-reps", type=int, default=100000)
    ap.add_argument("--crossed-bootstrap-seed", type=int, default=20261226)
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.input)
    learned, series, fixed = validate_data(raw)
    matrices = {
        arm: learned.loc[learned.arm == arm].pivot(index="series_id", columns="seed_num", values="MASE")
        .reindex(index=series, columns=SEEDS).to_numpy()
        for arm in ARMS
    }
    # Recomputed series-level arm summary.
    arm_rows = []
    for arm in ARMS:
        m = matrices[arm]
        series_avg = m.mean(axis=1)
        seed_means = m.mean(axis=0)
        smape = learned.loc[learned.arm == arm, "sMAPE"].mean()
        arm_rows.append({
            "arm": arm, "n_series": len(series), "n_seeds": len(SEEDS),
            "mean_series_average_MASE": series_avg.mean(),
            "median_series_average_MASE": np.median(series_avg),
            "mean_of_seed_mean_MASE": seed_means.mean(),
            "sd_of_seed_mean_MASE": seed_means.std(ddof=1),
            "mean_sMAPE_across_series_and_seeds": smape,
        })
    arm_summary = pd.DataFrame(arm_rows)
    arm_summary.to_csv(outdir / "stage1_arm_summary.csv", index=False)

    # The 11 predeclared tests: ten non-Real-only arms vs Real-only, plus FGAN--MBB at alpha=.25.
    test_rows = []
    contrast_matrices = {}
    series_rng = np.random.default_rng(args.series_bootstrap_seed)
    for a, b, label in COMPARISONS:
        dmat = matrices[a] - matrices[b]
        contrast_matrices[label] = dmat
        d = dmat.mean(axis=1)
        stat, p_raw = wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto")
        ci_low, ci_high = series_bootstrap_ci(d, args.series_bootstrap_reps, series_rng)
        ref_mean = matrices[b].mean()
        test_rows.append({
            "comparison": label, "tested_arm": a, "reference_arm": b,
            "n_series": len(d), "mean_delta_MASE": d.mean(),
            "median_delta_MASE": np.median(d),
            "series_win_rate_negative_delta": (d < 0).mean(),
            "relative_mean_difference_percent": 100 * d.mean() / ref_mean,
            "bootstrap_CI95_low_across_series": ci_low,
            "bootstrap_CI95_high_across_series": ci_high,
            "wilcoxon_statistic": stat, "wilcoxon_p_raw_two_sided": p_raw,
        })
    p_adj = holm_adjust(np.array([r["wilcoxon_p_raw_two_sided"] for r in test_rows]))
    for row, pa in zip(test_rows, p_adj):
        row["wilcoxon_p_holm_11_tests"] = pa
    tests = pd.DataFrame(test_rows)
    tests.to_csv(outdir / "stage1_final_inference.csv", index=False)

    # Per-seed effects for all predeclared comparisons.
    seed_rows = []
    for s_idx, seed in enumerate(SEEDS):
        for a, b, label in COMPARISONS:
            d = matrices[a][:, s_idx] - matrices[b][:, s_idx]
            seed_rows.append({
                "seed": seed, "comparison": label,
                "mean_delta_MASE": d.mean(), "median_delta_MASE": np.median(d),
                "series_win_rate_negative_delta": (d < 0).mean(),
                "n_series_better": int((d < 0).sum()),
                "n_series_worse": int((d > 0).sum()),
            })
    seed_effects = pd.DataFrame(seed_rows)
    seed_effects.to_csv(outdir / "stage1_all_per_seed_effects.csv", index=False)
    selected_labels = {"FGAN 0.25 - Real-only", "MBB 0.25 - Real-only", "FGAN 0.25 - MBB 0.25"}
    selected_seed = seed_effects[seed_effects.comparison.isin(selected_labels)].copy()
    selected_seed.to_csv(outdir / "stage1_selected_seed_effects.csv", index=False)

    # Descriptive seed-level distribution and exploratory t-interval over the ten runs.
    seed_summary_rows = []
    for label in ["FGAN 0.25 - Real-only", "MBB 0.25 - Real-only", "FGAN 0.25 - MBB 0.25"]:
        vals = selected_seed.loc[selected_seed.comparison == label, "mean_delta_MASE"].to_numpy()
        n = len(vals); mean = vals.mean(); sd = vals.std(ddof=1)
        half = t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        seed_summary_rows.append({
            "comparison": label, "n_seeds": n, "mean_seed_level_delta_MASE": mean,
            "sd_across_seed_level_deltas": sd,
            "t_based_95CI_low_exploratory": mean - half,
            "t_based_95CI_high_exploratory": mean + half,
            "favourable_seed_count": int((vals < 0).sum()),
            "unfavourable_seed_count": int((vals > 0).sum()),
            "minimum_seed_delta": vals.min(), "maximum_seed_delta": vals.max(),
        })
    pd.DataFrame(seed_summary_rows).to_csv(outdir / "stage1_seed_level_sensitivity.csv", index=False)

    # Crossed two-way bootstrap: resample series and seed axes independently.
    rng = np.random.default_rng(args.crossed_bootstrap_seed)
    two_way_rows = []
    for label in ["FGAN 0.25 - Real-only", "MBB 0.25 - Real-only", "FGAN 0.25 - MBB 0.25"]:
        ci_low, ci_high = crossed_bootstrap_ci(
            contrast_matrices[label], args.crossed_bootstrap_reps, rng
        )
        two_way_rows.append({
            "comparison": label,
            "observed_mean_delta_MASE": contrast_matrices[label].mean(),
            "crossed_bootstrap_CI95_low": ci_low,
            "crossed_bootstrap_CI95_high": ci_high,
            "bootstrap_reps": args.crossed_bootstrap_reps,
            "bootstrap_seed": args.crossed_bootstrap_seed,
            "resampling_scheme": "independent resampling of 342 series and 10 seed indices; paired arm contrasts preserved",
        })
    two_way = pd.DataFrame(two_way_rows)
    two_way.to_csv(outdir / "stage1_crossed_bootstrap.csv", index=False)

    # Fixed baseline descriptive summary.
    baseline_summary = fixed.groupby("arm").agg(
        n_series=("series_id", "nunique"), mean_MASE=("MASE", "mean"),
        median_MASE=("MASE", "median"), mean_sMAPE=("sMAPE", "mean")
    ).reset_index()
    baseline_summary.to_csv(outdir / "stage1_fixed_baseline_summary.csv", index=False)

    # Main validation metadata.
    report = {
        "source_file": Path(args.input).name,
        "total_rows": int(len(raw)), "learned_rows": int(len(learned)),
        "fixed_baseline_rows": int(len(fixed)), "n_series": len(series),
        "seeds": SEEDS, "n_learned_arms": len(ARMS),
        "n_predeclared_comparisons": len(COMPARISONS),
        "panel_complete": True, "duplicate_series_arm_seed_rows": 0,
        "missing_panel_cells": 0, "nonfinite_learned_MASE_or_sMAPE": 0,
        "selected_alpha": 0.25, "primary_metric": "seasonal MASE",
        "primary_estimand": "mean paired difference across the 342 selected series after averaging each series' MASE across 10 predeclared fitted seeds",
        "primary_inference_scope": "conditional on the fitted seed set and selected M3 Monthly cohort; no independent-dataset or full global-model refitting uncertainty",
        "series_bootstrap_reps": args.series_bootstrap_reps,
        "series_bootstrap_seed": args.series_bootstrap_seed,
        "series_bootstrap_rng_usage": "one seeded NumPy generator used sequentially across the 11 comparisons to reproduce the original analysis script",
        "series_bootstrap_ci": "pointwise 95% percentile CI for the paired mean difference; not multiplicity-adjusted",
        "wilcoxon": "two-sided Wilcoxon signed-rank, zero_method=wilcox, method=auto",
        "holm": "Holm correction across all 11 predeclared p-values",
        "crossed_bootstrap_reps": args.crossed_bootstrap_reps,
        "crossed_bootstrap_seed": args.crossed_bootstrap_seed,
        "crossed_bootstrap_ci": "exploratory 95% percentile interval after independent resampling of series and seed axes; preserves paired contrasts",
        "python_version": __import__("sys").version.split()[0],
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__,
    }
    (outdir / "stage1_validation_manifest.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("STAGE 1 AUDIT PASS")
    print(f"Rows={len(raw)}; series={len(series)}; seeds={len(SEEDS)}; learned arms={len(ARMS)}; tests={len(COMPARISONS)}")
    print(tests[["comparison", "mean_delta_MASE", "bootstrap_CI95_low_across_series",
                 "bootstrap_CI95_high_across_series", "wilcoxon_p_raw_two_sided",
                 "wilcoxon_p_holm_11_tests"]].to_string(index=False))
    print("Crossed bootstrap:")
    print(two_way.to_string(index=False))

if __name__ == "__main__":
    main()
