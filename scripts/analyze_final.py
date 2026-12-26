from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def _alpha_label(value: float) -> str:
    return f"{float(value):g}"


def _close(a: float, b: float) -> bool:
    return bool(np.isclose(float(a), float(b), rtol=0.0, atol=1e-10))


def _holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down family-wise error correction."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("P-values must be a finite one-dimensional array in [0, 1].")
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p, kind="mergesort")
    adjusted = np.empty(n, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (n - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def _paired_bootstrap_ci(
    deltas: np.ndarray,
    rng: np.random.Generator,
    bootstrap_reps: int,
    batch_size: int = 2000,
) -> tuple[float, float]:
    """Percentile CI by resampling series after averaging each series over seeds."""
    values = np.asarray(deltas, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Bootstrap input must contain at least two finite paired series differences.")
    boot_means = np.empty(bootstrap_reps, dtype=float)
    completed = 0
    while completed < bootstrap_reps:
        size = min(batch_size, bootstrap_reps - completed)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        boot_means[completed : completed + size] = values[indices].mean(axis=1)
        completed += size
    low, high = np.quantile(boot_means, [0.025, 0.975])
    return float(low), float(high)


def _wilcoxon_pvalue(deltas: np.ndarray) -> float:
    values = np.asarray(deltas, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Wilcoxon input contains non-finite values.")
    # scipy's signed-rank test cannot calculate a statistic when every difference is zero.
    if np.all(values == 0.0):
        return 1.0
    return float(
        wilcoxon(
            values,
            zero_method="wilcox",
            alternative="two-sided",
            method="auto",
        ).pvalue
    )


def _expected_design(manifest: dict[str, Any]) -> tuple[list[int], list[float], float, list[str], dict[str, float | None]]:
    required = {
        "seeds",
        "n_series",
        "selected_alpha_from_internal_validation",
        "outer_test_secondary_positive_alpha_grid",
    }
    missing = required - set(manifest)
    if missing:
        raise ValueError(f"Experiment manifest is missing required fields: {sorted(missing)}")

    seeds = [int(s) for s in manifest["seeds"]]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Manifest seeds must be non-empty and unique.")

    n_series = int(manifest["n_series"])
    if n_series < 2:
        raise ValueError("Manifest n_series must be at least 2.")

    selected_alpha = float(manifest["selected_alpha_from_internal_validation"])
    positive_alphas = sorted({float(a) for a in manifest["outer_test_secondary_positive_alpha_grid"] if float(a) > 0})
    if not positive_alphas:
        raise ValueError("Manifest contains no positive predeclared alpha values.")
    if selected_alpha > 0 and not any(_close(selected_alpha, a) for a in positive_alphas):
        raise ValueError("Selected alpha is absent from the positive outer-test alpha grid.")

    arm_alpha: dict[str, float | None] = {
        "real_only": None,
        "synthetic_only": None,
    }
    if selected_alpha > 0:
        arm_alpha[f"real_plus_fgan_alpha_{_alpha_label(selected_alpha)}"] = selected_alpha
        arm_alpha[f"real_plus_mbb_alpha_{_alpha_label(selected_alpha)}"] = selected_alpha

    for alpha in positive_alphas:
        if selected_alpha > 0 and _close(alpha, selected_alpha):
            continue
        arm_alpha[f"real_plus_fgan_alpha_{_alpha_label(alpha)}"] = alpha
        arm_alpha[f"real_plus_mbb_alpha_{_alpha_label(alpha)}"] = alpha

    raw_alpha = selected_alpha if selected_alpha > 0 else positive_alphas[0]
    arm_alpha[f"real_plus_fgan_raw_alpha_{_alpha_label(raw_alpha)}"] = raw_alpha

    expected_arms = list(arm_alpha)
    if len(expected_arms) != 11:
        raise ValueError(
            "This analysis plan expects exactly 11 learned arms; "
            f"the manifest implies {len(expected_arms)}. Check the predeclared alpha grid."
        )
    return seeds, positive_alphas, selected_alpha, expected_arms, arm_alpha


def _validate_and_prepare(
    frame: pd.DataFrame,
    manifest: dict[str, Any],
    expected_seeds: list[int],
    expected_arms: list[str],
    arm_alpha: dict[str, float | None],
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    required_columns = {"series_id", "MASE", "sMAPE", "arm", "alpha", "seed"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(f"final_per_series.csv is missing columns: {sorted(missing_columns)}")

    data = frame.copy()
    data["series_id"] = data["series_id"].astype(str).str.strip()
    if data["series_id"].eq("").any() or data["series_id"].str.lower().eq("nan").any():
        raise ValueError("series_id contains blank or missing identifiers.")
    data["arm"] = data["arm"].astype(str).str.strip()
    data["MASE"] = pd.to_numeric(data["MASE"], errors="coerce")
    data["sMAPE"] = pd.to_numeric(data["sMAPE"], errors="coerce")
    seed_text = data["seed"].astype(str).str.strip()
    if seed_text.isin(["", "nan", "None"]).any():
        raise ValueError("seed contains blank or missing values.")
    invalid_seed_labels = sorted(set(seed_text) - {"baseline"} - {str(s) for s in expected_seeds})
    if invalid_seed_labels:
        raise ValueError(f"Unexpected seed labels: {invalid_seed_labels}")

    data["seed_num"] = pd.to_numeric(data["seed"], errors="coerce")

    # Fixed naïve baselines use seed='baseline' and are reported descriptively only.
    fixed_baselines = data[seed_text == "baseline"].copy()
    learned = data[seed_text != "baseline"].copy()
    learned["seed_num"] = learned["seed_num"].astype(int)

    unexpected_arms = sorted(set(learned["arm"]) - set(expected_arms))
    missing_arms = sorted(set(expected_arms) - set(learned["arm"]))
    if unexpected_arms or missing_arms:
        raise ValueError(
            f"Learned-arm mismatch. Missing={missing_arms}; unexpected={unexpected_arms}."
        )

    observed_seeds = sorted(learned["seed_num"].unique().tolist())
    if observed_seeds != sorted(expected_seeds):
        raise ValueError(
            f"Seed mismatch. Expected {sorted(expected_seeds)}, observed {observed_seeds}."
        )

    expected_n_series = int(manifest["n_series"])
    real_series = sorted(learned.loc[learned["arm"] == "real_only", "series_id"].unique().tolist())
    if len(real_series) != expected_n_series:
        raise ValueError(
            f"Real-only has {len(real_series)} unique series; manifest expects {expected_n_series}."
        )

    # Verify one row for every seed × arm × series cell and no duplicates.
    key_columns = ["seed_num", "arm", "series_id"]
    duplicates = learned.duplicated(key_columns, keep=False)
    if duplicates.any():
        examples = learned.loc[duplicates, key_columns].head(10).to_dict("records")
        raise ValueError(f"Duplicate seed/arm/series rows found. Examples: {examples}")

    expected_keys = {
        (seed, arm, series_id)
        for seed in expected_seeds
        for arm in expected_arms
        for series_id in real_series
    }
    observed_keys = set(zip(learned["seed_num"], learned["arm"], learned["series_id"]))
    missing_keys = expected_keys - observed_keys
    extra_keys = observed_keys - expected_keys
    if missing_keys or extra_keys:
        raise ValueError(
            "Incomplete or inconsistent panel. "
            f"Missing cells={len(missing_keys)}, extra cells={len(extra_keys)}; "
            f"missing examples={list(missing_keys)[:5]}, extra examples={list(extra_keys)[:5]}"
        )

    if not np.isfinite(learned["MASE"].to_numpy(dtype=float)).all():
        bad = int((~np.isfinite(learned["MASE"].to_numpy(dtype=float))).sum())
        raise ValueError(f"Found {bad} non-finite MASE values in learned arms; analysis stopped.")
    if not np.isfinite(learned["sMAPE"].to_numpy(dtype=float)).all():
        bad = int((~np.isfinite(learned["sMAPE"].to_numpy(dtype=float))).sum())
        raise ValueError(f"Found {bad} non-finite sMAPE values in learned arms; analysis stopped.")

    if "alpha" in learned.columns:
        learned["alpha_num"] = pd.to_numeric(learned["alpha"], errors="coerce")
        for arm, expected_alpha in arm_alpha.items():
            values = learned.loc[learned["arm"] == arm, "alpha_num"]
            if expected_alpha is None:
                if values.notna().any():
                    raise ValueError(f"Arm {arm} should have a blank alpha, but non-blank values were found.")
            elif values.isna().any() or not np.allclose(
                values.to_numpy(dtype=float), expected_alpha, rtol=0.0, atol=1e-10
            ):
                raise ValueError(f"Arm {arm} has alpha values inconsistent with the manifest.")

    learned = learned.sort_values(["seed_num", "arm", "series_id"]).reset_index(drop=True)
    return learned, real_series, fixed_baselines


def _build_comparisons(
    selected_alpha: float,
    expected_arms: list[str],
) -> list[tuple[str, str, str]]:
    comparisons: list[tuple[str, str, str]] = []
    for arm in expected_arms:
        if arm == "real_only":
            continue
        comparisons.append((arm, "real_only", f"{arm}_vs_real_only"))

    if selected_alpha > 0:
        fgan = f"real_plus_fgan_alpha_{_alpha_label(selected_alpha)}"
        mbb = f"real_plus_mbb_alpha_{_alpha_label(selected_alpha)}"
        comparisons.append((fgan, mbb, f"FGAN_alpha_{_alpha_label(selected_alpha)}_vs_MBB_alpha_{_alpha_label(selected_alpha)}"))

    if len(comparisons) != 11:
        raise ValueError(f"Expected 11 predeclared comparisons, got {len(comparisons)}.")
    return comparisons


def run_analysis(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    out_dir = Path(args.out)
    manifest_path = Path(args.manifest) if args.manifest else input_path.parent / "experiment_manifest.json"
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Experiment manifest not found: {manifest_path}. Pass --manifest explicitly if it is elsewhere."
        )

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    seeds, positive_alphas, selected_alpha, expected_arms, arm_alpha = _expected_design(manifest)
    raw_frame = pd.read_csv(input_path)
    learned, series_ids, fixed_baselines = _validate_and_prepare(
        raw_frame, manifest, seeds, expected_arms, arm_alpha
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    # Primary estimand: average each arm's MASE over the 10 predeclared seeds
    # within each series, then compare paired series-level averages.
    series_arm_mase = (
        learned.groupby(["series_id", "arm"])["MASE"].mean()
        .unstack("arm").reindex(index=series_ids, columns=expected_arms)
    )
    rng = np.random.default_rng(args.seed)
    comparisons = _build_comparisons(selected_alpha, expected_arms)
    inference_rows: list[dict[str, Any]] = []
    for tested_arm, reference_arm, label in comparisons:
        deltas = (series_arm_mase[tested_arm] - series_arm_mase[reference_arm]).to_numpy(dtype=float)
        ci_low, ci_high = _paired_bootstrap_ci(deltas, rng, args.bootstrap_reps)
        inference_rows.append({
            "comparison": label,
            "tested_arm": tested_arm,
            "reference_arm": reference_arm,
            "n_series": int(len(deltas)),
            "mean_delta_MASE": float(np.mean(deltas)),
            "median_delta_MASE": float(np.median(deltas)),
            "series_win_rate_negative_delta": float(np.mean(deltas < 0.0)),
            "bootstrap_CI95_low_across_series": ci_low,
            "bootstrap_CI95_high_across_series": ci_high,
            "wilcoxon_p_raw_two_sided": _wilcoxon_pvalue(deltas),
        })

    adjusted = _holm_adjust([row["wilcoxon_p_raw_two_sided"] for row in inference_rows])
    for row, p_adjusted in zip(inference_rows, adjusted):
        row["wilcoxon_p_holm_11_tests"] = float(p_adjusted)
    inference = pd.DataFrame(inference_rows)
    inference.to_csv(out_dir / "final_statistical_tests.csv", index=False)

    # Per-seed descriptive summaries: show training-seed variability without
    # treating the 10 seeds as 10 independent replications of the dataset.
    seed_summary = (
        learned.groupby(["seed_num", "arm"], as_index=False)
        .agg(mean_MASE=("MASE", "mean"), median_MASE=("MASE", "median"), mean_sMAPE=("sMAPE", "mean"))
        .rename(columns={"seed_num": "seed"})
    )
    seed_summary.to_csv(out_dir / "final_per_seed_summary.csv", index=False)

    per_seed_effect_rows: list[dict[str, Any]] = []
    for seed in seeds:
        seed_data = learned[learned["seed_num"] == seed]
        pivot = seed_data.pivot(index="series_id", columns="arm", values="MASE").reindex(series_ids)
        for tested_arm, reference_arm, label in comparisons:
            delta = (pivot[tested_arm] - pivot[reference_arm]).to_numpy(dtype=float)
            per_seed_effect_rows.append({
                "seed": seed,
                "comparison": label,
                "mean_delta_MASE": float(np.mean(delta)),
                "median_delta_MASE": float(np.median(delta)),
                "series_win_rate_negative_delta": float(np.mean(delta < 0.0)),
            })
    per_seed_effects = pd.DataFrame(per_seed_effect_rows)
    per_seed_effects.to_csv(out_dir / "final_per_seed_effects.csv", index=False)

    # Cohort-level arm summary, with seed-to-seed spread reported separately.
    arm_rows: list[dict[str, Any]] = []
    for arm in expected_arms:
        per_seed = seed_summary[seed_summary["arm"] == arm]
        arm_rows.append({
            "arm": arm,
            "n_series": len(series_ids),
            "n_seeds": len(seeds),
            "mean_series_average_MASE": float(series_arm_mase[arm].mean()),
            "median_series_average_MASE": float(series_arm_mase[arm].median()),
            "mean_of_seed_mean_MASE": float(per_seed["mean_MASE"].mean()),
            "sd_of_seed_mean_MASE": float(per_seed["mean_MASE"].std(ddof=1)),
            "mean_sMAPE_across_series_and_seeds": float(learned.loc[learned["arm"] == arm, "sMAPE"].mean()),
        })
    pd.DataFrame(arm_rows).to_csv(out_dir / "final_arm_summary.csv", index=False)

    if not fixed_baselines.empty:
        fixed_baselines["MASE"] = pd.to_numeric(fixed_baselines["MASE"], errors="coerce")
        fixed_baselines["sMAPE"] = pd.to_numeric(fixed_baselines["sMAPE"], errors="coerce")
        baseline_summary = (
            fixed_baselines.groupby("arm", as_index=False)
            .agg(n_series=("series_id", "nunique"), mean_MASE=("MASE", "mean"),
                 median_MASE=("MASE", "median"), mean_sMAPE=("sMAPE", "mean"))
        )
        baseline_summary.to_csv(out_dir / "fixed_baseline_summary.csv", index=False)

    analysis_manifest = {
        "analysis": "ForecastGen v2.1 outer-test paired statistical analysis",
        "input_csv": str(input_path),
        "experiment_manifest": str(manifest_path),
        "n_series": len(series_ids),
        "seeds": seeds,
        "predeclared_positive_alpha_grid": positive_alphas,
        "selected_alpha_from_internal_validation": selected_alpha,
        "n_learned_arms": len(expected_arms),
        "n_predeclared_tests": len(comparisons),
        "primary_metric": "MASE",
        "analysis_unit": "series; each series' MASE is averaged over the predeclared seeds before paired inference",
        "test": "two-sided Wilcoxon signed-rank on paired series-level mean differences",
        "multiplicity_adjustment": "Holm across the complete 11-comparison family",
        "confidence_interval": "95% percentile paired bootstrap over series; pointwise, not simultaneous",
        "seed_variability": "reported descriptively in final_per_seed_summary.csv and final_per_seed_effects.csv; seeds are not counted as independent series observations",
        "fixed_baselines": "reported descriptively only; excluded from the 11 learned-arm inferential comparisons",
        "interpretation_limit": "The bootstrap interval and Wilcoxon test quantify variation across the selected series conditional on the 10 fitted seeds; they do not establish generalization across independent datasets or fully quantify training-seed uncertainty.",
        "bootstrap_reps": args.bootstrap_reps,
        "bootstrap_rng_seed": args.seed,
    }
    with (out_dir / "analysis_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(analysis_manifest, handle, ensure_ascii=False, indent=2)

    print("OUTER-TEST ANALYSIS PASS")
    print(f"Series: {len(series_ids)} | seeds: {len(seeds)} | learned arms: {len(expected_arms)}")
    print(f"Comparisons: {len(comparisons)} | bootstrap reps: {args.bootstrap_reps}")
    print(inference[["comparison", "mean_delta_MASE", "wilcoxon_p_raw_two_sided", "wilcoxon_p_holm_11_tests"]].to_string(index=False))
    print(f"Saved analysis outputs to: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predeclared paired statistical analysis for ForecastGen v2.1 outer-test results."
    )
    parser.add_argument("--input", required=True, help="Path to final_per_series.csv")
    parser.add_argument("--out", required=True, help="Directory for analysis outputs")
    parser.add_argument("--manifest", default=None, help="Path to experiment_manifest.json; defaults to the input CSV directory")
    parser.add_argument("--bootstrap-reps", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()
    if args.bootstrap_reps < 1000:
        parser.error("--bootstrap-reps must be at least 1000 for the planned analysis.")
    run_analysis(args)


if __name__ == "__main__":
    main()
