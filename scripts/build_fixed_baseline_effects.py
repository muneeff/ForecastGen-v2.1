from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "results/outer_test_v1/final_per_series.csv"
OUT_PATH = (
    ROOT / "results/outer_test_v1/statistical_analysis"
    / "fixed_baseline_effects.csv"
)

def close(a, b):
    return bool(np.isclose(
        float(a), float(b), rtol=0.0, atol=1e-12
    ))

def legacy_bootstrap_ci(values, seed, n_boot=3000):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)

    for i in range(n_boot):
        sample = rng.choice(
            values, size=len(values), replace=True
        )
        means[i] = np.mean(sample)

    return (
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975))
    )

def main():
    data = pd.read_csv(DATA_PATH)

    required = {
        "series_id", "arm", "MASE", "seed", "evaluation_role"
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")

    data["MASE"] = pd.to_numeric(data["MASE"], errors="raise")
    data["seed"] = data["seed"].astype(str)

    series_ids = sorted(data["series_id"].astype(str).unique())
    if len(series_ids) != 342:
        raise ValueError(f"Expected 342 series, found {len(series_ids)}")

    learned = data[data["seed"] != "baseline"]
    real_rows = learned[learned["arm"] == "real_only"]

    real_counts = real_rows.groupby("series_id").size()
    if not (real_counts.reindex(series_ids) == 10).all():
        raise ValueError("Real-only must contain exactly 10 seed rows per series.")

    real_map = real_rows.groupby("series_id")["MASE"].mean()
    real_map.index = real_map.index.astype(str)

    baseline_arms = ["Naive", "SeasonalNaive12"]

    # These are the first two arms in the legacy alphabetical effect order.
    # The original code therefore used bootstrap seeds 9090 and 9091.
    rows = []

    for effect_index, arm in enumerate(baseline_arms):
        base_rows = data[
            (data["seed"] == "baseline") &
            (data["arm"] == arm)
        ].copy()

        base_rows["series_id"] = base_rows["series_id"].astype(str)

        if len(base_rows) != 342:
            raise ValueError(
                f"{arm}: expected 342 baseline rows, found {len(base_rows)}"
            )

        if base_rows["series_id"].nunique() != 342:
            raise ValueError(f"{arm}: duplicated or missing series IDs")

        base_map = base_rows.set_index("series_id")["MASE"].reindex(series_ids)

        if base_map.isna().any() or real_map.reindex(series_ids).isna().any():
            raise ValueError(f"{arm}: missing paired values")

        deltas = (
            base_map.to_numpy(dtype=np.float64)
            - real_map.reindex(series_ids).to_numpy(dtype=np.float64)
        )

        seed = 9090 + effect_index
        ci_low, ci_high = legacy_bootstrap_ci(deltas, seed)

        rows.append({
            "comparison": f"{arm} minus Real-only",
            "tested_arm": arm,
            "reference_arm": "real_only",
            "evaluation_role": "fixed_baseline_descriptive",
            "n_series": len(deltas),
            "mean_paired_MASE_difference": float(np.mean(deltas)),
            "paired_difference_CI95_low": ci_low,
            "paired_difference_CI95_high": ci_high,
            "win_rate_vs_real_only": float(np.mean(deltas < 0)),
            "bootstrap_replicates": 3000,
            "bootstrap_seed": seed,
            "bootstrap_method": "95% percentile paired bootstrap over series",
            "inferential_status": "descriptive_only_excluded_from_11_test_family",
        })

    # Verify exact reconstruction against the historical Git output.
    legacy_path = (
        ROOT / "results/outer_test_v1/legacy_reference/paired_effects.csv"
    )

    if not legacy_path.is_file():
        raise FileNotFoundError(
            f"Historical reference table not found: {legacy_path}"
        )

    old = pd.read_csv(legacy_path)

    for row in rows:
        reference = old.loc[old["comparison"] == row["comparison"]]

        if len(reference) != 1:
            raise AssertionError(
                f"Historical comparison not uniquely found: {row['comparison']}"
            )

        ref = reference.iloc[0]

        numeric_fields = [
            ("mean_paired_MASE_difference", "mean_paired_MASE_difference"),
            ("paired_difference_CI95_low", "paired_difference_CI95_low"),
            ("paired_difference_CI95_high", "paired_difference_CI95_high"),
            ("win_rate_vs_real_only", "win_rate_vs_real_only"),
        ]

        for new_field, old_field in numeric_fields:
            if not close(row[new_field], ref[old_field]):
                raise AssertionError(
                    f"{row['comparison']}: {new_field} does not match legacy result"
                )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_PATH, index=False)

    print("FIXED BASELINE EFFECTS: PASS 2/2")
    print("Historical legacy values reproduced within 1e-12.")
    print(f"Output: {OUT_PATH}")

if __name__ == "__main__":
    main()
