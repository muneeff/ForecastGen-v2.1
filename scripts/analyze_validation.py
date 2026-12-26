from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def holm_adjust(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adjusted = np.empty(n, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (n - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def paired_comparison(name: str, delta: np.ndarray, rng: np.random.Generator,
                      bootstrap_reps: int) -> dict:
    v = np.asarray(delta, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        raise ValueError(f"Not enough paired series for comparison: {name}")
    samples = rng.choice(v, size=(bootstrap_reps, len(v)), replace=True)
    boot_means = samples.mean(axis=1)
    p_value = float(wilcoxon(v, zero_method="wilcox", alternative="two-sided").pvalue)
    return {
        "comparison": name,
        "n_series": int(len(v)),
        "mean_delta_MASE": float(v.mean()),
        "median_delta_MASE": float(np.median(v)),
        "series_win_rate_negative_delta": float(np.mean(v < 0.0)),
        "bootstrap_CI95_low": float(np.quantile(boot_means, 0.025)),
        "bootstrap_CI95_high": float(np.quantile(boot_means, 0.975)),
        "wilcoxon_p_raw": p_value,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired validation analysis for ForecastGen v2.1.")
    ap.add_argument("--input", required=True, help="validation_per_series.csv")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--bootstrap-reps", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    frame = pd.read_csv(args.input)
    required = {"series_id", "MASE", "arm", "alpha", "seed"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Input file is missing columns: {sorted(missing)}")

    def series_mean(arm: str, alpha: float | None = None) -> pd.Series:
        sub = frame[frame["arm"] == arm]
        if alpha is not None:
            sub = sub[np.isclose(sub["alpha"].astype(float), alpha)]
        return sub.groupby("series_id")["MASE"].mean().sort_index()

    real = series_mean("real_only", 0.0)
    fgan = series_mean("real_plus_fgan", 0.25)
    mbb = series_mean("real_plus_mbb", 0.25)
    raw = series_mean("real_plus_fgan_raw", 0.25)
    synthetic_only = series_mean("synthetic_only")

    aligned = pd.concat({"real": real, "fgan": fgan, "mbb": mbb,
                         "raw": raw, "synthetic_only": synthetic_only}, axis=1).dropna()
    if len(aligned) != len(real):
        raise ValueError("The five comparison arms do not contain the same set of series.")

    comparisons = [
        paired_comparison("FGAN_filtered_alpha_0.25_vs_RealOnly", aligned.fgan - aligned.real,
                          np.random.default_rng(args.seed), args.bootstrap_reps),
        paired_comparison("MBB_filtered_alpha_0.25_vs_RealOnly", aligned.mbb - aligned.real,
                          np.random.default_rng(args.seed + 1), args.bootstrap_reps),
        paired_comparison("FGAN_filtered_alpha_0.25_vs_MBB_filtered_alpha_0.25", aligned.fgan - aligned.mbb,
                          np.random.default_rng(args.seed + 2), args.bootstrap_reps),
        paired_comparison("FGAN_filtered_alpha_0.25_vs_FGAN_raw_alpha_0.25", aligned.fgan - aligned.raw,
                          np.random.default_rng(args.seed + 3), args.bootstrap_reps),
        paired_comparison("SyntheticOnly_vs_RealOnly", aligned.synthetic_only - aligned.real,
                          np.random.default_rng(args.seed + 4), args.bootstrap_reps),
    ]
    adjusted = holm_adjust([r["wilcoxon_p_raw"] for r in comparisons])
    for row, p_adj in zip(comparisons, adjusted):
        row["wilcoxon_p_holm"] = float(p_adj)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comparisons).to_csv(out / "validation_pairwise_effects.csv", index=False)

    seed_rows = []
    for seed, group in frame.groupby("seed"):
        for arm, alpha, label in [
            ("real_only", 0.0, "Real-only"),
            ("real_plus_fgan", 0.25, "Filtered FGAN alpha 0.25"),
            ("real_plus_mbb", 0.25, "Filtered MBB alpha 0.25"),
            ("real_plus_fgan_raw", 0.25, "Raw FGAN alpha 0.25"),
        ]:
            sub = group[(group["arm"] == arm) & np.isclose(group["alpha"].astype(float), alpha)]
            seed_rows.append({"seed": int(seed), "arm": label,
                              "mean_MASE": float(sub["MASE"].mean()),
                              "median_MASE": float(sub["MASE"].median())})
    pd.DataFrame(seed_rows).to_csv(out / "validation_per_seed_summary.csv", index=False)

    print(pd.DataFrame(comparisons).to_string(index=False))
    print(f"Saved paired analysis to: {out}")


if __name__ == "__main__":
    main()
