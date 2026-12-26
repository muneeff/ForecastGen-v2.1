#!/usr/bin/env python
"""Rebuild and export ForecastGen v2.1 outer-test FGAN/MBB pools for Phase 2.

Place this file in the ForecastGen_v2.1 project root and run it inside the
project's fgan_env. It does not retrain FGAN or the forecasting model. It loads
the saved per-seed FGAN checkpoints, regenerates the original candidate pools
with the experiment's fixed seeds, rebuilds MBB pools, applies the original
filter, and verifies counts/diagnostics against the archived JSON files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance

FEATURE_NAMES = [
    "window_mean", "log_std", "trend_slope", "log_diff_std",
    "acf_1", "acf_2", "acf_3", "acf_6", "acf_12",
]
SEEDS = tuple(range(101, 111))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_close(name: str, actual: float, expected: float, atol: float = 1e-6) -> None:
    if not np.isfinite(actual) or not np.isfinite(expected) or abs(actual - expected) > atol:
        raise RuntimeError(
            f"Reconstruction check failed for {name}: actual={actual}, expected={expected}, atol={atol}"
        )


def nn_rmse_within(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2:
        raise ValueError("Nearest-neighbour calculation requires at least two 2D windows.")
    tree = cKDTree(x)
    try:
        d, _ = tree.query(x, k=2, workers=-1)
    except TypeError:  # compatibility with older SciPy
        d, _ = tree.query(x, k=2)
    return np.asarray(d[:, 1], dtype=np.float64) / math.sqrt(x.shape[1])


def nn_rmse_to_reference(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    query = np.asarray(query, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    tree = cKDTree(reference)
    try:
        d, _ = tree.query(query, k=1, workers=-1)
    except TypeError:
        d, _ = tree.query(query, k=1)
    return np.asarray(d, dtype=np.float64) / math.sqrt(query.shape[1])


def analyze_pool(seed: int, method: str, stage: str, real: np.ndarray, generated: np.ndarray,
                 real_features: np.ndarray, window_features) -> tuple[dict, list[dict]]:
    x = np.asarray(generated)
    r = np.asarray(real)
    if x.ndim != 2 or x.shape[1] != r.shape[1]:
        raise ValueError(f"Unexpected shape for {method}/{stage}: {x.shape}; real={r.shape}")
    if not np.isfinite(x).all():
        raise RuntimeError(f"Non-finite values found in {method}/{stage}, seed {seed}.")

    feat = np.asarray(window_features(x), dtype=np.float64)
    if feat.ndim != 2 or feat.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"window_features returned {feat.shape}; expected (*,{len(FEATURE_NAMES)}).")

    descriptor_rows = []
    normalized_w1 = []
    acf_mean_gaps = []
    for j, name in enumerate(FEATURE_NAMES):
        real_col = real_features[:, j]
        gen_col = feat[:, j]
        scale = float(np.std(real_col, ddof=0))
        w1 = float(wasserstein_distance(real_col, gen_col))
        w1_norm = w1 / max(scale, 1e-12)
        mean_gap = float(np.mean(gen_col) - np.mean(real_col))
        descriptor_rows.append({
            "seed": seed, "method": method, "pool_stage": stage,
            "descriptor": name, "n_real": len(r), "n_generated": len(x),
            "real_mean": float(np.mean(real_col)),
            "generated_mean": float(np.mean(gen_col)),
            "real_std": scale,
            "generated_std": float(np.std(gen_col, ddof=0)),
            "mean_difference": mean_gap,
            "wasserstein_distance": w1,
            "wasserstein_over_real_sd": w1_norm,
        })
        normalized_w1.append(w1_norm)
        if j >= 4:
            acf_mean_gaps.append(abs(mean_gap))

    real_diffs = np.diff(r.astype(np.float64), axis=1).ravel()
    generated_diffs = np.diff(x.astype(np.float64), axis=1).ravel()
    diff_scale = float(np.std(real_diffs, ddof=0))
    diff_w1 = float(wasserstein_distance(real_diffs, generated_diffs))
    diff_w1_norm = diff_w1 / max(diff_scale, 1e-12)

    real_nn = nn_rmse_within(r)
    generated_nn = nn_rmse_within(x)
    generated_to_real = nn_rmse_to_reference(x, r)
    real_q01 = float(np.quantile(real_nn, 0.01))
    real_q05 = float(np.quantile(real_nn, 0.05))
    unique_count = int(np.unique(x, axis=0).shape[0])

    eps_rates = {}
    for eps in (1e-6, 1e-4, 1e-3, 1e-2):
        eps_rates[f"near_duplicate_rate_rmse_le_{eps:g}"] = float(np.mean(generated_nn <= eps))

    summary = {
        "seed": seed, "method": method, "pool_stage": stage,
        "n_windows": int(len(x)), "window_length": int(x.shape[1]),
        "mean_normalized_wasserstein_9_descriptors": float(np.mean(normalized_w1)),
        "mean_normalized_wasserstein_5_acf_descriptors": float(np.mean(normalized_w1[4:])),
        "mean_absolute_acf_mean_gap_lags_1_2_3_6_12": float(np.mean(acf_mean_gaps)),
        "first_difference_wasserstein": diff_w1,
        "first_difference_wasserstein_over_real_sd": diff_w1_norm,
        "exact_unique_windows": unique_count,
        "extra_exact_duplicate_windows": int(len(x) - unique_count),
        "exact_duplicate_window_fraction": float((len(x) - unique_count) / len(x)),
        "within_pool_nn_rmse_median": float(np.median(generated_nn)),
        "within_pool_nn_rmse_q05": float(np.quantile(generated_nn, 0.05)),
        "within_pool_nn_rmse_q95": float(np.quantile(generated_nn, 0.95)),
        "real_within_pool_nn_rmse_median": float(np.median(real_nn)),
        "real_within_pool_nn_rmse_q01_threshold": real_q01,
        "real_within_pool_nn_rmse_q05_threshold": real_q05,
        "share_within_pool_nn_below_real_q01": float(np.mean(generated_nn <= real_q01)),
        "share_within_pool_nn_below_real_q05": float(np.mean(generated_nn <= real_q05)),
        "generated_to_real_nn_rmse_median": float(np.median(generated_to_real)),
        "generated_to_real_nn_rmse_q05": float(np.quantile(generated_to_real, 0.05)),
        "share_generated_within_real_q01_nn_threshold": float(np.mean(generated_to_real <= real_q01)),
        "share_generated_within_real_q05_nn_threshold": float(np.mean(generated_to_real <= real_q05)),
        "exact_overlap_with_real_window_fraction": float(np.mean(generated_to_real <= 1e-12)),
        **eps_rates,
    }
    return summary, descriptor_rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=None,
                        help="ForecastGen_v2.1 project root (defaults to this script's folder).")
    parser.add_argument("--dataset", default=None,
                        help="Optional explicit cohort JSON path; default: data/processed/m3_monthly_short_cohort.json")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"),
                        help="Use the same device mode as the original final run; default auto.")
    args = parser.parse_args()

    root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parent
    dataset = Path(args.dataset).resolve() if args.dataset else root / "data" / "processed" / "m3_monthly_short_cohort.json"
    outer = root / "results" / "outer_test_v1"
    if not (root / "src" / "forecastgen").is_dir():
        raise FileNotFoundError(f"Project source folder not found: {root / 'src' / 'forecastgen'}")
    if not dataset.is_file():
        raise FileNotFoundError(f"Cohort dataset not found: {dataset}")
    if not outer.is_dir():
        raise FileNotFoundError(f"Outer-test results folder not found: {outer}")

    sys.path.insert(0, str(root / "src"))
    from forecastgen.data import build_pack, load_records, window_features
    from forecastgen.augmentation import filter_synthetic_pool, moving_block_bootstrap
    from forecastgen.experiment import _load_gan_and_pool, _match_pool_sizes

    print(f"Project: {root}")
    print(f"Dataset: {dataset}")
    print(f"Outer results/checkpoints: {outer}")
    print("Building final-stage development windows...")
    records = load_records(dataset)
    if not any("outer_test" in row for row in records):
        raise ValueError(
            "The supplied JSON does not contain outer_test fields. Use the cohort JSON, "
            "not the development-only JSON."
        )
    pack = build_pack(records, stage="final")
    if pack.windows.ndim != 2 or pack.windows.shape[1] != 30:
        raise ValueError(f"Expected (n,30) training windows, received {pack.windows.shape}.")
    print(f"Series={len(pack.series_ids):,}; real training windows={len(pack.windows):,}; window length=30")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    export_dir = root.parent / f"Stage2_Quality_Export_{stamp}"
    export_dir.mkdir(parents=True, exist_ok=False)
    arrays_dir = export_dir / "pools"
    arrays_dir.mkdir()
    diag_dir = export_dir / "verified_diagnostics"
    diag_dir.mkdir()

    summary_rows: list[dict] = []
    descriptor_rows: list[dict] = []
    seed_manifest: list[dict] = []
    real_windows = np.asarray(pack.windows)
    real_features = np.asarray(window_features(real_windows), dtype=np.float64)

    temp_checkpoint_root = Path(tempfile.mkdtemp(prefix="fgan_phase2_temp_"))
    try:
        for seed in SEEDS:
            source_diag = outer / f"seed_{seed}" / "diagnostics" / f"final_pool_filter_seed_{seed}.json"
            checkpoint = outer / f"seed_{seed}" / "checkpoints" / f"fgan_seed_{seed}.pt"
            if not source_diag.is_file():
                raise FileNotFoundError(f"Missing original diagnostic JSON: {source_diag}")
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing FGAN checkpoint: {checkpoint}")
            saved_diag = json.loads(source_diag.read_text(encoding="utf-8"))

            print(f"[{seed}] Regenerating FGAN pool from the saved checkpoint...", flush=True)
            temp_seed_dir = temp_checkpoint_root / f"seed_{seed}"
            (temp_seed_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            (temp_seed_dir / "diagnostics").mkdir(parents=True, exist_ok=True)
            fgan_raw, fgan_quality = _load_gan_and_pool(
                pack, seed, temp_seed_dir, outer, args.device,
                expected_updates=1800, expected_batch_size=64,
                expected_critic_steps=3, expected_width=64,
            )
            fgan_filtered, fgan_filter = filter_synthetic_pool(real_windows, fgan_raw)

            print(f"[{seed}] Regenerating MBB pool and applying the common filter...", flush=True)
            mbb_raw = moving_block_bootstrap(pack, factor=2.0, block_length=6, seed=seed + 30000)
            mbb_filtered, mbb_filter = filter_synthetic_pool(real_windows, mbb_raw)
            fgan_matched, mbb_matched, match_meta = _match_pool_sizes(
                fgan_filtered, mbb_filtered, seed + 40000
            )

            # Verify reconstruction against the original experiment's saved diagnostics.
            expected_f = saved_diag["fgan_filter"]
            expected_m = saved_diag["mbb_filter"]
            expected_match = saved_diag["pool_size_matching"]
            checks = {
                "fgan_candidate_count": (len(fgan_raw), int(expected_f["synthetic_input_count"])),
                "fgan_retained_count": (len(fgan_filtered), int(expected_f["synthetic_retained_count"])),
                "mbb_candidate_count": (len(mbb_raw), int(expected_m["synthetic_input_count"])),
                "mbb_retained_count": (len(mbb_filtered), int(expected_m["synthetic_retained_count"])),
                "matched_pool_count": (len(fgan_matched), int(expected_match["matched_pool_size"])),
                "matched_mbb_count": (len(mbb_matched), int(expected_match["matched_pool_size"])),
            }
            failed = {k: v for k, v in checks.items() if v[0] != v[1]}
            if failed:
                raise RuntimeError(f"Seed {seed}: reconstruction counts do not match original diagnostics: {failed}")
            if len(fgan_matched) != len(mbb_matched):
                raise RuntimeError(f"Seed {seed}: matched FGAN/MBB pool sizes differ.")

            # Require the regenerated raw-FGAN diagnostic values to match the saved ones.
            saved_quality = saved_diag.get("fgan_raw_quality", {})
            for key in ("synthetic_to_real_std_ratio", "synthetic_to_real_nn_ratio"):
                if key in saved_quality and key in fgan_quality:
                    assert_close(f"seed {seed} FGAN {key}", float(fgan_quality[key]),
                                 float(saved_quality[key]), atol=2e-5)

            # Retain raw, filtered, and matched pools so the filter effect can be separated.
            npz_path = arrays_dir / f"quality_pools_seed_{seed}.npz"
            np.savez_compressed(
                npz_path,
                real_windows=np.asarray(real_windows),
                real_owners=np.asarray(pack.owners),
                series_ids=np.asarray(pack.series_ids).astype(str),
                fgan_raw=np.asarray(fgan_raw),
                fgan_filtered=np.asarray(fgan_filtered),
                fgan_matched=np.asarray(fgan_matched),
                mbb_raw=np.asarray(mbb_raw),
                mbb_filtered=np.asarray(mbb_filtered),
                mbb_matched=np.asarray(mbb_matched),
            )
            shutil.copy2(source_diag, diag_dir / source_diag.name)

            # Assess fidelity, temporal structure, diversity, and duplicate behaviour
            # separately for raw, filtered, and matched candidate pools.
            stages = {
                "raw": (fgan_raw, mbb_raw),
                "filtered": (fgan_filtered, mbb_filtered),
                "matched": (fgan_matched, mbb_matched),
            }
            for stage, (fgan_x, mbb_x) in stages.items():
                for method, windows in (("FGAN", fgan_x), ("MBB", mbb_x)):
                    s, drows = analyze_pool(seed, method, stage, real_windows,
                                            windows, real_features, window_features)
                    summary_rows.append(s)
                    descriptor_rows.extend(drows)

            manifest_item = {
                "seed": seed,
                "checkpoint_sha256": sha256(checkpoint),
                "source_diagnostic_sha256": sha256(source_diag),
                "export_npz": str(npz_path.relative_to(export_dir)),
                "export_npz_sha256": sha256(npz_path),
                "reconstruction_checks": {k: {"actual": int(v[0]), "expected": int(v[1]), "passed": True}
                                          for k, v in checks.items()},
                "fgan_quality_reconstruction": fgan_quality,
                "fgan_filter": fgan_filter,
                "mbb_filter": mbb_filter,
                "pool_matching": match_meta,
                "notes": "Pools regenerated from saved checkpoints and deterministic seeds; original counts and selected quality diagnostics verified.",
            }
            seed_manifest.append(manifest_item)
            print(
                f"[{seed}] VERIFIED | FGAN {len(fgan_filtered):,}/{len(fgan_raw):,} | "
                f"MBB {len(mbb_filtered):,}/{len(mbb_raw):,} | matched={len(fgan_matched):,}",
                flush=True,
            )
    finally:
        shutil.rmtree(temp_checkpoint_root, ignore_errors=True)

    write_csv(export_dir / "pool_quality_summary.csv", summary_rows)
    write_csv(export_dir / "descriptor_fidelity_metrics.csv", descriptor_rows)

    manifest = {
        "project_root": str(root),
        "dataset_path": str(dataset),
        "outer_results_path": str(outer),
        "seeds": list(SEEDS),
        "n_series": int(len(pack.series_ids)),
        "n_real_training_windows": int(len(real_windows)),
        "window_length": int(real_windows.shape[1]),
        "descriptor_names": FEATURE_NAMES,
        "device_request": args.device,
        "pool_stages": ["raw", "filtered", "matched"],
        "methods": ["FGAN", "MBB"],
        "quality_metrics": [
            "normalized Wasserstein distance for nine descriptors",
            "Wasserstein distance for pooled first differences, normalized by real first-difference SD",
            "absolute mean ACF gaps at lags 1, 2, 3, 6, and 12",
        ],
        "diversity_duplicate_metrics": [
            "exact duplicate counts and fractions",
            "within-pool nearest-neighbour RMSE distribution",
            "generated-to-real nearest-neighbour RMSE distribution",
            "near-duplicate rates at fixed RMSE tolerances 1e-6, 1e-4, 1e-3, 1e-2",
            "near-neighbour rates relative to the real-window 1st and 5th percentile baselines",
            "exact overlap rate with real training windows",
        ],
        "important_limitations": [
            "All diagnostics are global across pooled windows; generated-window series-owner identities are not emitted by the current generator API.",
            "Near-duplicate rates are reported over multiple thresholds and against real-window nearest-neighbour baselines; they are diagnostics, not formal privacy guarantees.",
            "The archive contains only development/training windows and synthetic candidate pools; it does not use outer-test targets for quality metrics.",
            "The script regenerates pools from saved checkpoints because the original run saved counts/diagnostics but not the window arrays themselves.",
        ],
        "seeds_detail": seed_manifest,
    }
    (export_dir / "phase2_export_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    zip_path = root.parent / f"Phase2_Quality_and_Duplicate_Audit_{stamp}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in export_dir.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(export_dir))
    with zipfile.ZipFile(zip_path, "r") as z:
        files = z.namelist()
        npz_files = [n for n in files if n.endswith(".npz")]
        if len(npz_files) != 10:
            raise RuntimeError(f"Archive verification failed: expected 10 NPZ files, found {len(npz_files)}")
        bad = z.testzip()
        if bad:
            raise RuntimeError(f"Archive integrity failure in {bad}")

    print("\nPHASE 2 EXPORT COMPLETE")
    print(f"Export folder: {export_dir}")
    print(f"ZIP archive:   {zip_path}")
    print(f"NPZ pools:     10")
    print(f"Summary rows:  {len(summary_rows)}")
    print(f"Descriptor rows: {len(descriptor_rows)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
