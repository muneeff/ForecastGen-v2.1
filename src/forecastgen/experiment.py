from __future__ import annotations

import csv
import json
import math
import platform
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .augmentation import filter_synthetic_pool, moving_block_bootstrap
from .data import build_pack, fit_fuzzy_conditions, load_records
from .fgan import ConditionalGenerator, generate_synthetic, save_generator, seed_everything, train_fgan
from .predictor import evaluate_residual_mlp, naive_baselines, train_residual_mlp


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _read_seed_result_csv(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            for key in ("MASE", "sMAPE"):
                if row.get(key, "") != "":
                    row[key] = float(row[key])
            row["alpha"] = None if row.get("alpha", "") in ("", "None", "nan") else float(row["alpha"])
            if row.get("seed", "") not in ("", "baseline"):
                row["seed"] = int(row["seed"])
            rows.append(row)
    return rows


def _quality_diagnostics(real: np.ndarray, synthetic: np.ndarray, seed: int = 2027) -> dict:
    real = np.asarray(real, dtype=np.float64)
    synthetic = np.asarray(synthetic, dtype=np.float64)
    finite = bool(np.isfinite(synthetic).all())
    real_sd = float(real.std())
    syn_sd = float(synthetic.std()) if finite else float("nan")
    ratio = syn_sd / (real_sd + 1e-12) if finite else float("nan")
    per_window_std = synthetic.std(axis=1) if finite else np.asarray([np.nan])
    noncollapsed = bool(finite and float(np.nanmedian(per_window_std)) > 1e-4)

    # Approximate nearest-neighbour memorization diagnostic on a bounded sample.
    # It compares synthetic-to-real distances with real leave-one-out distances.
    nn_ratio = float("nan")
    real_nn_median = float("nan")
    synthetic_nn_median = float("nan")
    if finite and len(real) >= 3 and len(synthetic) >= 3:
        rng = np.random.default_rng(seed)
        nr = min(800, len(real))
        ns = min(800, len(synthetic))
        ri = rng.choice(len(real), size=nr, replace=False)
        si = rng.choice(len(synthetic), size=ns, replace=False)
        r = real[ri]
        s = synthetic[si]
        rr = np.sqrt(np.maximum(((r[:, None, :] - r[None, :, :]) ** 2).mean(axis=2), 0.0))
        np.fill_diagonal(rr, np.inf)
        sr = np.sqrt(np.maximum(((s[:, None, :] - r[None, :, :]) ** 2).mean(axis=2), 0.0))
        real_nn_median = float(np.median(rr.min(axis=1)))
        synthetic_nn_median = float(np.median(sr.min(axis=1)))
        nn_ratio = synthetic_nn_median / (real_nn_median + 1e-12)

    return {
        "finite": finite,
        "real_global_std": real_sd,
        "synthetic_global_std": syn_sd,
        "synthetic_to_real_std_ratio": ratio,
        "synthetic_median_within_window_std": float(np.nanmedian(per_window_std)),
        "real_leave_one_out_nn_median": real_nn_median,
        "synthetic_to_real_nn_median": synthetic_nn_median,
        "synthetic_to_real_nn_ratio": nn_ratio,
        "numerical_collapse_check": "PASS" if noncollapsed else "FAIL",
        "interpretation": "Numerical and approximate memorization diagnostics only; not evidence of forecasting utility or a formal privacy test.",
    }


def _fit_gan_and_pool(pack, seed: int, out_dir: Path, updates: int, batch_size: int,
                      critic_steps: int, width: int, device: str):
    conditions, cond_meta = fit_fuzzy_conditions(pack.windows, pack.owners, seed=seed)
    generator, gan_meta = train_fgan(
        pack.windows, pack.owners, conditions,
        updates=updates, batch_size=batch_size, critic_steps=critic_steps,
        width=width, seed=seed, device=device,
    )
    n_pool = int(math.ceil(2.0 * len(pack.windows)))
    synthetic = generate_synthetic(generator, conditions, pack.owners, n_pool,
                                   seed=seed + 10000, device=device)
    quality = _quality_diagnostics(pack.windows, synthetic)
    save_generator(out_dir / "checkpoints" / f"fgan_seed_{seed}.pt", generator, gan_meta, cond_meta)
    _write_json(out_dir / "diagnostics" / f"fgan_seed_{seed}.json", {
        "gan": gan_meta, "condition_model": cond_meta, "quality": quality,
    })
    if quality["numerical_collapse_check"] != "PASS":
        raise RuntimeError(f"FGAN numerical collapse check failed for seed={seed}; stopping before forecasting.")
    return synthetic, quality


def _load_gan_and_pool(pack, seed: int, out_dir: Path, checkpoint_dir: str | Path, device: str,
                       expected_updates: int = 1600, expected_batch_size: int = 64,
                       expected_critic_steps: int = 3, expected_width: int = 64):
    """Load an already-trained FGAN checkpoint and regenerate its pool deterministically.

    Checkpoints are accepted only when the recorded training seed, architecture,
    window length, condition dimension, and update budget match the expected
    experiment. This avoids silently reusing an unrelated GAN.
    """
    checkpoint_path = Path(checkpoint_dir) / f"seed_{seed}" / "checkpoints" / f"fgan_seed_{seed}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing FGAN checkpoint for seed={seed}: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = ckpt.get("training_config", {})
    model_cfg = ckpt.get("model_config", {})
    expected = {
        "seed": seed,
        "architecture": "conditional_residual_1d_cnn",
        "updates": expected_updates,
        "batch_size": expected_batch_size,
        "critic_steps": expected_critic_steps,
        "width": expected_width,
    }
    mismatches = {k: (config.get(k), v) for k, v in expected.items() if config.get(k) != v}
    if mismatches:
        raise ValueError(f"Checkpoint configuration mismatch for seed={seed}: {mismatches}")
    if int(model_cfg.get("seq_len", -1)) != pack.windows.shape[1]:
        raise ValueError("Checkpoint sequence length does not match current training windows.")
    if int(model_cfg.get("cond_dim", -1)) != 3:
        raise ValueError("Checkpoint condition dimension is not the expected 3 FCM memberships.")
    if int(model_cfg.get("width", -1)) != expected_width:
        raise ValueError("Checkpoint generator width does not match the expected experiment.")
    if int(model_cfg.get("noise_dim", -1)) != 16:
        raise ValueError("Checkpoint noise dimension does not match the expected experiment.")

    conditions, cond_meta = fit_fuzzy_conditions(pack.windows, pack.owners, seed=seed)
    saved_meta = ckpt.get("condition_meta", {})
    if saved_meta:
        for key in ("feature_mean", "feature_std", "centers"):
            if not np.allclose(
                np.asarray(saved_meta.get(key), dtype=np.float64),
                np.asarray(cond_meta.get(key), dtype=np.float64), rtol=1e-9, atol=1e-10,
            ):
                raise ValueError(f"FCM {key} do not match checkpoint metadata for seed={seed}.")

    generator = ConditionalGenerator(
        seq_len=int(model_cfg["seq_len"]), noise_dim=int(model_cfg["noise_dim"]),
        cond_dim=int(model_cfg["cond_dim"]), width=int(model_cfg["width"]),
    )
    generator.load_state_dict(ckpt["generator_state_dict"])
    generator.eval()
    n_pool = int(math.ceil(2.0 * len(pack.windows)))
    synthetic = generate_synthetic(generator, conditions, pack.owners, n_pool,
                                   seed=seed + 10000, device=device)
    quality = _quality_diagnostics(pack.windows, synthetic)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_generator(out_dir / "checkpoints" / f"fgan_seed_{seed}.pt", generator, config, cond_meta)
    _write_json(out_dir / "diagnostics" / f"fgan_seed_{seed}.json", {
        "gan": config, "condition_model": cond_meta, "quality": quality,
        "loaded_from": str(checkpoint_path),
    })
    if quality["numerical_collapse_check"] != "PASS":
        raise RuntimeError(f"FGAN numerical collapse check failed for seed={seed}.")
    return synthetic, quality


def _match_pool_sizes(fgan_pool: np.ndarray, mbb_pool: np.ndarray, seed: int):
    """Equalize candidate-pool sizes for a fair FGAN-vs-MBB comparison."""
    fgan_n, mbb_n = len(fgan_pool), len(mbb_pool)
    n = min(fgan_n, mbb_n)
    if n < 32:
        raise RuntimeError(f"Matched augmentation pools are too small: FGAN={len(fgan_pool)}, MBB={len(mbb_pool)}")
    rng = np.random.default_rng(seed)
    if len(fgan_pool) > n:
        fgan_pool = fgan_pool[rng.choice(len(fgan_pool), size=n, replace=False)]
    if len(mbb_pool) > n:
        mbb_pool = mbb_pool[rng.choice(len(mbb_pool), size=n, replace=False)]
    return fgan_pool.astype(np.float32), mbb_pool.astype(np.float32), {
        "matched_pool_size": int(n), "fgan_pool_before_match": int(fgan_n),
        "mbb_pool_before_match": int(mbb_n),
        "matching_rule": "downsample larger filtered pool without replacement using fixed seed",
    }


def _series_metric_map(rows: list[dict], metric: str = "MASE") -> dict[str, float]:
    by: dict[str, list[float]] = {}
    for row in rows:
        value = float(row[metric])
        if np.isfinite(value):
            by.setdefault(str(row["series_id"]), []).append(value)
    return {sid: float(np.mean(v)) for sid, v in by.items()}


def _outer_test_alpha_grid(selection: dict) -> list[float]:
    """Return fixed positive candidate ratios for secondary outer-test analysis."""
    selected = float(selection["selected_alpha"])
    candidates = [float(a) for a in selection.get("candidate_alphas", [selected])]
    positive = sorted({a for a in candidates if a > 0.0})
    if selected > 0.0 and selected not in positive:
        positive.append(selected)
        positive.sort()
    return positive


def _select_alpha(all_val: list[dict], candidates: list[float]) -> tuple[float, list[dict], dict]:
    summaries = []
    maps = {}
    for alpha in candidates:
        arm_rows = [r for r in all_val if r["arm"] == "real_only" or
                    (r["arm"] == "real_plus_fgan" and float(r["alpha"]) == alpha)]
        if alpha == 0:
            m = _series_metric_map([r for r in all_val if r["arm"] == "real_only"])
        else:
            m = _series_metric_map([r for r in all_val if r["arm"] == "real_plus_fgan" and float(r["alpha"]) == alpha])
        maps[alpha] = m
        vals = np.asarray(list(m.values()), dtype=np.float64)
        summaries.append({
            "alpha": alpha,
            "n_series": int(len(vals)),
            "mean_MASE": float(np.mean(vals)) if len(vals) else float("nan"),
            "median_MASE": float(np.median(vals)) if len(vals) else float("nan"),
        })

    base = maps.get(0.0, {})
    if not base:
        raise RuntimeError("No valid Real-only validation results; cannot select alpha.")
    best_alpha = min(candidates, key=lambda a: summaries[candidates.index(a)]["mean_MASE"])
    chosen = 0.0
    decision = {"rule": "choose nonzero alpha only if its paired mean MASE improvement exceeds one standard error", "baseline_alpha": 0.0}
    if best_alpha != 0.0:
        common = sorted(set(base) & set(maps[best_alpha]))
        diffs = np.asarray([maps[best_alpha][sid] - base[sid] for sid in common], dtype=np.float64)
        improvement = -float(np.mean(diffs)) if len(diffs) else 0.0
        se = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else float("inf")
        chosen = float(best_alpha) if improvement > se else 0.0
        decision.update({
            "best_candidate_alpha": float(best_alpha),
            "paired_mean_MASE_difference_candidate_minus_real": float(np.mean(diffs)) if len(diffs) else None,
            "paired_standard_error": se,
            "mean_improvement_MASE_units": improvement,
            "passes_one_standard_error_rule": bool(improvement > se),
        })
    else:
        decision["best_candidate_alpha"] = 0.0
        decision["passes_one_standard_error_rule"] = False
    decision["selected_alpha"] = chosen
    return chosen, summaries, decision


def run_validation_selection(
    dataset_path: str | Path,
    out_dir: str | Path,
    seeds: Iterable[int] = (11, 29, 47),
    candidates: Iterable[float] = (0.0, 0.25, 0.5, 1.0, 2.0),
    gan_updates: int = 1600,
    gan_batch_size: int = 128,
    critic_steps: int = 3,
    gan_width: int = 64,
    predictor_updates: int = 400,
    predictor_batch_size: int = 64,
    device: str = "auto",
    reuse_fgan_checkpoint_dir: str | Path | None = None,
    resume_existing_seed_results: bool = False,
) -> dict:
    """Select the synthetic-to-real ratio on the internal validation horizon.

    FGAN and MBB pools are both filtered using the same training-only descriptor
    nearest-neighbour band. The primary predictor is a fixed ResidualMLP.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = load_records(dataset_path)
    if any("outer_test" in r for r in records):
        raise ValueError("Selection requires the development-only JSON; outer_test values must be absent from this file.")
    pack = build_pack(records, stage="internal")
    seeds, candidates = list(seeds), [float(x) for x in candidates]
    if 0.0 not in candidates:
        raise ValueError("candidate alpha list must include 0.0 (Real-only baseline).")
    positive_candidates = [a for a in candidates if a > 0.0]
    if not positive_candidates:
        raise ValueError("At least one positive augmentation ratio is required.")

    raw_ablation_alpha = 0.25 if 0.25 in positive_candidates else min(positive_candidates)
    all_rows: list[dict] = []
    resumed_seeds = []
    for seed in seeds:
        seed_dir = out / f"seed_{seed}"
        seed_csv = seed_dir / f"validation_per_series_seed_{seed}.csv"
        if resume_existing_seed_results and seed_csv.exists():
            seed_rows = _read_seed_result_csv(seed_csv)
            if len(seed_rows) != len(pack.series_ids) * (1 + 2 * len(positive_candidates) + 2):
                raise ValueError(f"Existing seed result file has an unexpected row count: {seed_csv}")
            if any(int(r["seed"]) != seed for r in seed_rows):
                raise ValueError(f"Existing seed result file contains a different seed: {seed_csv}")
            all_rows.extend(seed_rows)
            resumed_seeds.append(seed)
            print(f"[selection] seed={seed}: reusing completed per-seed validation results ({len(seed_rows)} rows)", flush=True)
            continue
        print(f"[selection] seed={seed}: training FGAN on internal-train windows ({len(pack.windows)} windows)")
        if reuse_fgan_checkpoint_dir is None:
            synthetic_raw, quality = _fit_gan_and_pool(
                pack, seed, seed_dir, gan_updates, gan_batch_size, critic_steps, gan_width, device,
            )
        else:
            synthetic_raw, quality = _load_gan_and_pool(
                pack, seed, seed_dir, reuse_fgan_checkpoint_dir, device,
            )
        synthetic_full, fgan_filter = filter_synthetic_pool(pack.windows, synthetic_raw)
        mbb_raw = moving_block_bootstrap(pack, factor=2.0, block_length=6, seed=seed + 20000)
        mbb_full, mbb_filter = filter_synthetic_pool(pack.windows, mbb_raw)
        fgan_unmatched_count, mbb_unmatched_count = len(synthetic_full), len(mbb_full)
        synthetic, mbb, pool_match = _match_pool_sizes(synthetic_full, mbb_full, seed + 30000)
        _write_json(seed_dir / "diagnostics" / f"pool_filter_seed_{seed}.json", {
            "fgan_raw_quality": quality,
            "fgan_filter": fgan_filter,
            "mbb_filter": mbb_filter,
            "pool_size_matching": {**pool_match, "fgan_filtered_before_match": fgan_unmatched_count,
                                   "mbb_filtered_before_match": mbb_unmatched_count},
        })
        print(
            f"[selection] seed={seed}: filtered pools FGAN={len(synthetic)}/{len(synthetic_raw)}, "
            f"MBB={len(mbb)}/{len(mbb_raw)}",
            flush=True,
        )

        # Real-only reference.
        model = train_residual_mlp(pack, "real_only", updates=predictor_updates,
                                   batch_size=predictor_batch_size, seed=seed, device=device)
        rows = evaluate_residual_mlp(model, pack, device=device)
        for row in rows:
            row.update({"arm": "real_only", "alpha": 0.0, "seed": seed})
        all_rows.extend(rows)

        # Main FGAN augmentation dose-response.
        for alpha in positive_candidates:
            print(f"[selection] seed={seed}: training FGAN arm alpha={alpha:g}", flush=True)
            model = train_residual_mlp(pack, "real_plus", synthetic=synthetic, alpha=alpha,
                                       updates=predictor_updates, batch_size=predictor_batch_size,
                                       seed=seed, device=device)
            rows = evaluate_residual_mlp(model, pack, device=device)
            for row in rows:
                row.update({"arm": "real_plus_fgan", "alpha": alpha, "seed": seed})
            all_rows.extend(rows)

            # Matched MBB dose-response under the same quality filter and ratio.
            print(f"[selection] seed={seed}: training matched MBB arm alpha={alpha:g}", flush=True)
            model = train_residual_mlp(pack, "real_plus", synthetic=mbb, alpha=alpha,
                                       updates=predictor_updates, batch_size=predictor_batch_size,
                                       seed=seed, device=device)
            rows = evaluate_residual_mlp(model, pack, device=device)
            for row in rows:
                row.update({"arm": "real_plus_mbb", "alpha": alpha, "seed": seed})
            all_rows.extend(rows)

        # Predeclared unfiltered-FGAN ablation at the smallest positive ratio.
        print(f"[selection] seed={seed}: training raw-FGAN ablation alpha={raw_ablation_alpha:g}", flush=True)
        model = train_residual_mlp(pack, "real_plus", synthetic=synthetic_raw, alpha=raw_ablation_alpha,
                                   updates=predictor_updates, batch_size=predictor_batch_size,
                                   seed=seed, device=device)
        rows = evaluate_residual_mlp(model, pack, device=device)
        for row in rows:
            row.update({"arm": "real_plus_fgan_raw", "alpha": raw_ablation_alpha, "seed": seed})
        all_rows.extend(rows)

        # Synthetic-only diagnostic uses the filtered FGAN pool.
        print(f"[selection] seed={seed}: training Synthetic-only diagnostic", flush=True)
        model = train_residual_mlp(pack, "synthetic_only", synthetic=synthetic_full,
                                   updates=predictor_updates, batch_size=predictor_batch_size,
                                   seed=seed, device=device)
        rows = evaluate_residual_mlp(model, pack, device=device)
        for row in rows:
            row.update({"arm": "synthetic_only", "alpha": None, "seed": seed})
        all_rows.extend(rows)
        seed_rows = [r for r in all_rows if int(r.get("seed", -1)) == seed]
        _write_csv(seed_dir / f"validation_per_series_seed_{seed}.csv", seed_rows)
        _write_json(seed_dir / "validation_seed_manifest.json", {
            "seed": seed, "candidate_alphas": candidates, "gan_updates": gan_updates,
            "gan_batch_size": gan_batch_size, "critic_steps": critic_steps, "gan_width": gan_width,
            "predictor": "ResidualMLP", "predictor_updates": predictor_updates,
            "predictor_batch_size": predictor_batch_size, "filter": "training-only q10-q90 NN",
            "pools_matched_for_FGAN_MBB": True,
        })
        print(f"[selection] seed={seed}: completed {len(seed_rows)} series-arm rows", flush=True)

    print("[selection] all seeds complete; aggregating results", flush=True)
    _write_csv(out / "validation_per_series.csv", all_rows)
    chosen, summaries, decision = _select_alpha(all_rows, candidates)
    mbb_summaries = []
    for alpha in positive_candidates:
        mm = _series_metric_map([r for r in all_rows if r["arm"] == "real_plus_mbb" and float(r["alpha"]) == alpha])
        vv = np.asarray(list(mm.values()), dtype=np.float64)
        mbb_summaries.append({"method": "MBB_filtered", "alpha": alpha, "n_series": len(vv),
                              "mean_MASE": float(np.mean(vv)) if len(vv) else float("nan"),
                              "median_MASE": float(np.median(vv)) if len(vv) else float("nan")})
    _write_csv(out / "validation_alpha_summary.csv", summaries)
    _write_csv(out / "validation_mbb_summary.csv", mbb_summaries)

    # Paired effect summaries (seed averages are formed within each series).
    base_map = _series_metric_map([r for r in all_rows if r["arm"] == "real_only"])
    effect_rows = []
    for arm in ("real_plus_fgan", "real_plus_mbb", "real_plus_fgan_raw", "synthetic_only"):
        alphas_for_arm = sorted({r["alpha"] for r in all_rows if r["arm"] == arm}, key=lambda x: -1 if x is None else x)
        for alpha in alphas_for_arm:
            rows_arm = [r for r in all_rows if r["arm"] == arm and r["alpha"] == alpha]
            mm = _series_metric_map(rows_arm)
            common = sorted(set(base_map) & set(mm))
            diffs = np.asarray([mm[sid] - base_map[sid] for sid in common], dtype=np.float64)
            lo, hi = _bootstrap_ci(diffs, seed=1200 + len(effect_rows), n_boot=3000)
            effect_rows.append({"arm": arm, "alpha": alpha, "n_series": len(diffs),
                                "mean_delta_MASE_vs_real_only": float(np.mean(diffs)) if len(diffs) else float("nan"),
                                "median_delta_MASE_vs_real_only": float(np.median(diffs)) if len(diffs) else float("nan"),
                                "win_rate_vs_real_only": float(np.mean(diffs < 0)) if len(diffs) else float("nan"),
                                "bootstrap_CI95_low": lo, "bootstrap_CI95_high": hi})
    _write_csv(out / "validation_paired_effects.csv", effect_rows)

    manifest = {
        "stage": "internal_validation_selection",
        "seeds": seeds,
        "candidate_alphas": candidates,
        "gan_updates": gan_updates,
        "gan_batch_size": gan_batch_size,
        "critic_steps": critic_steps,
        "gan_width": gan_width,
        "predictor": "ResidualMLP(context=12,horizon=18,hidden=64,dropout=0.1)",
        "predictor_updates": predictor_updates,
        "predictor_batch_size": predictor_batch_size,
        "device_request": device,
        "reuse_fgan_checkpoint_dir": str(reuse_fgan_checkpoint_dir) if reuse_fgan_checkpoint_dir else None,
        "resumed_completed_seed_results": resumed_seeds,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "dataset_path": str(dataset_path),
        "validation_series": len(pack.series_ids),
        "validation_windows": len(pack.windows),
        "augmentation_filter": "training-only descriptor nearest-neighbour band q10-q90",
        "filter_applied_equally_to_fgan_and_mbb": True,
        "filtered_fgan_and_mbb_pool_sizes_matched": True,
        "raw_fgan_ablation_alpha": raw_ablation_alpha,
    }
    _write_json(out / "selection_manifest.json", manifest)
    _write_json(out / "selected_alpha.json", {
        "selected_alpha": chosen,
        "selection_seeds": seeds,
        "candidate_alphas": candidates,
        "selection_stage": "internal_validation_only",
        "decision": decision,
        "validation_summary": summaries,
        "n_series": len(pack.series_ids),
        "predictor": "ResidualMLP",
        "synthetic_pool_filter": "training-only descriptor NN q10-q90",
    })
    print(f"[selection] selected alpha={chosen}")
    return {"selected_alpha": chosen, "summary": summaries, "decision": decision}

def _bootstrap_ci(values: np.ndarray, seed: int = 2027, n_boot: int = 3000) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sample = rng.choice(values, size=len(values), replace=True)
        means[i] = np.mean(sample)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run_final_evaluation(
    dataset_path: str | Path,
    selected_alpha_path: str | Path,
    out_dir: str | Path,
    seeds: Iterable[int] = tuple(range(101, 111)),
    gan_updates: int = 1800,
    gan_batch_size: int = 64,
    critic_steps: int = 3,
    gan_width: int = 64,
    predictor_updates: int = 500,
    predictor_batch_size: int = 64,
    device: str = "auto",
    reuse_fgan_checkpoint_dir: str | Path | None = None,
    resume_existing_seed_results: bool = False,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(selected_alpha_path, "r", encoding="utf-8") as f:
        selection = json.load(f)
    if selection.get("selection_stage") != "internal_validation_only":
        raise ValueError("Final evaluation requires an alpha selected by the v2.1 internal-validation stage.")
    if selection.get("predictor") != "ResidualMLP":
        raise ValueError("Final evaluation requires the v2.1 ResidualMLP selection artifact.")
    selected_alpha = float(selection["selected_alpha"])
    candidates = [float(a) for a in selection.get("candidate_alphas", [])]
    if not candidates or selected_alpha not in candidates:
        raise ValueError("Selected alpha is not contained in the predeclared internal-validation candidate grid.")
    positive_alphas = _outer_test_alpha_grid(selection)
    raw_ablation_alpha = selected_alpha if selected_alpha > 0 else (positive_alphas[0] if positive_alphas else None)

    records = load_records(dataset_path)
    pack = build_pack(records, stage="final")
    seeds = list(seeds)
    all_rows: list[dict] = []

    # Fixed non-learned baselines are computed once from full development histories.
    for row in naive_baselines(pack):
        row.update({"alpha": None, "seed": "baseline", "evaluation_role": "fixed_baseline"})
        all_rows.append(row)

    resumed_seeds = []
    for seed in seeds:
        seed_dir = out / f"seed_{seed}"
        seed_csv = seed_dir / f"final_per_series_seed_{seed}.csv"
        if resume_existing_seed_results and seed_csv.exists():
            seed_rows = _read_seed_result_csv(seed_csv)
            if len(seed_rows) != len(pack.series_ids) * 11:
                raise ValueError(f"Existing final per-seed result file has an unexpected row count: {seed_csv}")
            if any(int(r["seed"]) != seed for r in seed_rows):
                raise ValueError(f"Existing final per-seed file contains a different seed: {seed_csv}")
            all_rows.extend(seed_rows)
            resumed_seeds.append(seed)
            print(f"[final] seed={seed}: reusing completed outer-test rows ({len(seed_rows)} rows)", flush=True)
            continue
        print(f"[final] seed={seed}: fitting FGAN on full development histories ({len(pack.windows)} windows)", flush=True)
        if reuse_fgan_checkpoint_dir is None:
            synthetic_raw, quality = _fit_gan_and_pool(
                pack, seed, seed_dir, gan_updates, gan_batch_size, critic_steps, gan_width, device,
            )
        else:
            synthetic_raw, quality = _load_gan_and_pool(
                pack, seed, seed_dir, reuse_fgan_checkpoint_dir, device,
                expected_updates=gan_updates, expected_batch_size=gan_batch_size,
                expected_critic_steps=critic_steps, expected_width=gan_width,
            )
        synthetic_full, fgan_filter = filter_synthetic_pool(pack.windows, synthetic_raw)
        mbb_raw = moving_block_bootstrap(pack, factor=2.0, block_length=6, seed=seed + 30000)
        mbb_full, mbb_filter = filter_synthetic_pool(pack.windows, mbb_raw)
        fgan_unmatched_count, mbb_unmatched_count = len(synthetic_full), len(mbb_full)
        synthetic, mbb, pool_match = _match_pool_sizes(synthetic_full, mbb_full, seed + 40000)
        _write_json(seed_dir / "diagnostics" / f"final_pool_filter_seed_{seed}.json", {
            "fgan_raw_quality": quality,
            "fgan_filter": fgan_filter,
            "mbb_filter": mbb_filter,
            "pool_size_matching": {**pool_match, "fgan_filtered_before_match": fgan_unmatched_count,
                                   "mbb_filtered_before_match": mbb_unmatched_count},
        })

        arms: list[tuple[str, str, np.ndarray | None, float | None, str]] = [
            ("real_only", "real_only", None, None,
             "primary_adaptive_policy" if selected_alpha == 0.0 else "reference_arm"),
            ("synthetic_only", "synthetic_only", synthetic_full, None, "predeclared_comparator"),
        ]
        if selected_alpha > 0.0:
            arms.append((f"real_plus_fgan_alpha_{selected_alpha:g}", "real_plus", synthetic,
                         selected_alpha, "primary_adaptive_policy"))
            arms.append((f"real_plus_mbb_alpha_{selected_alpha:g}", "real_plus", mbb,
                         selected_alpha, "matched_filtered_generator_comparator"))

        # Full ratio-response grid was declared before the outer test; all values
        # other than the selected primary alpha are secondary and cannot change it.
        for candidate_alpha in positive_alphas:
            if selected_alpha > 0.0 and np.isclose(candidate_alpha, selected_alpha):
                continue
            arms.append((f"real_plus_fgan_alpha_{candidate_alpha:g}", "real_plus", synthetic,
                         candidate_alpha, "secondary_predeclared_dose_response"))
            arms.append((f"real_plus_mbb_alpha_{candidate_alpha:g}", "real_plus", mbb,
                         candidate_alpha, "secondary_matched_dose_response"))

        # Unfiltered FGAN is a fixed ablation at the selected ratio (or the
        # smallest predeclared positive ratio when the adaptive choice is zero).
        if raw_ablation_alpha is not None:
            arms.append((f"real_plus_fgan_raw_alpha_{raw_ablation_alpha:g}", "real_plus", synthetic_raw,
                         raw_ablation_alpha, "filter_ablation"))

        for arm_name, train_arm, pool, arm_alpha, role in arms:
            model = train_residual_mlp(
                pack, train_arm, synthetic=pool, alpha=0.0 if arm_alpha is None else float(arm_alpha),
                updates=predictor_updates, batch_size=predictor_batch_size, seed=seed, device=device,
            )
            rows = evaluate_residual_mlp(model, pack, device=device)
            for row in rows:
                row.update({"arm": arm_name, "alpha": arm_alpha, "seed": seed,
                            "evaluation_role": role})
            all_rows.extend(rows)

        seed_rows = [r for r in all_rows if str(r.get("seed", "")) == str(seed)]
        _write_csv(seed_dir / f"final_per_series_seed_{seed}.csv", seed_rows)
        _write_json(seed_dir / "final_seed_manifest.json", {
            "seed": seed, "gan_updates": gan_updates, "gan_batch_size": gan_batch_size,
            "critic_steps": critic_steps, "gan_width": gan_width,
            "predictor": "ResidualMLP", "predictor_updates": predictor_updates,
            "predictor_batch_size": predictor_batch_size, "selected_alpha": selected_alpha,
            "filter": "training-only q10-q90 NN", "pools_matched_for_FGAN_MBB": True,
        })
        print(f"[final] seed={seed}: saved {len(seed_rows)} per-series-arm rows", flush=True)
        print(f"[final] seed={seed}: FGAN filtered={len(synthetic)}/{len(synthetic_raw)}, "
              f"MBB filtered={len(mbb)}/{len(mbb_raw)}", flush=True)

    _write_csv(out / "final_per_series.csv", all_rows)
    all_arm_names = sorted({r["arm"] for r in all_rows})
    summary = []
    per_arm_series: dict[str, dict[str, float]] = {}
    for arm in all_arm_names:
        rows = [r for r in all_rows if r["arm"] == arm]
        m = _series_metric_map(rows)
        per_arm_series[arm] = m
        vals = np.asarray(list(m.values()), dtype=np.float64)
        lo, hi = _bootstrap_ci(vals, seed=8080 + len(summary))
        alpha_values = [float(r["alpha"]) for r in rows if r.get("alpha") is not None]
        role_values = sorted({str(r.get("evaluation_role", "")) for r in rows})
        summary.append({
            "arm": arm,
            "alpha": alpha_values[0] if alpha_values else None,
            "evaluation_role": ";".join(role_values),
            "n_series": int(len(vals)),
            "mean_MASE": float(np.mean(vals)) if len(vals) else float("nan"),
            "median_MASE": float(np.median(vals)) if len(vals) else float("nan"),
            "MASE_mean_CI95_low": lo,
            "MASE_mean_CI95_high": hi,
            "mean_sMAPE": float(np.mean([r["sMAPE"] for r in rows])) if rows else float("nan"),
        })

    effects = []
    base = per_arm_series.get("real_only", {})
    for arm in [a for a in all_arm_names if a != "real_only"]:
        other = per_arm_series.get(arm, {})
        if not other:
            continue
        common = sorted(set(base) & set(other))
        diffs = np.asarray([other[sid] - base[sid] for sid in common], dtype=np.float64)
        lo, hi = _bootstrap_ci(diffs, seed=9090 + len(effects))
        row_for_arm = next((r for r in all_rows if r["arm"] == arm), {})
        effects.append({
            "comparison": f"{arm} minus Real-only",
            "alpha": row_for_arm.get("alpha"),
            "evaluation_role": row_for_arm.get("evaluation_role"),
            "n_series": len(diffs),
            "mean_paired_MASE_difference": float(np.mean(diffs)) if len(diffs) else float("nan"),
            "paired_difference_CI95_low": lo,
            "paired_difference_CI95_high": hi,
            "win_rate_vs_real_only": float(np.mean(diffs < 0)) if len(diffs) else float("nan"),
        })

    _write_csv(out / "final_summary.csv", summary)
    _write_csv(out / "paired_effects.csv", effects)
    manifest = {
        "stage": "final_outer_test",
        "selected_alpha_from_internal_validation": selected_alpha,
        "primary_adaptive_policy": "Real-only" if selected_alpha == 0.0 else f"Filtered Real+FGAN alpha={selected_alpha:g}",
        "outer_test_secondary_positive_alpha_grid": positive_alphas,
        "outer_test_policy": "All positive alpha candidates were fixed before outer-test evaluation and are reported as secondary dose-response arms; no alpha is selected or tuned using outer-test results.",
        "seeds": seeds,
        "n_series": len(pack.series_ids),
        "n_training_windows_per_full_dev": len(pack.windows),
        "context": 12,
        "horizon": 18,
        "predictor": "ResidualMLP(hidden=64,dropout=0.1)",
        "primary_metric": "seasonal MASE (period=12)",
        "synthetic_filter": "training-only descriptor nearest-neighbour band q10-q90; applied equally to FGAN and MBB",
        "gan_updates": gan_updates,
        "gan_batch_size": gan_batch_size,
        "critic_steps": critic_steps,
        "gan_width": gan_width,
        "predictor_updates": predictor_updates,
        "predictor_batch_size": predictor_batch_size,
        "device_request": device,
        "reuse_fgan_checkpoint_dir": str(reuse_fgan_checkpoint_dir) if reuse_fgan_checkpoint_dir else None,
        "resumed_completed_seed_results": resumed_seeds,
        "filtered_fgan_and_mbb_pool_sizes_matched": True,
        "mbb_sampling": "equal number of generated windows per series to match owner-balanced FGAN sampling",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "real_plus_fgan_executed": bool(positive_alphas),
        "real_plus_fgan_selected_by_adaptive_policy": bool(selected_alpha > 0.0),
        "note": "Outer-test results are reported once. Fixed positive alpha arms are secondary predeclared analyses and cannot change the internal-validation-selected primary policy.",
    }
    _write_json(out / "experiment_manifest.json", manifest)
    print(f"[final] results saved to {out}")
    return {"summary": summary, "paired_effects": effects, "manifest": manifest}
