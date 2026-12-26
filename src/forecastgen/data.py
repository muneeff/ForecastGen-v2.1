from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np


CONTEXT = 12
HORIZON = 18
WINDOW = CONTEXT + HORIZON


@dataclass
class ForecastPack:
    """One experimental stage: internal validation or untouched outer test."""
    windows: np.ndarray
    owners: np.ndarray
    series_ids: List[str]
    eval_contexts: np.ndarray
    eval_targets: np.ndarray
    eval_train_histories: List[np.ndarray]
    eval_means: np.ndarray
    eval_stds: np.ndarray
    mase_scales: np.ndarray
    normalized_histories: Dict[str, np.ndarray]
    window_counts: Dict[str, int]


def load_records(path: str | Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    records = obj["series"] if isinstance(obj, dict) else obj
    if not isinstance(records, list) or not records:
        raise ValueError("Dataset JSON must contain a non-empty 'series' list.")
    return records


def _scale_fit(values: np.ndarray) -> tuple[float, float]:
    mean = float(np.mean(values))
    std = float(np.std(values))
    if not np.isfinite(std) or std < 1e-8:
        std = 1.0
    return mean, std


def _seasonal_mase_scale(train: np.ndarray, period: int = 12) -> float:
    if len(train) <= period:
        return float("nan")
    scale = float(np.mean(np.abs(train[period:] - train[:-period])))
    return scale if np.isfinite(scale) and scale > 1e-10 else float("nan")


def build_pack(
    records: Sequence[dict],
    stage: str,
    context: int = CONTEXT,
    horizon: int = HORIZON,
) -> ForecastPack:
    """Build windows without crossing temporal partitions.

    internal: last `horizon` development observations are validation; only the
    earlier observations create training windows and normalization statistics.
    final: all development observations train the model; official outer horizon
    is evaluated once and is never used to fit any preprocessing component.
    """
    if stage not in {"internal", "final"}:
        raise ValueError("stage must be 'internal' or 'final'")

    window_len = context + horizon
    all_windows: list[np.ndarray] = []
    all_owners: list[int] = []
    ids: list[str] = []
    contexts: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    histories: list[np.ndarray] = []
    means: list[float] = []
    stds: list[float] = []
    mase_scales: list[float] = []
    normalized_histories: dict[str, np.ndarray] = {}
    window_counts: dict[str, int] = {}

    for rec in records:
        sid = str(rec["series_id"])
        development = np.asarray(rec["development"], dtype=np.float64)

        if stage == "internal":
            # Internal selection files deliberately omit outer_test altogether.
            outer = None
            if len(development) <= horizon + window_len - 1:
                continue
            train_hist = development[:-horizon]
            target = development[-horizon:]
        else:
            if "outer_test" not in rec:
                raise KeyError("Final evaluation requires outer_test; do not use a development-only file.")
            outer = np.asarray(rec["outer_test"], dtype=np.float64)
            train_hist = development
            target = outer

        if len(train_hist) < window_len or len(target) != horizon:
            continue
        if not np.all(np.isfinite(train_hist)) or not np.all(np.isfinite(target)):
            continue

        mu, sd = _scale_fit(train_hist)
        train_norm = ((train_hist - mu) / sd).astype(np.float32)
        series_windows = np.stack(
            [train_norm[i : i + window_len] for i in range(len(train_norm) - window_len + 1)],
            axis=0,
        )
        if len(series_windows) == 0:
            continue

        owner_idx = len(ids)
        ids.append(sid)
        all_windows.append(series_windows)
        all_owners.extend([owner_idx] * len(series_windows))
        contexts.append(train_norm[-context:])
        targets.append(target.astype(np.float64))
        histories.append(train_hist.astype(np.float64))
        means.append(mu)
        stds.append(sd)
        scale = _seasonal_mase_scale(train_hist, period=12)
        mase_scales.append(scale)
        normalized_histories[sid] = train_norm
        window_counts[sid] = int(len(series_windows))

    if not all_windows:
        raise ValueError(f"No usable series/windows in stage={stage}.")

    return ForecastPack(
        windows=np.concatenate(all_windows, axis=0).astype(np.float32),
        owners=np.asarray(all_owners, dtype=np.int64),
        series_ids=ids,
        eval_contexts=np.stack(contexts).astype(np.float32),
        eval_targets=np.stack(targets).astype(np.float64),
        eval_train_histories=histories,
        eval_means=np.asarray(means, dtype=np.float64),
        eval_stds=np.asarray(stds, dtype=np.float64),
        mase_scales=np.asarray(mase_scales, dtype=np.float64),
        normalized_histories=normalized_histories,
        window_counts=window_counts,
    )


def window_features(windows: np.ndarray) -> np.ndarray:
    """Window descriptors for fuzzy conditioning; computed on training windows only."""
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 4:
        raise ValueError("windows must be [n_windows, window_length>=4]")
    t = np.arange(x.shape[1], dtype=np.float64)
    t = (t - t.mean()) / (t.std() + 1e-12)
    slopes = ((x - x.mean(axis=1, keepdims=True)) @ t) / (t @ t + 1e-12)
    centered = x - x.mean(axis=1, keepdims=True)
    stds = x.std(axis=1) + 1e-8
    diffs = np.diff(x, axis=1)
    dstd = diffs.std(axis=1)

    feats = [
        x.mean(axis=1),
        np.log(stds),
        slopes,
        np.log(dstd + 1e-8),
    ]
    for lag in (1, 2, 3, 6, 12):
        if x.shape[1] <= lag:
            continue
        a = centered[:, :-lag]
        b = centered[:, lag:]
        denom = np.sqrt((a * a).mean(axis=1) * (b * b).mean(axis=1)) + 1e-8
        ac = (a * b).mean(axis=1) / denom
        feats.append(ac)
    return np.column_stack(feats).astype(np.float64)


def fit_fuzzy_conditions(
    windows: np.ndarray,
    owners: np.ndarray,
    n_clusters: int = 3,
    fuzzifier: float = 2.0,
    max_iter: int = 300,
    tol: float = 1e-6,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Fit feature scaling + FCM from training windows only."""
    feats = window_features(windows)
    f_mean = feats.mean(axis=0)
    f_std = feats.std(axis=0)
    f_std[f_std < 1e-8] = 1.0
    z = (feats - f_mean) / f_std

    rng = np.random.default_rng(seed)
    n, d = z.shape
    if n < n_clusters:
        raise ValueError("Not enough training windows to fit fuzzy clusters.")
    # k-means++-like deterministic quantile initialization along the first feature.
    order = np.argsort(z[:, 0])
    indices = np.linspace(0, n - 1, n_clusters).round().astype(int)
    centers = z[order[indices]].copy()
    u = rng.random((n, n_clusters))
    u /= u.sum(axis=1, keepdims=True)
    exponent = 2.0 / (fuzzifier - 1.0)

    for _ in range(max_iter):
        dist = np.linalg.norm(z[:, None, :] - centers[None, :, :], axis=2)
        zero = dist < 1e-12
        if zero.any():
            u_new = np.zeros_like(u)
            rows = np.where(zero.any(axis=1))[0]
            for r in rows:
                u_new[r, np.flatnonzero(zero[r])[0]] = 1.0
            nz_rows = np.where(~zero.any(axis=1))[0]
            if len(nz_rows):
                inv = dist[nz_rows] ** (-exponent)
                u_new[nz_rows] = inv / inv.sum(axis=1, keepdims=True)
        else:
            inv = dist ** (-exponent)
            u_new = inv / inv.sum(axis=1, keepdims=True)

        um = u_new ** fuzzifier
        new_centers = (um.T @ z) / (um.sum(axis=0)[:, None] + 1e-12)
        change = np.linalg.norm(new_centers - centers)
        centers, u = new_centers, u_new
        if change < tol:
            break

    # Stable cluster order based on the standardized mean-level descriptor.
    order = np.argsort(centers[:, 0])
    centers = centers[order]
    u = u[:, order]
    meta = {
        "feature_mean": f_mean.tolist(),
        "feature_std": f_std.tolist(),
        "centers": centers.tolist(),
        "n_clusters": n_clusters,
        "fuzzifier": fuzzifier,
        "feature_names": ["window_mean", "log_std", "trend_slope", "log_diff_std", "acf_1", "acf_2", "acf_3", "acf_6", "acf_12"],
    }
    return u.astype(np.float32), meta
