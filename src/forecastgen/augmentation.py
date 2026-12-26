from __future__ import annotations

import numpy as np

from .data import ForecastPack, window_features


def moving_block_bootstrap(
    pack: ForecastPack,
    factor: float = 2.0,
    block_length: int = 6,
    seed: int = 42,
) -> np.ndarray:
    """Generate MBB windows independently within each training series.

    No validation/test observations are ever available to this function.
    Blocks are concatenated from one series at a time; blocks never cross series.
    The number generated per series is equalized to match FGAN's owner-balanced
    sampling, avoiding an unintended over-weighting of longer histories.
    """
    rng = np.random.default_rng(seed)
    window_len = pack.windows.shape[1]
    samples = []
    n_out_per_series = int(np.ceil(factor * len(pack.windows) / len(pack.series_ids)))
    for sid in pack.series_ids:
        hist = pack.normalized_histories[sid]
        n_blocks = int(np.ceil(window_len / block_length))
        n_out = n_out_per_series
        max_start = len(hist) - block_length
        if max_start < 0:
            raise ValueError(f"Series {sid} is shorter than the MBB block length.")
        for _ in range(n_out):
            pieces = []
            for _ in range(n_blocks):
                start = int(rng.integers(0, max_start + 1))
                pieces.append(hist[start : start + block_length])
            samples.append(np.concatenate(pieces)[:window_len])
    return np.asarray(samples, dtype=np.float32)


def _nearest_distances(query: np.ndarray, reference: np.ndarray, *, exclude_self: bool = False,
                       chunk_size: int = 256) -> np.ndarray:
    """Memory-bounded Euclidean nearest-neighbour distances using NumPy only."""
    q = np.asarray(query, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if q.ndim != 2 or r.ndim != 2 or q.shape[1] != r.shape[1]:
        raise ValueError("query and reference must be 2D arrays with matching feature dimensions.")
    r_sq = np.sum(r * r, axis=1)[None, :]
    out = np.empty(len(q), dtype=np.float64)
    for start in range(0, len(q), chunk_size):
        end = min(start + chunk_size, len(q))
        block = q[start:end]
        d2 = np.sum(block * block, axis=1, keepdims=True) + r_sq - 2.0 * (block @ r.T)
        np.maximum(d2, 0.0, out=d2)
        if exclude_self:
            if len(q) != len(r):
                raise ValueError("exclude_self requires query and reference to be the same array length.")
            d2[np.arange(end - start), np.arange(start, end)] = np.inf
        out[start:end] = np.sqrt(np.min(d2, axis=1))
    return out


def filter_synthetic_pool(
    real_training_windows: np.ndarray,
    synthetic_windows: np.ndarray,
    lower_quantile: float = 0.10,
    upper_quantile: float = 0.90,
    chunk_size: int = 256,
) -> tuple[np.ndarray, dict]:
    """Keep synthetic windows whose descriptor-space novelty lies in the
    central training-data nearest-neighbour range.

    Descriptors and thresholds are estimated exclusively from real training
    windows. The lower bound suppresses near-duplicates; the upper bound removes
    windows that are too far outside the empirical training support. The same
    filter can be applied to FGAN and MBB pools for a matched comparison.
    """
    real = np.asarray(real_training_windows, dtype=np.float32)
    synthetic = np.asarray(synthetic_windows, dtype=np.float32)
    if real.ndim != 2 or synthetic.ndim != 2 or real.shape[1] != synthetic.shape[1]:
        raise ValueError("Real and synthetic pools must be 2D arrays with the same window length.")
    if len(real) < 3 or len(synthetic) == 0:
        raise ValueError("Filtering requires at least three real windows and a non-empty synthetic pool.")
    if not (0.0 <= lower_quantile < upper_quantile <= 1.0):
        raise ValueError("Require 0 <= lower_quantile < upper_quantile <= 1.")

    real_desc = window_features(real)
    syn_desc = window_features(synthetic)
    desc_mean = real_desc.mean(axis=0)
    desc_std = real_desc.std(axis=0)
    desc_std[desc_std < 1e-8] = 1.0
    real_z = (real_desc - desc_mean) / desc_std
    syn_z = (syn_desc - desc_mean) / desc_std

    real_nn = _nearest_distances(real_z, real_z, exclude_self=True, chunk_size=chunk_size)
    syn_nn = _nearest_distances(syn_z, real_z, exclude_self=False, chunk_size=chunk_size)
    low, high = np.quantile(real_nn, [lower_quantile, upper_quantile])
    keep = (syn_nn >= low) & (syn_nn <= high)
    filtered = synthetic[keep]
    retention = float(np.mean(keep))
    if len(filtered) < max(32, int(np.ceil(0.01 * len(synthetic)))):
        raise RuntimeError(
            "Quality filter retained too few synthetic windows "
            f"({len(filtered)}/{len(synthetic)}). Review the training data or filter thresholds."
        )

    diagnostics = {
        "method": "training_only_descriptor_nearest_neighbour_band",
        "lower_quantile": float(lower_quantile),
        "upper_quantile": float(upper_quantile),
        "lower_distance_threshold": float(low),
        "upper_distance_threshold": float(high),
        "real_window_count": int(len(real)),
        "synthetic_input_count": int(len(synthetic)),
        "synthetic_retained_count": int(len(filtered)),
        "retention_fraction": retention,
        "real_leave_one_out_nn_median": float(np.median(real_nn)),
        "synthetic_to_real_nn_median_before": float(np.median(syn_nn)),
        "synthetic_to_real_nn_median_after": float(np.median(syn_nn[keep])),
        "feature_names": ["window_mean", "log_std", "trend_slope", "log_diff_std", "acf_1", "acf_2", "acf_3", "acf_6", "acf_12"],
        "fit_data": "real_training_windows_only",
    }
    return filtered.astype(np.float32), diagnostics
