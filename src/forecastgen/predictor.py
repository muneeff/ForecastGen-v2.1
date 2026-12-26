from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .data import ForecastPack


class NLinear(nn.Module):
    """NLinear: remove the last context value, project, then add it back."""
    def __init__(self, context: int = 12, horizon: int = 18):
        super().__init__()
        self.projection = nn.Linear(context, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last = x[:, -1:].detach()
        return self.projection(x - last) + last


def _sample_balanced_real(pack: ForecastPack, n: int, rng: np.random.Generator) -> np.ndarray:
    owners = pack.owners
    unique = np.unique(owners)
    owner_idx = {int(o): np.flatnonzero(owners == o) for o in unique}
    chosen = rng.choice(unique, size=n, replace=True)
    ix = np.asarray([rng.choice(owner_idx[int(o)]) for o in chosen], dtype=np.int64)
    return pack.windows[ix]


def train_nlinear(
    pack: ForecastPack,
    arm: str,
    synthetic: np.ndarray | None = None,
    alpha: float = 0.0,
    updates: int = 400,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    seed: int = 42,
    device: str = "auto",
) -> NLinear:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 77)
    model = NLinear(pack.windows.shape[1] - 18, 18).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    if arm not in {"real_only", "real_plus", "synthetic_only"}:
        raise ValueError("arm must be real_only, real_plus, or synthetic_only")
    if arm != "real_only" and (synthetic is None or len(synthetic) == 0):
        raise ValueError(f"Arm {arm} requires a non-empty synthetic pool.")

    for _ in range(updates):
        if arm == "real_only":
            batch = _sample_balanced_real(pack, batch_size, rng)
        elif arm == "synthetic_only":
            ix = rng.integers(0, len(synthetic), size=batch_size)
            batch = synthetic[ix]
        else:
            if alpha <= 0:
                raise ValueError("real_plus requires alpha > 0")
            n_syn = int(round(batch_size * alpha / (1.0 + alpha)))
            n_syn = min(max(1, n_syn), batch_size - 1)
            n_real = batch_size - n_syn
            real_b = _sample_balanced_real(pack, n_real, rng)
            syn_ix = rng.integers(0, len(synthetic), size=n_syn)
            syn_b = synthetic[syn_ix]
            batch = np.concatenate([real_b, syn_b], axis=0)
            rng.shuffle(batch, axis=0)

        x = torch.as_tensor(batch[:, :12], dtype=torch.float32, device=dev)
        y = torch.as_tensor(batch[:, 12:], dtype=torch.float32, device=dev)
        pred = model(x)
        loss = nn.functional.mse_loss(pred, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def evaluate_nlinear(model: NLinear, pack: ForecastPack, device: str = "auto") -> list[dict]:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    model = model.to(dev).eval()
    x = torch.as_tensor(pack.eval_contexts, dtype=torch.float32, device=dev)
    pred_norm = model(x).cpu().numpy()
    rows = []
    for i, sid in enumerate(pack.series_ids):
        mu, sd = pack.eval_means[i], pack.eval_stds[i]
        pred = pred_norm[i] * sd + mu
        actual = pack.eval_targets[i]
        mase_scale = pack.mase_scales[i]
        mase = float(np.mean(np.abs(actual - pred)) / mase_scale) if np.isfinite(mase_scale) else float("nan")
        smape = float(np.mean(200.0 * np.abs(actual - pred) / (np.abs(actual) + np.abs(pred) + 1e-8)))
        rows.append({"series_id": sid, "MASE": mase, "sMAPE": smape})
    return rows


def naive_baselines(pack: ForecastPack) -> list[dict]:
    rows = []
    for i, sid in enumerate(pack.series_ids):
        hist = pack.eval_train_histories[i]
        actual = pack.eval_targets[i]
        naive = np.repeat(hist[-1], len(actual))
        seasonal = np.resize(hist[-12:], len(actual))
        scale = pack.mase_scales[i]
        for name, pred in (("Naive", naive), ("SeasonalNaive12", seasonal)):
            mase = float(np.mean(np.abs(actual - pred)) / scale) if np.isfinite(scale) else float("nan")
            smape = float(np.mean(200.0 * np.abs(actual - pred) / (np.abs(actual) + np.abs(pred) + 1e-8)))
            rows.append({"series_id": sid, "arm": name, "MASE": mase, "sMAPE": smape})
    return rows


class ResidualMLP(nn.Module):
    """Compact nonlinear global forecaster with a last-value residual path."""
    def __init__(self, context: int = 12, horizon: int = 18, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.context = context
        self.horizon = horizon
        self.net = nn.Sequential(
            nn.Linear(context, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last = x[:, -1:]
        return self.net(x - last) + last


def train_residual_mlp(
    pack: ForecastPack,
    arm: str,
    synthetic: np.ndarray | None = None,
    alpha: float = 0.0,
    updates: int = 400,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-3,
    seed: int = 42,
    device: str = "auto",
) -> ResidualMLP:
    """Train the fixed nonlinear predictor under one of the three data arms.

    alpha is the synthetic-to-real sampling ratio, not the synthetic fraction.
    Thus alpha=0.25 means 20% synthetic observations per mixed batch.
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 77)
    model = ResidualMLP(context=12, horizon=18).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    if arm not in {"real_only", "real_plus", "synthetic_only"}:
        raise ValueError("arm must be real_only, real_plus, or synthetic_only")
    if arm != "real_only" and (synthetic is None or len(synthetic) == 0):
        raise ValueError(f"Arm {arm} requires a non-empty synthetic pool.")

    for _ in range(updates):
        if arm == "real_only":
            batch = _sample_balanced_real(pack, batch_size, rng)
        elif arm == "synthetic_only":
            ix = rng.integers(0, len(synthetic), size=batch_size)
            batch = synthetic[ix]
        else:
            if alpha <= 0:
                raise ValueError("real_plus requires alpha > 0")
            n_syn = int(round(batch_size * alpha / (1.0 + alpha)))
            n_syn = min(max(1, n_syn), batch_size - 1)
            n_real = batch_size - n_syn
            real_b = _sample_balanced_real(pack, n_real, rng)
            syn_ix = rng.integers(0, len(synthetic), size=n_syn)
            syn_b = synthetic[syn_ix]
            batch = np.concatenate([real_b, syn_b], axis=0)
            rng.shuffle(batch, axis=0)

        x = torch.as_tensor(batch[:, :12], dtype=torch.float32, device=dev)
        y = torch.as_tensor(batch[:, 12:], dtype=torch.float32, device=dev)
        loss = nn.functional.mse_loss(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def evaluate_residual_mlp(model: ResidualMLP, pack: ForecastPack, device: str = "auto") -> list[dict]:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    model = model.to(dev).eval()
    x = torch.as_tensor(pack.eval_contexts, dtype=torch.float32, device=dev)
    pred_norm = model(x).cpu().numpy()
    rows = []
    for i, sid in enumerate(pack.series_ids):
        pred = pred_norm[i] * pack.eval_stds[i] + pack.eval_means[i]
        actual = pack.eval_targets[i]
        scale = pack.mase_scales[i]
        mase = float(np.mean(np.abs(actual - pred)) / scale) if np.isfinite(scale) else float("nan")
        smape = float(np.mean(200.0 * np.abs(actual - pred) / (np.abs(actual) + np.abs(pred) + 1e-8)))
        rows.append({"series_id": sid, "MASE": mase, "sMAPE": smape})
    return rows
