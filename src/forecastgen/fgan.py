from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ResidualConv1DBlock(nn.Module):
    """Small residual temporal block for fixed-length univariate windows."""
    def __init__(self, width: int):
        super().__init__()
        groups = 8 if width % 8 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=3, padding=1),
            nn.GroupNorm(groups, width),
            nn.SiLU(),
            nn.Conv1d(width, width, kernel_size=3, padding=1),
            nn.GroupNorm(groups, width),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + 0.5 * self.net(x))


class ConditionalGenerator(nn.Module):
    """Conditional temporal CNN generator producing a complete 30-point window."""
    def __init__(self, seq_len: int = 30, noise_dim: int = 16, cond_dim: int = 3, width: int = 64):
        super().__init__()
        self.seq_len = seq_len
        self.noise_dim = noise_dim
        self.cond_dim = cond_dim
        self.width = width
        self.input = nn.Sequential(
            nn.Conv1d(noise_dim + cond_dim, width, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(ResidualConv1DBlock(width), ResidualConv1DBlock(width))
        self.output = nn.Conv1d(width, 1, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if z.ndim != 3:
            raise ValueError("Generator noise must have shape [batch, sequence_length, noise_dim].")
        cond_seq = cond.unsqueeze(-1).expand(-1, -1, z.size(1))
        h = torch.cat([z.transpose(1, 2), cond_seq], dim=1)
        return self.output(self.blocks(self.input(h))).squeeze(1)


class ConditionalCritic(nn.Module):
    """Conditional temporal CNN critic for WGAN-GP."""
    def __init__(self, seq_len: int = 30, cond_dim: int = 3, width: int = 64):
        super().__init__()
        groups = 8 if width % 8 == 0 else 1
        self.input = nn.Sequential(
            nn.Conv1d(1 + cond_dim, width, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
        )
        self.blocks = nn.Sequential(ResidualConv1DBlock(width), ResidualConv1DBlock(width))
        self.norm = nn.GroupNorm(groups, width)
        self.head = nn.Sequential(nn.LeakyReLU(0.2), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        cond_seq = cond.unsqueeze(-1).expand(-1, -1, x.size(1))
        h = torch.cat([x.unsqueeze(1), cond_seq], dim=1)
        h = self.norm(self.blocks(self.input(h)))
        pooled = h.mean(dim=2)
        return self.head(pooled).squeeze(1)


def _balanced_indices(owners: np.ndarray, batch_size: int, rng: np.random.Generator) -> np.ndarray:
    unique = np.unique(owners)
    selected_owners = rng.choice(unique, size=batch_size, replace=True)
    owner_map = {int(o): np.flatnonzero(owners == o) for o in unique}
    return np.asarray([rng.choice(owner_map[int(o)]) for o in selected_owners], dtype=np.int64)


def _acf(x: torch.Tensor, lags=(1, 2, 3, 6, 12)) -> torch.Tensor:
    x = x - x.mean(dim=1, keepdim=True)
    out = []
    for lag in lags:
        a, b = x[:, :-lag], x[:, lag:]
        denom = torch.sqrt((a * a).mean(dim=1) * (b * b).mean(dim=1) + 1e-8)
        out.append(((a * b).mean(dim=1) / denom).mean())
    return torch.stack(out)


def _temporal_auxiliary_loss(real: torch.Tensor, fake: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    acf_loss = F.mse_loss(_acf(real), _acf(fake))
    real_d = torch.diff(real, dim=1)
    fake_d = torch.diff(fake, dim=1)
    diff_loss = F.mse_loss(fake_d.mean(), real_d.mean()) + F.mse_loss(fake_d.std(unbiased=False), real_d.std(unbiased=False))
    return acf_loss, diff_loss


def train_fgan(
    windows: np.ndarray,
    owners: np.ndarray,
    conditions: np.ndarray,
    updates: int = 1600,
    batch_size: int = 128,
    critic_steps: int = 3,
    noise_dim: int = 16,
    width: int = 64,
    lr: float = 1e-4,
    lambda_gp: float = 10.0,
    lambda_acf: float = 0.5,
    lambda_diff: float = 0.1,
    ema_decay: float = 0.995,
    seed: int = 42,
    device: str = "auto",
) -> tuple[ConditionalGenerator, dict]:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    seed_everything(seed)

    windows = np.asarray(windows, dtype=np.float32)
    owners = np.asarray(owners, dtype=np.int64)
    conditions = np.asarray(conditions, dtype=np.float32)
    if windows.ndim != 2 or len(windows) != len(conditions) or len(windows) != len(owners):
        raise ValueError("FGAN inputs must have matching [n_windows, seq_len] arrays.")
    seq_len, cond_dim = windows.shape[1], conditions.shape[1]

    gen = ConditionalGenerator(seq_len, noise_dim, cond_dim, width).to(dev)
    critic = ConditionalCritic(seq_len, cond_dim, width).to(dev)
    ema_gen = copy.deepcopy(gen).to(dev).eval()
    for p in ema_gen.parameters():
        p.requires_grad_(False)

    opt_g = torch.optim.Adam(gen.parameters(), lr=lr, betas=(0.0, 0.9))
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr, betas=(0.0, 0.9))
    rng = np.random.default_rng(seed + 101)
    losses = []

    for step in range(1, updates + 1):
        c_losses = []
        for _ in range(critic_steps):
            idx = _balanced_indices(owners, batch_size, rng)
            real = torch.as_tensor(windows[idx], device=dev)
            cond = torch.as_tensor(conditions[idx], device=dev)
            z = torch.randn(batch_size, seq_len, noise_dim, device=dev)
            with torch.no_grad():
                fake = gen(z, cond)

            real_score = critic(real, cond)
            fake_score = critic(fake, cond)
            eps = torch.rand(batch_size, 1, device=dev)
            interp = (eps * real + (1.0 - eps) * fake).requires_grad_(True)
            interp_score = critic(interp, cond)
            grad = torch.autograd.grad(
                outputs=interp_score.sum(), inputs=interp,
                create_graph=True, retain_graph=True, only_inputs=True,
            )[0]
            gp = ((grad.norm(2, dim=1) - 1.0) ** 2).mean()
            loss_c = fake_score.mean() - real_score.mean() + lambda_gp * gp
            opt_c.zero_grad(set_to_none=True)
            loss_c.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
            opt_c.step()
            c_losses.append(float(loss_c.detach().cpu()))

        idx = _balanced_indices(owners, batch_size, rng)
        real = torch.as_tensor(windows[idx], device=dev)
        cond = torch.as_tensor(conditions[idx], device=dev)
        z = torch.randn(batch_size, seq_len, noise_dim, device=dev)
        fake = gen(z, cond)
        adv = -critic(fake, cond).mean()
        acf_loss, diff_loss = _temporal_auxiliary_loss(real, fake)
        loss_g = adv + lambda_acf * acf_loss + lambda_diff * diff_loss
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        nn.utils.clip_grad_norm_(gen.parameters(), 5.0)
        opt_g.step()

        with torch.no_grad():
            for p_ema, p in zip(ema_gen.parameters(), gen.parameters()):
                p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)

        if step == 1 or step % max(1, updates // 10) == 0 or step == updates:
            losses.append({
                "step": step,
                "critic_loss": float(np.mean(c_losses)),
                "generator_loss": float(loss_g.detach().cpu()),
                "acf_loss": float(acf_loss.detach().cpu()),
                "diff_loss": float(diff_loss.detach().cpu()),
            })
            print(
                f"[FGAN seed={seed}] update {step}/{updates} "
                f"critic={np.mean(c_losses):.4f} generator={float(loss_g.detach().cpu()):.4f}",
                flush=True,
            )

    return ema_gen, {
        "updates": updates, "batch_size": batch_size, "critic_steps": critic_steps,
        "noise_dim": noise_dim, "width": width, "lambda_gp": lambda_gp,
        "lambda_acf": lambda_acf, "lambda_diff": lambda_diff,
        "ema_decay": ema_decay, "seed": seed, "device": str(dev),
        "architecture": "conditional_residual_1d_cnn",
        "loss_log": losses,
    }


@torch.no_grad()
def generate_synthetic(
    generator: ConditionalGenerator,
    conditions: np.ndarray,
    owners: np.ndarray,
    n_samples: int,
    seed: int = 123,
    device: str = "auto",
    batch_size: int = 512,
) -> np.ndarray:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    generator = generator.to(dev).eval()
    rng = np.random.default_rng(seed)
    # A local torch generator makes the sampled noise reproducible without
    # disturbing the global RNG state used by later predictor training.
    torch_rng = torch.Generator(device=dev)
    torch_rng.manual_seed(int(seed))
    owners = np.asarray(owners, dtype=np.int64)
    unique = np.unique(owners)
    owner_windows = {int(o): np.flatnonzero(owners == o) for o in unique}
    chosen_owners = rng.choice(unique, size=n_samples, replace=True)
    chosen_idx = np.asarray([rng.choice(owner_windows[int(o)]) for o in chosen_owners])
    cond_all = torch.as_tensor(np.asarray(conditions, dtype=np.float32), device=dev)
    outputs = []
    for start in range(0, n_samples, batch_size):
        idx = chosen_idx[start : start + batch_size]
        cond = cond_all[idx]
        z = torch.randn(len(idx), generator.seq_len, generator.noise_dim,
                        device=dev, generator=torch_rng)
        outputs.append(generator(z, cond).cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32)


def save_generator(path: str | Path, generator: ConditionalGenerator, config: dict, condition_meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "generator_state_dict": generator.cpu().state_dict(),
        "model_config": {
            "seq_len": generator.seq_len,
            "noise_dim": generator.noise_dim,
            "cond_dim": generator.cond_dim,
            "width": generator.width,
        },
        "training_config": config,
        "condition_meta": condition_meta,
    }, path)
