from __future__ import annotations

import argparse
import sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forecastgen.experiment import run_validation_selection


def ints(text: str):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def floats(text: str):
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser(description="Select FGAN synthetic augmentation ratio using internal validation only.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="11,29,47")
    ap.add_argument("--alphas", default="0,0.25,0.5,1,2")
    ap.add_argument("--gan-updates", type=int, default=1600)
    ap.add_argument("--gan-batch-size", type=int, default=64)
    ap.add_argument("--critic-steps", type=int, default=3)
    ap.add_argument("--gan-width", type=int, default=64)
    ap.add_argument("--predictor-updates", type=int, default=400)
    ap.add_argument("--predictor-batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cpu-threads", type=int, default=1, help="Limit CPU threads for small-batch model efficiency.")
    ap.add_argument("--reuse-fgan-checkpoints", default=None, help="Directory containing seed_<n>/checkpoints/fgan_seed_<n>.pt; skips retraining FGAN.")
    ap.add_argument("--resume-existing-seed-results", action="store_true", help="Reuse completed per-seed CSVs in --out and aggregate them without retraining.")
    args = ap.parse_args()
    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    run_validation_selection(
        args.dataset, args.out, seeds=ints(args.seeds), candidates=floats(args.alphas),
        gan_updates=args.gan_updates, gan_batch_size=args.gan_batch_size,
        critic_steps=args.critic_steps, gan_width=args.gan_width,
        predictor_updates=args.predictor_updates, predictor_batch_size=args.predictor_batch_size,
        device=args.device, reuse_fgan_checkpoint_dir=args.reuse_fgan_checkpoints,
        resume_existing_seed_results=args.resume_existing_seed_results,
    )


if __name__ == "__main__":
    main()
