from __future__ import annotations

import argparse
import sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forecastgen.experiment import run_final_evaluation


def ints(text: str):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser(description="Run the frozen protocol once on the untouched M3 outer horizon.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--selected-alpha", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="101,102,103,104,105,106,107,108,109,110")
    ap.add_argument("--gan-updates", type=int, default=1800)
    ap.add_argument("--gan-batch-size", type=int, default=64)
    ap.add_argument("--critic-steps", type=int, default=3)
    ap.add_argument("--gan-width", type=int, default=64)
    ap.add_argument("--predictor-updates", type=int, default=500)
    ap.add_argument("--predictor-batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--reuse-fgan-checkpoints", default=None, help="Optional directory with full-development FGAN seed checkpoints.")
    ap.add_argument("--resume-existing-seed-results", action="store_true", help="Skip final seeds whose per-series CSV is already complete.")
    ap.add_argument("--cpu-threads", type=int, default=1, help="Limit CPU threads for small-batch model efficiency.")
    args = ap.parse_args()
    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    run_final_evaluation(
        args.dataset, args.selected_alpha, args.out, seeds=ints(args.seeds),
        gan_updates=args.gan_updates, gan_batch_size=args.gan_batch_size,
        critic_steps=args.critic_steps, gan_width=args.gan_width,
        predictor_updates=args.predictor_updates, predictor_batch_size=args.predictor_batch_size,
        device=args.device, reuse_fgan_checkpoint_dir=args.reuse_fgan_checkpoints,
        resume_existing_seed_results=args.resume_existing_seed_results,
    )


if __name__ == "__main__":
    main()
