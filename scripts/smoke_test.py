from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forecastgen.data import build_pack, fit_fuzzy_conditions, load_records
from forecastgen.fgan import generate_synthetic, train_fgan
from forecastgen.augmentation import filter_synthetic_pool, moving_block_bootstrap
from forecastgen.predictor import train_residual_mlp, evaluate_residual_mlp


def main(dataset: str):
    records = load_records(dataset)
    pack = build_pack(records, "internal")
    print("internal pack:", pack.windows.shape, "series:", len(pack.series_ids))
    cond, meta = fit_fuzzy_conditions(pack.windows, pack.owners, seed=7)
    gen, gan_meta = train_fgan(pack.windows, pack.owners, cond, updates=2, batch_size=16,
                               critic_steps=1, width=32, seed=7, device="cpu")
    syn = generate_synthetic(gen, cond, pack.owners, n_samples=128, seed=8, device="cpu")
    print("synthetic pool:", syn.shape, "condition dimension:", cond.shape[1])
    mbb = moving_block_bootstrap(pack, factor=0.1, block_length=6, seed=9)
    print("MBB pool:", mbb.shape)
    # A two-update GAN is intentionally too undertrained for a meaningful quality
    # filter smoke check. Exercise the filter on a sufficiently large MBB pool.
    mbb_filter_source = moving_block_bootstrap(pack, factor=2.0, block_length=6, seed=10)
    syn_filtered, filter_meta = filter_synthetic_pool(pack.windows, mbb_filter_source)
    print("filtered MBB smoke pool:", syn_filtered.shape, "retention:", round(filter_meta["retention_fraction"], 3))
    model = train_residual_mlp(pack, "real_only", updates=2, batch_size=16, seed=10, device="cpu")
    rows = evaluate_residual_mlp(model, pack, device="cpu")
    print("ResidualMLP validation rows:", len(rows), "sample:", rows[0])
    model_mix = train_residual_mlp(pack, "real_plus", synthetic=syn_filtered, alpha=0.5,
                                   updates=2, batch_size=16, seed=10, device="cpu")
    print("mixed arm output rows:", len(evaluate_residual_mlp(model_mix, pack, device="cpu")))
    print("SMOKE TEST PASS")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/smoke_test.py <cohort_json>")
    main(sys.argv[1])
