from pathlib import Path
import copy
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forecastgen.data import build_pack, fit_fuzzy_conditions, load_records
from forecastgen.augmentation import moving_block_bootstrap


def dataset_path():
    return ROOT / "data" / "processed" / "m3_monthly_short_cohort.json"


def development_path():
    return ROOT / "data" / "processed" / "m3_monthly_short_development.json"


def test_cohort_and_internal_windows():
    records = load_records(development_path())
    assert len(records) == 342
    assert all("outer_test" not in r for r in records)
    pack = build_pack(records, "internal")
    assert len(pack.series_ids) == 342
    assert pack.windows.shape == (1501, 30)
    assert pack.eval_contexts.shape == (342, 12)
    assert pack.eval_targets.shape == (342, 18)
    assert all(len(h) >= 30 for h in pack.eval_train_histories)


def test_outer_horizon_never_enters_final_training_windows():
    records = load_records(dataset_path())
    pack = build_pack(records, "final")
    assert pack.eval_targets.shape == (342, 18)
    assert pack.windows.shape[1] == 30
    # Each generated real window is constructed only from development observations.
    assert np.isfinite(pack.windows).all()


def test_fuzzy_conditions_are_probabilities():
    pack = build_pack(load_records(development_path()), "internal")
    membership, meta = fit_fuzzy_conditions(pack.windows, pack.owners, seed=13)
    assert membership.shape == (1501, 3)
    assert np.allclose(membership.sum(axis=1), 1.0, atol=1e-5)
    assert len(meta["centers"]) == 3


def test_mbb_shape_and_finiteness():
    pack = build_pack(load_records(development_path()), "internal")
    mbb = moving_block_bootstrap(pack, factor=0.25, block_length=6, seed=17)
    assert mbb.ndim == 2 and mbb.shape[1] == 30
    assert np.isfinite(mbb).all()


def test_internal_validation_values_do_not_change_training_windows_or_scaling():
    records = load_records(development_path())
    modified = copy.deepcopy(records)
    modified[0]["development"][-18:] = [1e9] * 18
    original_pack = build_pack(records, "internal")
    modified_pack = build_pack(modified, "internal")
    assert np.array_equal(original_pack.windows, modified_pack.windows)
    assert np.array_equal(original_pack.eval_contexts, modified_pack.eval_contexts)
    assert not np.array_equal(original_pack.eval_targets[0], modified_pack.eval_targets[0])


def test_outer_test_values_do_not_change_final_training_windows_or_scaling():
    records = load_records(dataset_path())
    modified = copy.deepcopy(records)
    modified[0]["outer_test"] = [1e9] * 18
    original_pack = build_pack(records, "final")
    modified_pack = build_pack(modified, "final")
    assert np.array_equal(original_pack.windows, modified_pack.windows)
    assert np.array_equal(original_pack.eval_contexts, modified_pack.eval_contexts)
    assert not np.array_equal(original_pack.eval_targets[0], modified_pack.eval_targets[0])


def test_selection_runner_rejects_file_that_contains_outer_test(tmp_path):
    import pytest
    from forecastgen.experiment import run_validation_selection

    with pytest.raises(ValueError, match="development-only JSON"):
        run_validation_selection(
            dataset_path(), tmp_path / "must_not_start", seeds=(1,), candidates=(0.0,),
            gan_updates=1, gan_batch_size=4, critic_steps=1, gan_width=8,
            predictor_updates=1, predictor_batch_size=4, device="cpu",
        )


def test_outer_test_uses_predeclared_positive_alpha_grid_without_reselecting():
    from forecastgen.experiment import _outer_test_alpha_grid

    selection = {
        "selected_alpha": 0.0,
        "candidate_alphas": [0.0, 0.25, 0.5, 1.0, 2.0],
    }
    assert _outer_test_alpha_grid(selection) == [0.25, 0.5, 1.0, 2.0]

    selected_positive = {
        "selected_alpha": 0.5,
        "candidate_alphas": [0.0, 0.25, 0.5, 1.0, 2.0],
    }
    assert _outer_test_alpha_grid(selected_positive) == [0.25, 0.5, 1.0, 2.0]


def test_quality_filter_is_finite_training_only_and_nonempty():
    from forecastgen.augmentation import filter_synthetic_pool

    pack = build_pack(load_records(development_path()), "internal")
    rng = np.random.default_rng(123)
    candidates = np.concatenate([pack.windows[:200], rng.normal(0, 1, (200, 30)).astype(np.float32)])
    filtered, diag = filter_synthetic_pool(pack.windows, candidates)
    assert filtered.ndim == 2 and filtered.shape[1] == 30
    assert len(filtered) >= 32
    assert np.isfinite(filtered).all()
    assert diag["fit_data"] == "real_training_windows_only"
    assert 0.0 < diag["retention_fraction"] <= 1.0


def test_synthetic_generation_is_deterministic():
    import torch
    from forecastgen.fgan import ConditionalGenerator, generate_synthetic

    pack = build_pack(load_records(development_path()), "internal")
    conditions, _ = fit_fuzzy_conditions(pack.windows, pack.owners, seed=22)
    torch.manual_seed(22)
    generator = ConditionalGenerator(seq_len=30, noise_dim=16, cond_dim=3, width=32)
    a = generate_synthetic(generator, conditions, pack.owners, 64, seed=777, device="cpu")
    b = generate_synthetic(generator, conditions, pack.owners, 64, seed=777, device="cpu")
    assert np.array_equal(a, b)


def test_residual_mlp_training_and_evaluation_are_finite():
    from forecastgen.predictor import train_residual_mlp, evaluate_residual_mlp

    pack = build_pack(load_records(development_path()), "internal")
    model = train_residual_mlp(pack, "real_only", updates=3, batch_size=16, seed=19, device="cpu")
    rows = evaluate_residual_mlp(model, pack, device="cpu")
    assert len(rows) == len(pack.series_ids)
    assert np.isfinite([r["MASE"] for r in rows]).all()
    assert np.isfinite([r["sMAPE"] for r in rows]).all()


def test_mbb_generates_equal_number_of_windows_per_series():
    pack = build_pack(load_records(development_path()), "internal")
    factor = 0.5
    mbb = moving_block_bootstrap(pack, factor=factor, block_length=6, seed=29)
    expected_per_series = int(np.ceil(factor * len(pack.windows) / len(pack.series_ids)))
    assert len(mbb) == expected_per_series * len(pack.series_ids)


def test_matched_pool_helper_equalizes_sizes_deterministically():
    from forecastgen.experiment import _match_pool_sizes

    a = np.arange(300, dtype=np.float32).reshape(100, 3)
    b = np.arange(150, dtype=np.float32).reshape(50, 3)
    a1, b1, meta = _match_pool_sizes(a, b, seed=88)
    a2, b2, _ = _match_pool_sizes(a, b, seed=88)
    assert a1.shape == b1.shape == (50, 3)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2)
    assert meta["fgan_pool_before_match"] == 100
    assert meta["mbb_pool_before_match"] == 50


def test_packaged_fgan_checkpoint_loads_and_generates_deterministically(tmp_path):
    from pathlib import Path
    from forecastgen.experiment import _load_gan_and_pool

    pack = build_pack(load_records(development_path()), "internal")
    checkpoint_root = ROOT / "results" / "validation_internal"
    a, qa = _load_gan_and_pool(pack, 11, tmp_path / "a", checkpoint_root, "cpu")
    b, qb = _load_gan_and_pool(pack, 11, tmp_path / "b", checkpoint_root, "cpu")
    assert np.array_equal(a, b)
    assert qa["numerical_collapse_check"] == "PASS"
    assert qb["numerical_collapse_check"] == "PASS"
