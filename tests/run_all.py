"""Zero-dependency test runner for pymisha_nn (works with or without pytest)."""

from __future__ import annotations

import sys
import time
import traceback

import torch

import pymisha as pm
import pymisha_nn as pmnn


def run_suite() -> int:
    import test_cuthead_mm10 as t_mm10
    import test_unit_synthetic as t_unit

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running pymisha_nn verification suite on device={dev!r}")

    unit_tests = [
        t_unit.test_seq_cnn_parity_and_shared_cache,
        t_unit.test_boundary_zero_padding,
        t_unit.test_rc_average_and_swap_pairs,
        t_unit.test_gvtrack_iterator_shifts,
        t_unit.test_tiled_vs_window_exact_parity,
        t_unit.test_stitched_window_crop_and_linear_exact_parity,
        t_unit.test_stitched_chunk_invariance_across_chrom_boundaries,
        t_unit.test_track_input_cnn_parity,
        t_unit.test_all_pymisha_verbs,
        t_unit.test_user_python_vars_in_expressions_after_install,
        t_unit.test_gextract_variants_explicit_and_ism,
        t_unit.test_active_head_filtering_cache_cleanup_and_multitasking,
        t_unit.test_validation_and_gvtrack_filter_rejection,
        t_unit.test_cherimoya_multigroup_signal_groups_mapping,
        t_unit.test_gtrack_create_from_model_multihead,
    ]

    passed = 0
    failed = 0

    print("\n================ UNIT TESTS (example DB) ================")
    for fn in unit_tests:
        pm.gdb_init_examples()
        pm.gvtrack_clear()
        pmnn.clear_model_cache()
        pmnn.invalidate_chrom_size_cache()
        pmnn.install(pm)
        t0 = time.perf_counter()
        try:
            fn(dev)
            dt = time.perf_counter() - t0
            print(f"PASS  {fn.__name__} ({dt:.2f}s)")
            passed += 1
        except Exception:
            dt = time.perf_counter() - t0
            print(f"FAIL  {fn.__name__} ({dt:.2f}s)")
            traceback.print_exc()
            failed += 1
        finally:
            pm.gvtrack_clear()
            pmnn.clear_model_cache()

    print("\n=========== REAL MAMMALIAN TESTS (CutHeadV4 + mm10) ===========")
    pm.gsetroot(t_mm10.MM10_DB)
    pm.CONFIG["multitasking"] = False
    pm.CONFIG["max_data_size"] = 50_000_000
    pmnn.invalidate_chrom_size_cache()
    pmnn.install(pm)
    peaks = t_mm10._load_klf5_test_peaks()

    mm10_tests = [
        t_mm10.test_cuthead_v43_exact_parity_and_shared_cache,
        t_mm10.test_cuthead_v43_live_biological_correlation_and_verbs,
        t_mm10.test_cuthead_v43_tiled_vs_window_parity_and_benchmark,
        t_mm10.test_cuthead_v43_gextract_variants_ism,
        t_mm10.test_cuthead_multicond_and_cherimoya,
        t_mm10.test_cuthead_v43_stitched_parity_and_1mb_benchmark,
        t_mm10.test_cuthead_v43_stitched_chunk_invariance_and_variants,
        t_mm10.test_cuthead_exact_ema_ar_dlbd,
    ]

    for fn in mm10_tests:
        t0 = time.perf_counter()
        try:
            fn(pm, peaks, dev)
            dt = time.perf_counter() - t0
            print(f"PASS  {fn.__name__} ({dt:.2f}s)")
            passed += 1
        except Exception:
            dt = time.perf_counter() - t0
            print(f"FAIL  {fn.__name__} ({dt:.2f}s)")
            traceback.print_exc()
            failed += 1
        finally:
            pm.gvtrack_clear()
            pmnn.clear_model_cache()

    print(f"\n================ SUMMARY: {passed} passed, {failed} failed ================")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(run_suite())
