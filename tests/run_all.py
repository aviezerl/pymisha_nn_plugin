"""Zero-dependency test runner for pymisha_nn (works with or without pytest)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import traceback

import torch

import pymisha as pm
import pymisha_nn as pmnn


def _is_skip_exception(exc: BaseException) -> str | None:
    try:
        import _pytest.outcomes as _po  # type: ignore[import-not-found]

        if isinstance(exc, _po.Skipped):
            return str(exc)
    except Exception:
        pass
    if isinstance(exc, RuntimeError) and str(exc).startswith("SKIP: "):
        return str(exc)[len("SKIP: "):]
    return None


def _log_environment() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    try:
        import cherimoya
        cheri_ver = getattr(cherimoya, "__version__", "unknown")
    except Exception:
        cheri_ver = "not-installed"
    vplot_info = "not-checked"
    vplot_dir = "/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/vplot2d"
    if os.path.isdir(vplot_dir):
        try:
            rev = subprocess.check_output(
                ["git", "-C", vplot_dir, "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            dirty = bool(
                subprocess.check_output(
                    ["git", "-C", vplot_dir, "status", "--porcelain"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
            )
            vplot_info = f"{rev}{'+dirty' if dirty else ''}"
        except Exception:
            vplot_info = "present"
    print(
        f"Running pymisha_nn {pmnn.__version__} verification suite "
        f"(device={dev!r}, gpu={gpu!r}, torch={torch.__version__}, "
        f"pymisha={getattr(pm, '__version__', 'unknown')}, "
        f"cherimoya={cheri_ver}, vplot2d={vplot_info})"
    )


def run_suite(*, unit_only: bool = False) -> int:
    import test_unit_synthetic as t_unit

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _log_environment()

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
        # Review regression & invariance tests
        t_unit.test_materialize_safety_rollback_and_cross_db,
        t_unit.test_column_independence_and_invariance_matrix,
        t_unit.test_cherimoya_rc_strand_swap_and_safe_checkpoint,
        t_unit.test_reduction_edge_cases,
        t_unit.test_odd_output_linear_stitch_and_nonunit_bins,
        t_unit.test_reused_track_runner_geometry_and_valid_conv_tiling,
        t_unit.test_registration_validation_and_atomic_multihead,
        t_unit.test_variants_import_order_and_exact_default_reach,
        t_unit.test_collapsed_shifted_intervals_and_2d_dim_projection,
        t_unit.test_synthetic_cuthead_v4_contracts,
        t_unit.test_hotpath_chrom_sizes_no_gdb_info_reread,
        t_unit.test_pymisha_030_gpu_verbs_and_gextract_torch,
        t_unit.test_pymisha_030_gtrack_writer_and_fasta_gsetroot,
        t_unit.test_pymisha_030_namespace_and_gwith_vtracks,
    ]

    passed = 0
    skipped = 0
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
        except BaseException as exc:
            dt = time.perf_counter() - t0
            skip_msg = _is_skip_exception(exc)
            if skip_msg is not None:
                print(f"SKIP  {fn.__name__} ({dt:.2f}s): {skip_msg}")
                skipped += 1
            elif isinstance(exc, Exception):
                print(f"FAIL  {fn.__name__} ({dt:.2f}s)")
                traceback.print_exc()
                failed += 1
            else:
                raise
        finally:
            pm.gvtrack_clear()
            pmnn.clear_model_cache()

    if not unit_only:
        import test_cuthead_mm10 as t_mm10

        print("\n=========== REAL MAMMALIAN TESTS (CutHeadV4 + mm10) ===========")
        if not os.path.isdir(t_mm10.MM10_DB):
            print(f"SKIP  mm10 integration suite: DB not found at {t_mm10.MM10_DB}")
            skipped += 1
        else:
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
                except BaseException as exc:
                    dt = time.perf_counter() - t0
                    skip_msg = _is_skip_exception(exc)
                    if skip_msg is not None:
                        print(f"SKIP  {fn.__name__} ({dt:.2f}s): {skip_msg}")
                        skipped += 1
                    elif isinstance(exc, Exception):
                        print(f"FAIL  {fn.__name__} ({dt:.2f}s)")
                        traceback.print_exc()
                        failed += 1
                    else:
                        raise
                finally:
                    pm.gvtrack_clear()
                    pmnn.clear_model_cache()

    print(
        f"\n================ SUMMARY: {passed} passed, {skipped} skipped, {failed} failed ================"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run pymisha_nn verification suite.")
    parser.add_argument("--unit-only", action="store_true", help="Run only portable synthetic unit tests")
    cli_args = parser.parse_args()
    sys.exit(run_suite(unit_only=cli_args.unit_only))
