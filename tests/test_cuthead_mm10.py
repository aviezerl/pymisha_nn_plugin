"""End-to-end GPU verification & benchmark of pymisha_nn on real mammalian models.

Strictly READ-ONLY on ~/mm10 (never writes tracks or intervals to ~/mm10).

Models tested:
1. CutHeadV4.3 single-TF biophysical CNN:
   KLF5FULL_v4_3_K64_s0/best.pt
2. CutHeadV4.4 (coop=True) & CutHeadV4.2 (nuc=True):
   KLF5FULL_v4_4_coop_s0/KLF5FULL_v4_4_coop.best.pt & KLF5FULL_v4_2_K64_nuc_s0/best.pt
3. Cherimoya 0.3.1 1D CNN:
   KLF5FULL_pooled.torch

Verifies:
- Exact numerical parity vs CutHeadV4.predict_tracks(ohe) across 7 heads
- Shared-pass GPU cache (7 heads over 128 peaks -> 1 forward pass)
- Live biological correlation via pm.gcor against real KLF5FULL ChEC-seq in ~/mm10
- Live gscreen / gsummary / gquantiles on CutHeadV4 biophysical tracks (G, P_motif, O)
- Tiled vs Window numerical parity AND throughput benchmark on a 100 kb chr3 locus
- Live GPU variant scoring / ISM via pm.gextract_variants on a top KLF5 generator site
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

try:
    import pytest
except ImportError:  # pragma: no cover
    class _DummyPytest:
        @staticmethod
        def fixture(*args, **kwargs):
            return lambda fn: fn

        @staticmethod
        def skip(msg: str) -> None:
            raise RuntimeError(f"SKIP: {msg}")

    pytest = _DummyPytest()  # type: ignore[assignment]

import pymisha as pm
import pymisha_nn as pmnn

MM10_DB = "/home/labs/barkailab/vovam/mm10"
VPLOT_DIR = "/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/vplot2d"
KLF5_V43_CKPT = os.path.join(VPLOT_DIR, "models/KLF5FULL_v4_3_K64_s0/best.pt")
KLF5_V44_COOP_CKPT = os.path.join(VPLOT_DIR, "models/KLF5FULL_v4_4_coop_s0/KLF5FULL_v4_4_coop.best.pt")
KLF5_V42_NUC_CKPT = os.path.join(VPLOT_DIR, "models/KLF5FULL_v4_2_K64_nuc_s0/best.pt")
KLF5_EVAL_NPZ = os.path.join(VPLOT_DIR, "data/KLF5FULL_own_eval.npz")
KLF5_POOLED_NPZ = os.path.join(VPLOT_DIR, "data/KLF5FULL_pooled.npz")
KLF5_NEGS_NPZ = os.path.join(VPLOT_DIR, "data/KLF5FULL_negatives.npz")
KLF5_CHERI_CKPT = (
    "/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/"
    "cheri031/pooled/KLF5FULL_pooled/KLF5FULL_pooled.torch"
)
AR_DLBD_CKPT = "/home/labs/barkailab/vovam/runs/AR_dLBD/model/AR_dLBD.best.pt"
AR_DLBD_PEAKS_NPZ = "/home/labs/barkailab/vovam/runs/AR_dLBD/data/AR_dLBD_peaks.npz"
OBS_KLF5_TRACK = "nmumg.chec.klf.bw20bin.repeats.klf5full_1"


@pytest.fixture(scope="module")
def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def mm10_session():
    if not os.path.isdir(MM10_DB):
        pytest.skip(f"mm10 misha DB not found at {MM10_DB}")
    pm.gsetroot(MM10_DB)
    pm.CONFIG["multitasking"] = False
    pm.CONFIG["max_data_size"] = 50_000_000
    pmnn.install(pm)
    yield pm
    pm.gvtrack_clear()
    pmnn.clear_model_cache()


def _load_klf5_test_peaks() -> pd.DataFrame:
    """Load held-out chr1/chr3/chr6 KLF5FULL test peaks as 300 bp centered intervals."""
    if not os.path.exists(KLF5_EVAL_NPZ):
        pytest.skip(f"Missing {KLF5_EVAL_NPZ}")
    d = np.load(KLF5_EVAL_NPZ, allow_pickle=True)
    chroms = np.asarray(d["chroms"]).astype(str)
    mids = np.asarray(d["mids"], dtype=np.int64)
    keep = np.isin(chroms, ["chr1", "chr3", "chr6"])
    chroms = chroms[keep]
    mids = mids[keep]
    # Pick 128 evenly spaced held-out peaks across chr1/chr3/chr6
    step = max(1, len(mids) // 128)
    idx = np.arange(0, len(mids), step)[:128]
    return pd.DataFrame({
        "chrom": chroms[idx],
        "start": mids[idx] - 150,
        "end":   mids[idx] + 150,
    }).reset_index(drop=True)


@pytest.fixture(scope="module")
def klf5_test_peaks() -> pd.DataFrame:
    return _load_klf5_test_peaks()


def test_cuthead_v43_exact_parity_and_shared_cache(mm10_session, klf5_test_peaks, device):
    if not os.path.exists(KLF5_V43_CKPT):
        pytest.skip(f"Checkpoint not found: {KLF5_V43_CKPT}")

    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    inv_heads = ("log1p_count", "G", "P_motif", "O", "A")
    runner, vnames = pmnn.gvtrack_create_cuthead(
        "klf5",
        KLF5_V43_CKPT,
        heads=inv_heads,
        device=device,
        batch_size=128,
        tiled=False,
    )
    assert runner.fixed_bias_mean is None

    runner.reset_stats()
    df = pm.gextract(
        vnames,
        intervals=klf5_test_peaks,
        iterator=klf5_test_peaks,
        colnames=list(inv_heads),
        progress=False,
    )
    assert df is not None and len(df) == len(klf5_test_peaks)
    # 128 peaks, batch_size=128, 5 invariant heads -> EXACTLY 1 forward pass!
    assert runner.n_forward_passes == 1, f"Expected 1 shared GPU pass, got {runner.n_forward_passes}"

    df_ord = df.sort_values("intervalID").reset_index(drop=True)

    # Independent direct call to CutHeadV4.predict_tracks on the exact same windows
    mids = (klf5_test_peaks["start"].to_numpy() + klf5_test_peaks["end"].to_numpy()) // 2
    ohe = pmnn.extract_seq_windows_onehot(
        pm, klf5_test_peaks["chrom"].to_numpy(), mids - 1057, 2114
    )
    ref = runner.model.predict_tracks(ohe, c=0)

    # 300 bp peak around center maps to [350:650] of the 1000 bp output window.
    np.testing.assert_allclose(df_ord["log1p_count"].to_numpy(), ref["log1p_count"], rtol=1e-5, atol=1e-5)
    for h in ("G", "P_motif", "O", "A"):
        ref_mean = ref[h][:, 350:650].mean(axis=1)
        np.testing.assert_allclose(df_ord[h].to_numpy(), ref_mean, rtol=1e-5, atol=1e-5)

    # Legacy bias_center_mode="batch" checkpoint MUST refuse ALL 6 bias-centered heads when bias_center=None
    for bh in ("log_beta_L", "log_beta_R", "lam_int", "prob_left", "prob_right", "log_phys_rate"):
        raised_reg = False
        try:
            pmnn.gvtrack_create_cuthead("bad_bc", runner.model, heads=(bh,), device=device)
        except ValueError:
            raised_reg = True
        assert raised_reg, f"Expected ValueError registering {bh!r} with bias_center=None on legacy ckpt"

        raised_pred = False
        try:
            runner.predict_windows(ohe[:2], [bh])
        except ValueError:
            raised_pred = True
        assert raised_pred, f"Expected ValueError predicting {bh!r} with bias_center=None on legacy ckpt"

    # Passing bias_center="auto" must raise ValueError with removal hint
    try:
        pmnn.CutHeadV4Runner(runner.model, bias_center="auto", device=device)
        assert False, "Expected ValueError for removed bias_center='auto'"
    except ValueError as exc:
        assert "removed" in str(exc)

    # Passing bias_center= together with an existing CutHeadV4Runner must raise ValueError (not silently ignore)
    try:
        pmnn.gvtrack_create_cuthead("bad_runner_bc", runner, heads=("G",), bias_center=-0.65)
        assert False, "Expected ValueError when passing bias_center alongside an existing runner"
    except ValueError:
        pass

    # Calibrate deterministic training-mix bias_center using the checkpoint's training peaks + negatives.
    # Also verify calibrating an existing CUDA runner with device="cpu" does NOT break the CUDA runner!
    bc_cpu = pmnn.calibrate_cuthead_bias_center(
        runner,
        KLF5_POOLED_NPZ,
        KLF5_NEGS_NPZ,
        negative_ratio=0.25,
        jitter=500,
        n_peaks=128,
        seed=0,
        device="cpu",
    )
    assert np.isfinite(bc_cpu)
    _ = runner.predict_windows(ohe[:2], ["G"])  # runner must still run cleanly on its original device!

    bc = pmnn.calibrate_cuthead_bias_center(
        runner.model,
        KLF5_POOLED_NPZ,
        KLF5_NEGS_NPZ,
        negative_ratio=0.25,
        jitter=500,
        n_peaks=2048,
        seed=0,
        device=device,
    )
    assert np.isfinite(bc)

    # Numeric scalar coercion: np.float32, np.int64, and 0-d np.ndarray must all be accepted
    for scalar_bc in (np.float32(bc), np.array(bc, dtype=np.float32), np.int64(0)):
        r_tmp = pmnn.CutHeadV4Runner(runner.model, bias_center=scalar_bc, device=device)
        assert np.isclose(r_tmp.fixed_bias_mean, float(scalar_bc), atol=1e-6)

    r_cal = pmnn.CutHeadV4Runner(runner.model, bias_center=bc, device=device)
    assert r_cal.fixed_bias_mean == bc

    # Batch-independence check across peak batch vs bg batch vs single-locus padded query
    from pymisha_nn.engine import _predict_windows_padded

    ohe_bg = pmnn.extract_seq_windows_onehot(
        pm, klf5_test_peaks["chrom"].to_numpy(), mids + 15_000 - 1057, 2114
    )
    bheads = ["log_beta_L", "lam_int", "prob_left", "prob_right", "log_phys_rate"]
    o_pk = r_cal.predict_windows(ohe[:128], bheads)
    o_bg = r_cal.predict_windows(np.concatenate([ohe[:1], ohe_bg[:127]], axis=0), bheads)
    o_one = _predict_windows_padded(r_cal, ohe[:1], bheads, batch_size=128, rc_average=False)
    for h in bheads:
        dab = float(np.max(np.abs(o_pk[h][0] - o_bg[h][0])))
        dac = float(np.max(np.abs(o_pk[h][0] - o_one[h][0])))
        tol_bg = 1e-5 if h == "log_beta_L" else 1e-4
        tol_one = 1e-5 if h == "log_beta_L" else 5e-3
        assert dab < tol_bg, f"Batch dependence on {h}: peak-vs-bg diff={dab:.3e}"
        assert dac < tol_one, f"Single-locus dependence on {h}: peak-vs-padded1 diff={dac:.3e}"

    # Verify training-mix calibration against an independent training-like 4:1 batch (different seed!)
    rng = np.random.default_rng(999)
    dp = np.load(KLF5_POOLED_NPZ, allow_pickle=True)
    dn = np.load(KLF5_NEGS_NPZ, allow_pickle=True)
    p_idx = rng.choice(len(dp["mids"]), size=102, replace=False)
    n_idx = rng.choice(len(dn["mids"]), size=26, replace=False)
    p_jit = rng.integers(-500, 501, size=102)
    tr_ch = np.concatenate([dp["chroms"][p_idx].astype(str), dn["chroms"][n_idx].astype(str)]).astype(object)
    tr_st = np.concatenate([dp["mids"][p_idx].astype(np.int64) + p_jit, dn["mids"][n_idx].astype(np.int64)]) - 1057
    x_tr = pmnn.extract_seq_windows_onehot(pm, tr_ch, tr_st, 2114)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r_batch = pmnn.CutHeadV4Runner(runner.model, bias_center="batch", device=device)
    o_cal_tr = r_cal.predict_windows(x_tr, ["lam_int", "log_phys_rate"])
    o_batch_tr = r_batch.predict_windows(x_tr, ["lam_int", "log_phys_rate"])
    tr_ratio = float(np.median(o_cal_tr["lam_int"] / np.maximum(o_batch_tr["lam_int"], 1e-12)))
    tr_dlpr = float(np.median(o_cal_tr["log_phys_rate"] - o_batch_tr["log_phys_rate"]))
    print(
        f"\n[PARITY + TRAINING CALIB OK] CutHeadV4.3 (bias_center={bc:+.4f}): "
        f"training-like 4:1 batch lam_int ratio={tr_ratio:.3f}, dlog_phys_rate={tr_dlpr:+.3f}"
    )
    assert 0.94 <= tr_ratio <= 1.06, f"Calibrated bias_center off on training batch: ratio={tr_ratio:.3f}"
    assert abs(tr_dlpr) < 0.10, f"Calibrated bias_center off on training batch: dlog_phys_rate={tr_dlpr:+.3f}"

    # Explicit legacy bias_center="batch" reproduces predict_tracks() on log_beta_L & prob_left
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _, vnames_leg = pmnn.gvtrack_create_cuthead(
            "klf5_leg",
            runner.model,
            heads=("log_beta_L", "prob_left"),
            bias_center="batch",
            device=device,
            batch_size=128,
            tiled=False,
        )
    assert any(issubclass(w.category, RuntimeWarning) for w in rec)
    df_leg = pm.gextract(
        vnames_leg,
        intervals=klf5_test_peaks,
        iterator=klf5_test_peaks,
        colnames=["log_beta_L", "prob_left"],
        progress=False,
    ).sort_values("intervalID").reset_index(drop=True)
    np.testing.assert_allclose(df_leg["log_beta_L"].to_numpy(), ref["log_beta_L"][:, 350:650].mean(axis=1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(df_leg["prob_left"].to_numpy(), ref["prob_2d"].sum(axis=1)[:, 350:650].mean(axis=1), rtol=1e-5, atol=1e-5)


def test_cuthead_v43_live_biological_correlation_and_verbs(mm10_session, klf5_test_peaks, device):
    """Live gcor, gscreen, gsummary, gquantiles against real KLF5FULL ChEC-seq in ~/mm10."""
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    runner, vnames = pmnn.gvtrack_create_cuthead(
        "klf5",
        KLF5_V43_CKPT,
        heads=("log1p_count", "G", "P_motif", "O"),
        device=device,
        batch_size=128,
        tiled=False,
    )
    assert pm.gtrack_exists(OBS_KLF5_TRACK), f"Missing {OBS_KLF5_TRACK} in ~/mm10"
    pm.gvtrack_create("obs_klf5_sum", OBS_KLF5_TRACK, func="sum", sshift=-350, eshift=350)

    # Build combined peaks + flanking background regions to test strong signal ranking
    neg_iv = klf5_test_peaks.assign(
        start=klf5_test_peaks["start"] + 15_000,
        end=klf5_test_peaks["end"] + 15_000,
    )
    neg_iv = pm.gintervals_force_range(neg_iv)
    both = pd.concat([klf5_test_peaks, neg_iv], ignore_index=True)

    cor = pm.gcor(
        "klf5_log1p_count",
        "np.log1p(np.where(np.isnan(obs_klf5_sum), 0, obs_klf5_sum))",
        intervals=both,
        iterator=both,
    )
    r_val = float(np.asarray(cor).ravel()[0])
    print(f"\n[BIO CORR] Live pm.gcor(CutHeadV4.3 log1p_count vs observed KLF5FULL ChEC) = {r_val:.4f} (n={len(both)})")
    assert r_val > 0.65, f"Expected strong positive correlation with observed KLF5FULL ChEC, got {r_val:.4f}"

    # Verify gsummary, gquantiles, gscreen on live CutHeadV4 tracks
    summ = pm.gsummary("klf5_G", intervals=klf5_test_peaks, iterator=klf5_test_peaks)
    assert summ["Total intervals"] == len(klf5_test_peaks) and summ["Max"] > 0.0

    q = pm.gquantiles("klf5_G", percentiles=[0.5, 0.9], intervals=klf5_test_peaks, iterator=klf5_test_peaks)
    q_vals = np.asarray(q, dtype=float).ravel()
    hits = pm.gscreen(f"klf5_G > {q_vals[0]:.6f} & klf5_O > 0.1", intervals=klf5_test_peaks, iterator=klf5_test_peaks)
    assert hits is not None and len(hits) > 0
    print(f"[VERBS OK] gsummary max G={summ['Max']:.4f}, q50/q90=({q_vals[0]:.4f}, {q_vals[1]:.4f}), gscreen hits={len(hits)}")


def test_cuthead_v43_tiled_vs_window_parity_and_benchmark(mm10_session, klf5_test_peaks, device):
    """Verify exact shift-equivariant tiling on backbone-free CutHeadV4 heads,
    tiled='auto' safety for backbone heads (CheriBlock (L,C) LayerNorm), and
    steady-state GPU throughput on 200 kb at 1 bp resolution."""
    pm.gvtrack_clear()
    pmnn.clear_model_cache()

    chr3_peaks = klf5_test_peaks[klf5_test_peaks["chrom"] == "chr3"]
    mid0 = int((chr3_peaks["start"].iloc[0] + chr3_peaks["end"].iloc[0]) // 2)
    s0 = (mid0 - 5000) // 20 * 20
    parity_scope = pd.DataFrame({"chrom": ["chr3"], "start": [s0], "end": [s0 + 10_000]})

    # 1. Strictly shift-equivariant heads: exact parity between window & tiled mode!
    exact_heads = ("G_local", "occ_dna_max", "occ_dna:0", "log_beta_L_raw", "log_beta_R_raw")
    r_win, v_win = pmnn.gvtrack_create_cuthead(
        "ew", KLF5_V43_CKPT, heads=exact_heads, device=device, batch_size=128, tiled=False,
    )
    r_tile, v_tile = pmnn.gvtrack_create_cuthead(
        "et", r_win.model, heads=exact_heads, device=device, batch_size=128, tiled="auto", tile_size=32768,
    )

    # Warmup GPU once before timing
    _ = pm.gextract(v_tile[:1], intervals=parity_scope.assign(end=s0 + 100), iterator=20, progress=False)
    pmnn.clear_model_cache()
    r_win.reset_stats()
    r_tile.reset_stats()

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    df_win = pm.gextract(v_win, intervals=parity_scope, iterator=20, colnames=list(exact_heads), progress=False)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_win = time.perf_counter() - t0

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    df_tile = pm.gextract(v_tile, intervals=parity_scope, iterator=20, colnames=list(exact_heads), progress=False)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_tile = time.perf_counter() - t0

    assert len(df_win) == 500 and len(df_tile) == 500
    assert r_tile.n_tiles_scored == 1 and r_tile.n_forward_passes == 1
    assert r_win.n_forward_passes == 4
    print(f"\n[EXACT TILED vs WINDOW @ 10 kb, 500 bins (20 bp), 5 shift-equivariant heads]")
    print(f"  Window mode: {dt_win*1000:.1f} ms ({r_win.n_forward_passes} passes)")
    print(f"  Tiled  mode: {dt_tile*1000:.1f} ms ({r_tile.n_forward_passes} pass) -> {dt_win / max(dt_tile, 1e-6):.1f}x faster")

    mad_tol = 2e-3 if (device == "cuda" and getattr(torch.backends.cudnn, "allow_tf32", False)) else 1e-4
    for h in exact_heads:
        a = df_win[h].to_numpy()
        b = df_tile[h].to_numpy()
        mad = float(np.max(np.abs(a - b)))
        corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 else 1.0
        print(f"  head={h:<16s}  r={corr:.6f}  max_abs_diff={mad:.2e}")
        assert corr > 0.99999, f"Head {h} tiled vs window corr={corr}"
        assert mad < mad_tol, f"Head {h} tiled vs window max_abs_diff={mad} (tol={mad_tol})"

    # 2. Verify tiled="auto" stays in exact window mode for backbone heads (CheriBlock (L,C) LayerNorm!)
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    r_auto, v_auto = pmnn.gvtrack_create_cuthead(
        "auto_bb", r_win.model, heads=("log1p_count", "O", "G"), device=device, batch_size=64, tiled="auto",
    )
    small_scope = pd.DataFrame({"chrom": ["chr3"], "start": [s0], "end": [s0 + 1000]})
    df_auto = pm.gextract(v_auto, intervals=small_scope, iterator=20, colnames=["cnt", "O", "G"], progress=False)
    assert len(df_auto) == 50
    assert r_auto.n_tiles_scored == 0 and r_auto.n_windows_scored == 50
    print("[SAFETY OK] tiled='auto' kept backbone heads in exact 2114bp window mode (no CheriBlock LayerNorm drift)")

    # 3. Steady-state 1 bp throughput benchmark: 200 kb × 5 exact shift-equivariant heads = 1,000,000 values!
    bench_scope = pd.DataFrame({"chrom": ["chr3"], "start": [s0], "end": [s0 + 200_000]})
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    r_bench, v_bench = pmnn.gvtrack_create_cuthead(
        "b", r_win.model, heads=exact_heads, device=device, tiled="auto", tile_size=32768,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    df_1bp = pm.gextract(v_bench, intervals=bench_scope, iterator=1, colnames=list(exact_heads), progress=False)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_1bp = time.perf_counter() - t0
    assert len(df_1bp) == 200_000
    print(
        f"[THROUGHPUT 1 bp EXACT] 200 kb × 5 heads (1,000,000 values) in "
        f"{dt_1bp:.3f} s ({200_000 / dt_1bp:,.0f} bp/s, {r_bench.n_tiles_scored} tiles)"
    )

    # 4. Warm steady-state window throughput for full CutHeadV4.3 (all 5 biophysical heads across 512 peaks)
    # Build 512 intervals by repeating held-out peaks (distinct coords via small offset)
    p512 = pd.concat([klf5_test_peaks.assign(start=klf5_test_peaks["start"] + k * 2, end=klf5_test_peaks["end"] + k * 2) for k in range(4)], ignore_index=True)
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    r_wbench, v_wbench = pmnn.gvtrack_create_cuthead(
        "wb", r_win.model, heads=("log1p_count", "G", "P_motif", "O", "A"),
        device=device, batch_size=128, tiled=False,
    )
    # Warmup 1 batch of 128 so Triton kernel for L=2114 is compiled
    _ = pm.gextract(v_wbench, intervals=klf5_test_peaks, iterator=klf5_test_peaks, progress=False)
    pmnn.clear_model_cache()
    r_wbench.reset_stats()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    df_512 = pm.gextract(v_wbench, intervals=p512, iterator=p512, colnames=["cnt", "G", "P", "O", "A"], progress=False)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_512 = time.perf_counter() - t0
    assert len(df_512) == 512 and r_wbench.n_forward_passes == 4
    print(
        f"[THROUGHPUT FULL V4.3 WARM] 512 peaks × 5 heads (backbone+bank+physics) in "
        f"{dt_512:.3f} s ({512 / dt_512:,.0f} loci/s, {r_wbench.n_forward_passes} GPU batches)"
    )


def test_cuthead_v43_gextract_variants_ism(mm10_session, klf5_test_peaks, device):
    """Live single-base ISM via pm.gextract_variants() on a top KLF5 generator summit."""
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    runner, _ = pmnn.gvtrack_create_cuthead(
        "klf5", KLF5_V43_CKPT, heads=("G",), device=device, batch_size=128, tiled=False,
    )
    # Find the highest-G held-out peak, then locate its exact 1 bp G summit
    df = pm.gextract("klf5_G", intervals=klf5_test_peaks, iterator=klf5_test_peaks, colnames=["G"], progress=False)
    top_row = df.loc[df["G"].idxmax()]
    top_iv = pd.DataFrame({"chrom": [top_row["chrom"]], "start": [int(top_row["start"])], "end": [int(top_row["end"])]})

    # Get exact 1 bp G profile across the top peak using exact 2114bp window mode
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    pmnn.gvtrack_create_cuthead("klf5", runner.model, heads=("G",), device=device, batch_size=128, tiled=False)
    prof = pm.gextract("klf5_G", intervals=top_iv, iterator=1, colnames=["G"], progress=False)
    summit = int(prof.loc[prof["G"].idxmax(), "start"])
    summit_iv = pd.DataFrame({"chrom": [top_row["chrom"]], "start": [summit], "end": [summit + 1]})

    # Run +/-8 bp saturation ISM directly through pymisha's gextract_variants!
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    runner_ism, _ = pmnn.gvtrack_create_cuthead(
        "klf5", KLF5_V43_CKPT, heads="G", device=device, batch_size=128,
        tiled=False, variant_reach=8,
    )
    ism = pm.gextract_variants("klf5", intervals=summit_iv, iterator=summit_iv)
    assert ism is not None and len(ism) == 17 * 3
    delta = (ism["klf5.alt"] - ism["klf5.ref"]).to_numpy()
    min_delta = float(np.min(delta))
    ref_g = float(ism["klf5.ref"].iloc[0])
    print(
        f"\n[VARIANT ISM] Top KLF5 summit {top_row['chrom']}:{summit} ref G={ref_g:.4f}, "
        f"strongest single-base disruption delta={min_delta:.4f} ({len(ism)} mutations)"
    )
    # Disrupting the KLF5 motif core should substantially reduce G
    assert min_delta < -0.1 * ref_g

    # Exact manual parity check on the strongest-effect mutation
    worst = ism.iloc[int(np.argmin(delta))]
    ohe_ref = pmnn.extract_seq_windows_onehot(
        pm, np.array([top_row["chrom"]], dtype=object), np.array([summit - 1057], dtype=np.int64), 2114
    )
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    ohe_alt = ohe_ref.copy()
    rel = int(worst["pos"]) - (summit - 1057)
    ohe_alt[0, :, rel] = 0.0
    ohe_alt[0, base_map[worst["alt"]], rel] = 1.0
    manual_alt = float(runner_ism.model.predict_tracks(ohe_alt, c=0)["G"][0, 500])
    # CheriBlock's CUDA inference megakernel uses bf16 MLP weights internally (documented ~2.5e-4 diff across batch sizes)
    np.testing.assert_allclose(worst["klf5.alt"], manual_alt, rtol=1e-4, atol=1e-4)


def test_cuthead_multicond_and_cherimoya(mm10_session, klf5_test_peaks, device):
    """Verify CutHeadV4.4 (coop=True), CutHeadV4.2 (nuc=True), AND Cherimoya 0.3.1."""
    sub_iv = klf5_test_peaks.iloc[:32].reset_index(drop=True)

    # 1. CutHeadV4.4 with thermodynamic cooperativity (coop=True)
    if os.path.exists(KLF5_V44_COOP_CKPT):
        pm.gvtrack_clear()
        pmnn.clear_model_cache()
        r_coop, v_coop = pmnn.gvtrack_create_cuthead(
            "v44", KLF5_V44_COOP_CKPT, heads=("log1p_count", "G", "P_motif", "O"),
            device=device, batch_size=32, tiled=False,
        )
        assert r_coop.model.coop is True
        df_coop = pm.gextract(v_coop, intervals=sub_iv, iterator=sub_iv, colnames=["cnt", "G", "P", "O"], progress=False)
        assert len(df_coop) == 32 and r_coop.n_forward_passes == 1
        assert np.all(np.isfinite(df_coop[["cnt", "G", "P", "O"]].to_numpy()))
        print(f"\n[V4.4 COOP OK] KLF5FULL_v4_4_coop (coop=True) scored cleanly in 1 GPU pass")

    # 2. CutHeadV4.2 with nucleosome protection head (nuc=True, P_nuc > 0)
    if os.path.exists(KLF5_V42_NUC_CKPT):
        pm.gvtrack_clear()
        pmnn.clear_model_cache()
        r_nuc, v_nuc = pmnn.gvtrack_create_cuthead(
            "v42n", KLF5_V42_NUC_CKPT, heads=("P_motif", "P_nuc", "P"),
            device=device, batch_size=32, tiled=False,
        )
        assert r_nuc.model.nuc is True
        df_nuc = pm.gextract(v_nuc, intervals=sub_iv, iterator=sub_iv, colnames=["Pm", "Pn", "P"], progress=False)
        assert len(df_nuc) == 32 and r_nuc.n_forward_passes == 1
        assert float(df_nuc["Pn"].max()) > 0.0
        # Regression (#8): P_nuc queried ALONE with tiled=True must succeed cleanly
        pm.gvtrack_clear()
        pmnn.clear_model_cache()
        _, v_pnuc_t = pmnn.gvtrack_create_cuthead(
            "v42_pnuc_only", r_nuc.model, heads="P_nuc", device=device, tiled=True,
        )
        df_pnuc_t = pm.gextract(v_pnuc_t, intervals=sub_iv.iloc[:2], iterator=sub_iv.iloc[:2], colnames=["Pn"], progress=False)
        assert len(df_pnuc_t) == 2 and np.all(np.isfinite(df_pnuc_t["Pn"].to_numpy()))
        print(f"[V4.2 NUC OK] KLF5FULL_v4_2_nuc (nuc=True) max P_nuc={df_nuc['Pn'].max():.4f} (+ P_nuc-alone tiled=True OK)")

    # 3. Cherimoya 0.3.1 checkpoint (KLF5FULL_pooled.torch) + live correlation with observed ChEC
    if os.path.exists(KLF5_CHERI_CKPT):
        pm.gvtrack_clear()
        pmnn.clear_model_cache()
        rc, v_ch = pmnn.gvtrack_create_cherimoya(
            "cheri_klf5", KLF5_CHERI_CKPT, heads=("count", "profile_counts"),
            device=device, batch_size=32,
        )
        df_ch = pm.gextract(
            v_ch, intervals=sub_iv, iterator=sub_iv, colnames=["cnt", "prof_sum"], progress=False,
        )
        assert len(df_ch) == 32 and rc.n_forward_passes == 1
        assert np.all(np.isfinite(df_ch[["cnt", "prof_sum"]].to_numpy()))
        print(f"[CHERIMOYA 0.3.1 OK] KLF5FULL_pooled scored cleanly (1 pass for count + profile_counts)")


def test_cuthead_v43_stitched_parity_and_1mb_benchmark(mm10_session, klf5_test_peaks, device):
    """Benchmark & verify strided 2114 bp window stitching + bf16 on CutHeadV4.3 & Cherimoya.

    1. Accuracy on 10 kb chr3 (500 bins @ 20 bp) vs exact per-bin 2114 bp window mode:
       compares S=500 linear, S=500 crop, S=1000 crop, and S=500 linear bf16.
    2. Full 1 Mb chr3 dense throughput benchmark across ALL 5 CutHeadV4.3 heads
       (log1p_count, G, P_motif, O, A) at 20 bp (50k bins) AND 1 bp (1,000,000 bins).
    3. Cherimoya 0.3.1 stitched parity on 10 kb chr3.
    """
    pm.gvtrack_clear()
    pmnn.clear_model_cache()

    chr3_peaks = klf5_test_peaks[klf5_test_peaks["chrom"] == "chr3"]
    mid0 = int((chr3_peaks["start"].iloc[0] + chr3_peaks["end"].iloc[0]) // 2)
    s0 = (mid0 - 5000) // 20 * 20
    scope_10k = pd.DataFrame({"chrom": ["chr3"], "start": [s0], "end": [s0 + 10_000]})
    heads = ("log1p_count", "G", "P_motif", "O", "A")

    # Load model once and reuse across configs
    r_ref, v_ref = pmnn.gvtrack_create_cuthead(
        "ref", KLF5_V43_CKPT, heads=heads, device=device, batch_size=256, tiled=False,
    )
    shared_model = r_ref.model

    # Warmup Triton buckets (32 and 256) for fp32 before timing baseline & stitched parity
    _ = pm.gextract(v_ref, intervals=scope_10k.assign(end=s0 + 200), iterator=20, progress=False)
    _ = pm.gextract(v_ref, intervals=scope_10k.assign(end=s0 + 5120), iterator=20, progress=False)
    pmnn.clear_model_cache()
    r_ref.reset_stats()

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    df_ref = pm.gextract(v_ref, intervals=scope_10k, iterator=20, colnames=list(heads), progress=False)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_ref = time.perf_counter() - t0

    print(f"\n[STITCHED PARITY @ 10 kb chr3, 500 bins (20 bp), 5 full CutHeadV4.3 heads]")
    print(f"  Exact per-bin window baseline: {dt_ref*1000:.1f} ms ({r_ref.n_windows_scored} windows)")

    configs = [
        ("s500_lin_fp32",  500, "linear", None,   256),
        ("s500_crop_fp32", 500, "crop",   None,   256),
        ("s1000_crop_fp32", 1000, "crop", None,   256),
        ("s500_lin_bf16",  500, "linear", "bf16", 256),
    ]

    for tag, stride, blend, amp, bs in configs:
        pm.gvtrack_clear()
        pmnn.clear_model_cache()
        r_st, v_st = pmnn.gvtrack_create_cuthead(
            tag, shared_model, heads=heads, device=device, amp_dtype=amp,
            batch_size=bs, tiled="stitch", stitch_stride=stride, stitch_blend=blend,
        )
        # Warmup once when switching to bf16
        if amp is not None:
            _ = pm.gextract(v_st, intervals=scope_10k.assign(end=s0 + 200), iterator=20, progress=False)
            pmnn.clear_model_cache()
            r_st.reset_stats()

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        df_st = pm.gextract(v_st, intervals=scope_10k, iterator=20, colnames=list(heads), progress=False)
        if device == "cuda":
            torch.cuda.synchronize()
        dt_st = time.perf_counter() - t0

        corrs = {}
        for h in heads:
            a = df_ref[h].to_numpy()
            b = df_st[h].to_numpy()
            corrs[h] = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 else 1.0
        corr_str = "  ".join(f"{h}={corrs[h]:.4f}" for h in heads)
        print(
            f"  {tag:<16s}: {dt_st*1000:5.1f} ms ({r_st.n_windows_scored:2d} win, "
            f"{dt_ref / max(dt_st, 1e-6):5.1f}x faster) | r: {corr_str}"
        )
        assert r_st.n_stitch_spans == 1
        # S=500 linear should closely track exact per-bin evaluation across all 5 heads
        if tag in ("s500_lin_fp32", "s500_lin_bf16"):
            for h in ("G", "P_motif", "O", "A"):
                assert corrs[h] > 0.99, f"{tag} head {h} corr={corrs[h]:.4f}"
            assert corrs["log1p_count"] > 0.97, f"{tag} log1p_count corr={corrs['log1p_count']:.4f}"

    # 2. Full 1 Mb chr3 dense throughput benchmarks (20 bp & 1 bp, fp32 vs bf16, bs=256 vs 512)
    scope_1mb = pd.DataFrame({"chrom": ["chr3"], "start": [s0], "end": [s0 + 1_000_000]})
    print("\n[1 Mb chr3 DENSE BENCHMARK × 5 FULL CutHeadV4.3 HEADS (log1p_count, G, P_motif, O, A)]")
    bench_cfgs = [
        ("20bp S=500  lin  fp32 bs=256", 20,  500, "linear", None,   256),
        ("20bp S=500  lin  bf16 bs=256", 20,  500, "linear", "bf16", 256),
        ("20bp S=500  lin  bf16 bs=512", 20,  500, "linear", "bf16", 512),
        ("20bp S=1000 crop bf16 bs=512", 20, 1000, "crop",   "bf16", 512),
        (" 1bp S=500  lin  bf16 bs=512",  1,  500, "linear", "bf16", 512),
        (" 1bp S=1000 crop bf16 bs=512",  1, 1000, "crop",   "bf16", 512),
    ]
    for label, it_step, stride, blend, amp, bs in bench_cfgs:
        pm.gvtrack_clear()
        pmnn.clear_model_cache()
        r_b, v_b = pmnn.gvtrack_create_cuthead(
            "bm", shared_model, heads=heads, device=device, amp_dtype=amp,
            batch_size=bs, tiled="stitch", stitch_stride=stride, stitch_blend=blend,
        )
        # Warmup Triton kernel for exact batch bucket `bs` before measuring steady-state throughput
        _ = r_b.predict_windows(np.zeros((bs, 4, 2114), dtype=np.float32), ["log1p_count"])
        pmnn.clear_model_cache()
        r_b.reset_stats()

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        df_b = pm.gextract(v_b, intervals=scope_1mb, iterator=it_step, colnames=list(heads), progress=False)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        expected_rows = 1_000_000 // it_step
        assert len(df_b) == expected_rows
        mm10_min = (2725.0 * dt) / 60.0  # projected 2.725 Gb mm10 genome on 1 GPU
        print(
            f"  {label}: {dt:5.3f} s | {r_b.n_windows_scored:4d} win "
            f"({r_b.n_windows_scored / dt:6.0f} win/s) | {1e6 / dt / 1e6:.2f} Mb/s "
            f"| proj mm10: {mm10_min:4.1f} min"
        )

    # 3. Cherimoya 0.3.1 stitched parity on 10 kb chr3
    if os.path.exists(KLF5_CHERI_CKPT):
        pm.gvtrack_clear()
        pmnn.clear_model_cache()
        rc_ref, vc_ref = pmnn.gvtrack_create_cherimoya(
            "ch_ref", KLF5_CHERI_CKPT, heads=("count", "profile_counts"),
            device=device, batch_size=256, tiled=False,
        )
        rc_st, vc_st = pmnn.gvtrack_create_cherimoya(
            "ch_st", rc_ref.model, heads=("count", "profile_counts"),
            device=device, batch_size=256, tiled="stitch", stitch_stride=500, stitch_blend="linear",
        )
        df_c_ref = pm.gextract(vc_ref, intervals=scope_10k, iterator=20, colnames=["cnt", "prof"], progress=False)
        df_c_st = pm.gextract(vc_st, intervals=scope_10k, iterator=20, colnames=["cnt", "prof"], progress=False)
        r_cnt = float(np.corrcoef(df_c_ref["cnt"], df_c_st["cnt"])[0, 1])
        r_prof = float(np.corrcoef(df_c_ref["prof"], df_c_st["prof"])[0, 1])
        print(
            f"\n[CHERIMOYA 0.3.1 STITCHED @ 10 kb, 20 bp] "
            f"{rc_st.n_windows_scored} vs {rc_ref.n_windows_scored} windows | "
            f"r(count)={r_cnt:.4f}, r(profile_counts)={r_prof:.4f}"
        )
        assert r_cnt > 0.97 and r_prof > 0.98


def test_cuthead_v43_stitched_chunk_invariance_and_variants(mm10_session, klf5_test_peaks, device):
    """Verify review fixes on real CutHeadV4.3 + mm10:
    1. Off-grid (+7 bp) 40 kb multi-chunk invariance between gextract and gsummary
       for both S=500 linear and S=1000 crop (no chunk-boundary drift!).
    2. gextract_variants on tiled='stitch' vtracks matches tiled=False ref & alt
       identically (with uniform batch bucketing eliminating 32-vs-128 noise).
    3. Active-head filtering + cache cleanup on exit (registering G + A and querying
       only G leaves _SHARED_CACHE empty).
    """
    from pymisha_nn import engine as _eng

    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    r0, _ = pmnn.gvtrack_create_cuthead("tmp", KLF5_V43_CKPT, heads=("G",), device=device, tiled=False)
    model = r0.model

    chr3_peaks = klf5_test_peaks[klf5_test_peaks["chrom"] == "chr3"]
    mid0 = int((chr3_peaks["start"].iloc[0] + chr3_peaks["end"].iloc[0]) // 2)
    s0 = (mid0 - 5000) // 20 * 20

    # 1. Off-grid (+7 bp) 40 kb multi-chunk invariance (2000 bins -> 2 pymisha chunks)
    for blend, stride in (("linear", 500), ("crop", 1000)):
        pm.gvtrack_clear()
        pmnn.clear_model_cache()
        _, vts = pmnn.gvtrack_create_cuthead(
            "ci", model, heads=("G", "O", "log1p_count"), device=device, batch_size=256,
            tiled="stitch", stitch_stride=stride, stitch_blend=blend,
        )
        start = s0 + 7
        end = start + 40_000
        scope = pd.DataFrame({"chrom": ["chr3"], "start": [start], "end": [end]})
        full = pm.gextract(vts, intervals=scope, iterator=20, colnames=["G", "O", "cnt"], progress=False)
        assert len(_eng._SHARED_CACHE) == 0, "Shared cache must be cleared on query exit"
        b = int(full["start"].iloc[1000])
        part = pm.gextract(
            vts, intervals=pd.DataFrame({"chrom": ["chr3"], "start": [b], "end": [end]}),
            iterator=20, colnames=["G", "O", "cnt"], progress=False,
        )
        f2 = full.iloc[1000:].reset_index(drop=True)
        dG = float(np.max(np.abs(f2["G"].to_numpy() - part["G"].to_numpy())))
        dc = float(np.max(np.abs(f2["cnt"].to_numpy() - part["cnt"].to_numpy())))
        summ = pm.gsummary("ci_G", intervals=scope, iterator=20)
        sum_diff = abs(float(summ["Sum"]) - float(full["G"].sum()))
        print(
            f"\n[CHUNK INVARIANCE {blend} S={stride} +7bp] "
            f"max|dG|={dG:.2e}, max|dlog1p_count|={dc:.2e}, |gsummary-gextract sum|={sum_diff:.2e}"
        )
        # CheriBlock Triton bf16 bucket difference (32 vs 256) varies across A100/L40S
        # up to ~1e-3 (G) / ~7e-3 (log1p_count); pre-fix chunk-boundary drift was 0.58!
        assert dG < 1e-3, f"{blend} S={stride} chunk dG too large: {dG}"
        assert dc < 1e-2, f"{blend} S={stride} chunk dlog1p_count too large: {dc}"
        assert sum_diff < 2e-2, f"{blend} S={stride} gsummary drift: {sum_diff}"

    # 1b. Cross-chromosome chunk boundary leaving 1-3 rows on chr6 (must stay on stitch grid!)
    a3 = int(klf5_test_peaks[klf5_test_peaks["chrom"] == "chr3"]["start"].iloc[0]) // 20 * 20
    a6 = int(klf5_test_peaks[klf5_test_peaks["chrom"] == "chr6"]["start"].iloc[0]) // 20 * 20
    for frag in (1, 2, 3):
        n3 = 1000 - frag
        c_scope = pd.DataFrame({
            "chrom": ["chr3", "chr6"],
            "start": [a3, a6],
            "end": [a3 + 20 * n3, a6 + 20_000],
        })
        for blend, stride in (("linear", 500), ("crop", 1000)):
            pm.gvtrack_clear()
            pmnn.clear_model_cache()
            _, vts = pmnn.gvtrack_create_cuthead(
                "cf", model, heads=("G", "log1p_count"), device=device, batch_size=256,
                tiled="stitch", stitch_stride=stride, stitch_blend=blend,
            )
            full = pm.gextract(vts, intervals=c_scope, iterator=20, colnames=["G", "cnt"], progress=False)
            full = full.sort_values(["intervalID", "start"]).reset_index(drop=True)
            fr = full.iloc[n3 : n3 + frag]
            alone = pm.gextract(
                vts, intervals=fr[["chrom", "start", "end"]].reset_index(drop=True),
                iterator=20, colnames=["G", "cnt"], progress=False,
            )
            dc_f = float(np.max(np.abs(fr["cnt"].to_numpy() - alone["cnt"].to_numpy())))
            s_c = pm.gsummary("cf_log1p_count", intervals=c_scope, iterator=20)
            s_diff = abs(float(s_c["Sum"]) - float(full["cnt"].sum()))
            assert dc_f < 2e-3, f"frag={frag} {blend} S={stride} fallback drift dc={dc_f}"
            assert s_diff < 5e-2, f"frag={frag} {blend} S={stride} gsummary drift={s_diff}"
    print("[CROSS-CHROM FRAGMENT INVARIANCE OK] frag=1,2,3 on chr3/chr6 matched stitch grid cleanly")

    # 2. gextract_variants on stitched CutHeadV4.3 vtracks matches tiled=False identically!
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    pmnn.gvtrack_create_cuthead("gw", model, heads="G", device=device, tiled=False)
    g = pm.gextract("gw", intervals=klf5_test_peaks, iterator=klf5_test_peaks, colnames=["G"], progress=False)
    row = g.loc[g["G"].idxmax()]
    m = int((row["start"] + row["end"]) // 2)
    summit_iv = pd.DataFrame({"chrom": [row["chrom"]], "start": [m], "end": [m + 1]})

    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    pmnn.gvtrack_create_cuthead("iw", model, heads="G", device=device, batch_size=128, tiled=False, variant_reach=3)
    ism_w = pm.gextract_variants("iw", intervals=summit_iv, iterator=summit_iv).sort_values(["pos", "alt"]).reset_index(drop=True)
    for blend, stride in (("crop", 1000), ("linear", 500)):
        pm.gvtrack_clear()
        pmnn.clear_model_cache()
        pmnn.gvtrack_create_cuthead(
            "ist", model, heads="G", device=device, batch_size=128,
            tiled="stitch", stitch_stride=stride, stitch_blend=blend, variant_reach=3,
        )
        ism_s = pm.gextract_variants("ist", intervals=summit_iv, iterator=summit_iv).sort_values(["pos", "alt"]).reset_index(drop=True)
        dref = float(np.max(np.abs(ism_s["ist.ref"].to_numpy() - ism_w["iw.ref"].to_numpy())))
        dalt = float(np.max(np.abs(ism_s["ist.alt"].to_numpy() - ism_w["iw.alt"].to_numpy())))
        print(f"[VARIANT STITCH LOCK {blend} S={stride}] max|dref|={dref:.2e}, max|dalt|={dalt:.2e}")
        assert dref < 1e-6 and dalt < 1e-6

    # 3. Active-head filtering on CutHeadV4.3: register G + A, query only G -> cache cleared
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    pmnn.gvtrack_create_cuthead("ah", model, heads=("G", "A"), device=device, batch_size=32, tiled=False)
    _ = pm.gextract("ah_G", intervals=klf5_test_peaks.iloc[:8], iterator=klf5_test_peaks.iloc[:8], progress=False)
    assert len(_eng._SHARED_CACHE) == 0


def test_cuthead_exact_ema_ar_dlbd(mm10_session, klf5_test_peaks, device):
    """End-to-end verification on a modern CutHeadV4 checkpoint with
    right_end_mode='exact', bias_center_mode='ema', and bias_rf=11 (AR_dLBD).

    Verifies:
    1. All 12 heads (including all 6 bias-centered heads + prob_right exact 4-bp
       posterior) work out of the box with bias_center=None and zero warnings.
    2. Exact 1e-5 parity vs model.predict_tracks() across ALL 12 heads in 1 GPU pass.
    3. 0.00e+00 batch dependence across peak vs background batches.
    4. Passing explicit bias_center=... on an ema checkpoint emits UserWarning and is ignored.
    5. Exact tiled parity on bias_rf=11 raw bias + motif-bank heads, plus stitched
       S=500 linear parity on 10 kb chr3 (G, P_motif, O, A, lam_int, log1p_count).
    """
    if not os.path.exists(AR_DLBD_CKPT):
        pytest.skip(f"Checkpoint not found: {AR_DLBD_CKPT}")

    # Load 128 held-out test peaks (chr1/chr3/chr6) from AR_dLBD_peaks.npz if present
    if os.path.exists(AR_DLBD_PEAKS_NPZ):
        d = np.load(AR_DLBD_PEAKS_NPZ, allow_pickle=False)
        chroms = np.asarray(d["chroms"]).astype(str)
        mids = np.asarray(d["mids"], dtype=np.int64)
        keep = np.isin(chroms, ["chr1", "chr3", "chr6"])
        chroms, mids = chroms[keep], mids[keep]
        step = max(1, len(mids) // 128)
        idx = np.arange(0, len(mids), step)[:128]
        ar_peaks = pd.DataFrame({
            "chrom": chroms[idx],
            "start": mids[idx] - 150,
            "end": mids[idx] + 150,
        }).reset_index(drop=True)
    else:
        ar_peaks = klf5_test_peaks

    all_heads = (
        "log1p_count", "G", "P_motif", "O", "A", "E",
        "lam_int", "log_beta_L", "log_beta_R",
        "prob_left", "prob_right", "log_phys_rate",
    )

    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        runner, vnames = pmnn.gvtrack_create_cuthead(
            "ar",
            AR_DLBD_CKPT,
            heads=all_heads,
            device=device,
            batch_size=128,
            tiled=False,
        )
    assert not any(issubclass(w.category, (RuntimeWarning, UserWarning)) for w in rec)
    assert runner.model.right_end_mode == "exact"
    assert runner.model.mnase_bias.center_mode == "ema"
    assert runner.model.mnase_bias.rf == 11
    assert runner.fixed_bias_mean is None

    runner.reset_stats()
    df = pm.gextract(
        vnames,
        intervals=ar_peaks,
        iterator=ar_peaks,
        colnames=list(all_heads),
        progress=False,
    ).sort_values("intervalID").reset_index(drop=True)
    assert len(df) == len(ar_peaks)
    assert runner.n_forward_passes == 1

    # Exact parity vs CutHeadV4.predict_tracks() across ALL 12 heads (including exact prob_right!)
    mids = (ar_peaks["start"].to_numpy() + ar_peaks["end"].to_numpy()) // 2
    ohe = pmnn.extract_seq_windows_onehot(pm, ar_peaks["chrom"].to_numpy(), mids - 1057, 2114)
    ref = runner.model.predict_tracks(ohe, c=0)

    np.testing.assert_allclose(df["log1p_count"].to_numpy(), ref["log1p_count"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(df["log_phys_rate"].to_numpy(), ref["log_phys_rate"], rtol=1e-5, atol=1e-5)
    for h in ("G", "P_motif", "O", "A", "E", "lam_int", "log_beta_L", "log_beta_R"):
        np.testing.assert_allclose(df[h].to_numpy(), ref[h][:, 350:650].mean(axis=1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        df["prob_left"].to_numpy(), ref["prob_1d"][:, 0, 350:650].mean(axis=1), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        df["prob_right"].to_numpy(), ref["prob_1d"][:, 1, 350:650].mean(axis=1), rtol=1e-5, atol=1e-5
    )

    # Batch-independence check across peak batch vs bg batch on all 6 bias-centered heads
    ohe_bg = pmnn.extract_seq_windows_onehot(pm, ar_peaks["chrom"].to_numpy(), mids + 15_000 - 1057, 2114)
    bheads = ["log_beta_L", "log_beta_R", "lam_int", "prob_left", "prob_right", "log_phys_rate"]
    o_pk = runner.predict_windows(ohe[:128], bheads)
    o_bg = runner.predict_windows(np.concatenate([ohe[:1], ohe_bg[:127]], axis=0), bheads)
    for h in bheads:
        dab = float(np.max(np.abs(o_pk[h][0] - o_bg[h][0])))
        assert dab < 1e-5, f"AR_dLBD ema checkpoint batch dependence on {h}: {dab:.3e}"

    # Passing explicit bias_center on an ema checkpoint emits UserWarning and ignores it
    with warnings.catch_warnings(record=True) as rec_ema:
        warnings.simplefilter("always")
        r_ign = pmnn.CutHeadV4Runner(runner.model, bias_center=-0.5, device=device)
    assert any(issubclass(w.category, UserWarning) for w in rec_ema)
    assert r_ign.fixed_bias_mean is None

    # Exact tiled parity (bias_rf=11!) + stitched S=500 linear parity on 10 kb chr3
    chr3_p = ar_peaks[ar_peaks["chrom"] == "chr3"]
    mid0 = int((chr3_p["start"].iloc[0] + chr3_p["end"].iloc[0]) // 2)
    s0 = (mid0 - 5000) // 20 * 20
    scope_10k = pd.DataFrame({"chrom": ["chr3"], "start": [s0], "end": [s0 + 10_000]})

    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    ex_heads = ("G_local", "occ_dna_max", "log_beta_L_raw", "log_beta_R_raw")
    _, vw = pmnn.gvtrack_create_cuthead("arw", runner.model, heads=ex_heads, device=device, tiled=False)
    rt, vt = pmnn.gvtrack_create_cuthead("art", runner.model, heads=ex_heads, device=device, tiled="auto")
    dw = pm.gextract(vw, intervals=scope_10k, iterator=20, colnames=list(ex_heads), progress=False)
    dt = pm.gextract(vt, intervals=scope_10k, iterator=20, colnames=list(ex_heads), progress=False)
    assert rt.n_tiles_scored == 1
    for h in ex_heads:
        np.testing.assert_allclose(dt[h].to_numpy(), dw[h].to_numpy(), rtol=1e-4, atol=1e-4)

    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    st_heads = ("log1p_count", "G", "P_motif", "O", "A", "lam_int")
    _, vsw = pmnn.gvtrack_create_cuthead("asw", runner.model, heads=st_heads, device=device, batch_size=256, tiled=False)
    _, vss = pmnn.gvtrack_create_cuthead(
        "ass", runner.model, heads=st_heads, device=device, batch_size=256,
        tiled="stitch", stitch_stride=500, stitch_blend="linear",
    )
    dsw = pm.gextract(vsw, intervals=scope_10k, iterator=20, colnames=list(st_heads), progress=False)
    dss = pm.gextract(vss, intervals=scope_10k, iterator=20, colnames=list(st_heads), progress=False)
    corrs = {h: float(np.corrcoef(dsw[h], dss[h])[0, 1]) for h in st_heads}
    for h in ("G", "P_motif", "O", "A", "lam_int"):
        assert corrs[h] > 0.99, f"AR_dLBD stitch corr on {h}={corrs[h]:.4f}"
    assert corrs["log1p_count"] > 0.96
    corr_str = "  ".join(f"{h}={corrs[h]:.4f}" for h in st_heads)
    print(
        f"\n[AR_dLBD exact+ema+rf11 OK] 12/12 heads exact parity (1 pass), 0.0 batch dep, "
        f"rf=11 tiled exact, stitch S=500 r: {corr_str}"
    )
