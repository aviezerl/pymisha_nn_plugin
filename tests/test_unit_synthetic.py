"""Unit and integration tests for pymisha_nn on pymisha's example database.

Covers:
1. DNA-sequence CNN exact parity vs manual gseq_extract + PyTorch forward pass
2. Chromosome boundary zero-padding (start < 0 and end > chrom_len)
3. RC-averaging + RC head-pair swapping
4. gvtrack_iterator(sshift, eshift) shifts
5. Multi-head shared-pass cache (N sibling vtracks -> 1 forward pass)
6. Shift-equivariant contiguous tiled mode (tiled=True vs tiled=False exact parity)
7. Multi-track input CNN (input_type="tracks", direct multi-layer upgrade to glm_pred)
8. Live pymisha verbs: gextract, gscreen, gsummary, gquantiles, gcor, gdist
9. Live variant scoring & saturation ISM via pm.gextract_variants()
10. Multi-head track materialization via gtrack_create_from_model() in a temp DB
"""

from __future__ import annotations

import os
import shutil
import tempfile
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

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


class ToySeqCNN(nn.Module):
    """Shift-equivariant 2-layer 1D ConvNet outputting 2 spatial heads + 1 scalar."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(42)
        self.conv1 = nn.Conv1d(4, 8, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(8, 2, kernel_size=5, padding=2)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.act(self.conv1(x))
        y = self.conv2(h)  # (B, 2, L)
        return {
            "h0": y[:, 0, :],
            "h1": y[:, 1, :],
            "scalar": y[:, 0, :].mean(dim=-1),
        }


class ToyTrackCNN(nn.Module):
    """Multi-channel 2-layer 1D ConvNet over numeric genomic tracks (upgrade to glm_pred)."""

    def __init__(self, in_channels: int = 2) -> None:
        super().__init__()
        torch.manual_seed(123)
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 6, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(6, 1, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, 1, L_bins) -> (B,) scalar
        return self.net(x).mean(dim=(1, 2))


@pytest.fixture(scope="module")
def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(autouse=True)
def reset_example_db():
    pm.gdb_init_examples()
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    pmnn.invalidate_chrom_size_cache()
    pmnn.install(pm)
    yield
    pm.gvtrack_clear()
    pmnn.clear_model_cache()


def test_seq_cnn_parity_and_shared_cache(device: str):
    model = ToySeqCNN()
    runner = pmnn.gvtrack_create_model(
        "cnn_h0", model, input_type="seq", window=100, out_window=100,
        head="h0", reduce="mean", device=device, tiled=False,
    )
    pmnn.gvtrack_create_model(
        "cnn_h1", runner, input_type="seq", window=100, out_window=100,
        head="h1", reduce="max", device=device, tiled=False,
    )
    pmnn.gvtrack_create_model(
        "cnn_sc", runner, input_type="seq", window=100, out_window=100,
        head="scalar", device=device, tiled=False,
    )

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    # Deliberately unsorted / overlapping intervals to verify row-order preservation
    iv = pd.DataFrame({
        "chrom": [chrom0, chrom0, chrom0, chrom0],
        "start": [5000, 1000, 3000, 1000],
        "end":   [5020, 1020, 3020, 1020],
    })

    runner.reset_stats()
    res = pm.gextract(
        ["cnn_h0", "cnn_h1", "cnn_sc"],
        intervals=iv,
        iterator=iv,
        colnames=["h0", "h1", "sc"],
        progress=False,
    )
    assert res is not None and len(res) == 4
    # All 3 sibling vtracks share a single forward pass!
    assert runner.n_forward_passes == 1, f"Expected 1 shared pass, got {runner.n_forward_passes}"

    # Recover input row order via intervalID (A14)
    res_ord = res.sort_values("intervalID").reset_index(drop=True)

    # Independent manual reference via gseq_extract + .upper() + PyTorch
    mids = (iv["start"].to_numpy() + iv["end"].to_numpy()) // 2
    win_df = pd.DataFrame({"chrom": iv["chrom"], "start": mids - 50, "end": mids + 50})
    seqs = pm.gseq_extract(win_df)
    ohe = pmnn.encode_sequences_to_onehot(seqs, 100)
    with torch.inference_mode():
        ref = model.to(device)(torch.from_numpy(ohe).to(device))
    # 20 bp interval maps to center [40:60] of 100 bp output window
    ref_h0 = ref["h0"][:, 40:60].mean(dim=1).cpu().numpy()
    ref_h1 = ref["h1"][:, 40:60].max(dim=1).values.cpu().numpy()
    ref_sc = ref["scalar"].cpu().numpy()

    np.testing.assert_allclose(res_ord["h0"].to_numpy(), ref_h0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res_ord["h1"].to_numpy(), ref_h1, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res_ord["sc"].to_numpy(), ref_sc, rtol=1e-5, atol=1e-5)


def test_boundary_zero_padding(device: str):
    model = ToySeqCNN()
    pmnn.gvtrack_create_model(
        "cnn_edge", model, input_type="seq", window=100, out_window=100,
        head="scalar", device=device, tiled=False,
    )
    all_chr = pm.gintervals_all()
    chrom0 = str(all_chr["chrom"].iloc[0])
    clen = int(all_chr["end"].iloc[0])
    iv = pd.DataFrame({
        "chrom": [chrom0, chrom0],
        "start": [0, clen - 10],
        "end":   [10, clen],
    })
    res = pm.gextract("cnn_edge", intervals=iv, iterator=iv, colnames=["v"], progress=False)
    assert res is not None and len(res) == 2
    assert np.all(np.isfinite(res["v"].to_numpy()))

    # Verify exact zero-padded reference at start=0 (mid=5, win=[-45, 55))
    s_edge = pm.gseq_extract(pd.DataFrame({"chrom": [chrom0], "start": [0], "end": [55]}))[0]
    ohe_edge = pmnn.encode_sequences_to_onehot([s_edge], 100, left_pads=np.array([45]))
    with torch.inference_mode():
        ref0 = float(model.to(device)(torch.from_numpy(ohe_edge).to(device))["scalar"][0].cpu())
    res_ord = res.sort_values("intervalID").reset_index(drop=True)
    np.testing.assert_allclose(res_ord["v"].iloc[0], ref0, rtol=1e-5, atol=1e-5)


def test_rc_average_and_swap_pairs(device: str):
    model = ToySeqCNN()
    runner = pmnn.GenericPyTorchRunner(
        model, in_window=100, out_window=100, device=device,
        rc_swap_pairs={"h0": "h1", "h1": "h0"},
    )
    pmnn.gvtrack_create_model(
        "cnn_rc", runner, input_type="seq", window=100, head="h0",
        reduce="mean", rc_average=True, tiled=False,
    )
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [2000], "end": [2020]})
    res = pm.gextract("cnn_rc", intervals=iv, iterator=iv, colnames=["v"], progress=False)

    seqs = pm.gseq_extract(pd.DataFrame({"chrom": [chrom0], "start": [1960], "end": [2060]}))
    x = torch.from_numpy(pmnn.encode_sequences_to_onehot(seqs, 100)).to(device)
    with torch.inference_mode():
        y_f = model.to(device)(x)["h0"].cpu().numpy()
        y_r = model.to(device)(x.flip((1, 2)))["h1"].cpu().numpy()[..., ::-1]
    ref = float((0.5 * (y_f + y_r))[:, 40:60].mean())
    np.testing.assert_allclose(res["v"].iloc[0], ref, rtol=1e-5, atol=1e-5)


def test_gvtrack_iterator_shifts(device: str):
    model = ToySeqCNN()
    pmnn.gvtrack_create_model(
        "cnn_shift", model, input_type="seq", window=100, out_window=100,
        head="scalar", device=device, tiled=False,
    )
    pm.gvtrack_iterator("cnn_shift", sshift=50, eshift=50)
    pmnn.gvtrack_create_model(
        "cnn_plain", model, input_type="seq", window=100, out_window=100,
        head="scalar", device=device, tiled=False,
    )
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv0 = pd.DataFrame({"chrom": [chrom0], "start": [3000], "end": [3020]})
    iv1 = pd.DataFrame({"chrom": [chrom0], "start": [3050], "end": [3070]})
    v0 = pm.gextract("cnn_shift", intervals=iv0, iterator=iv0, colnames=["v"], progress=False)["v"].iloc[0]
    v1 = pm.gextract("cnn_plain", intervals=iv1, iterator=iv1, colnames=["v"], progress=False)["v"].iloc[0]
    np.testing.assert_allclose(v0, v1, rtol=1e-6, atol=1e-6)


def test_tiled_vs_window_exact_parity(device: str):
    model = ToySeqCNN()
    # Receptive field of conv1(k=7) + conv2(k=5) is 11 bp (radius 5 bp), so flank=32 is exact!
    r_win = pmnn.GenericPyTorchRunner(
        model, in_window=100, out_window=100, supports_tiled=True, tile_flank=32, device=device,
    )
    r_tile = pmnn.GenericPyTorchRunner(
        model, in_window=100, out_window=100, supports_tiled=True, tile_flank=32, device=device,
    )
    pmnn.gvtrack_create_model(
        "cnn_win", r_win, input_type="seq", window=100, head="h0",
        reduce="mean", tiled=False, batch_size=64,
    )
    pmnn.gvtrack_create_model(
        "cnn_tile", r_tile, input_type="seq", window=100, head="h0",
        reduce="mean", tiled=True, tile_size=4096, tile_flank=32,
    )

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    scope = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [14_000]})
    df = pm.gextract(
        ["cnn_win", "cnn_tile"],
        intervals=scope,
        iterator=20,
        colnames=["win", "tile"],
        progress=False,
    )
    assert len(df) == 200
    assert r_tile.n_tiles_scored == 1
    assert r_tile.n_forward_passes == 1
    assert r_win.n_forward_passes >= 4  # 200 windows / batch 64 = 4 batches
    np.testing.assert_allclose(df["tile"].to_numpy(), df["win"].to_numpy(), rtol=1e-5, atol=1e-5)


def test_stitched_window_crop_and_linear_exact_parity(device: str):
    """Strided window stitching (crop + linear overlap-add) matches exact window mode."""
    base = ToySeqCNN()

    class TrimmedToySeqCNN(nn.Module):
        """Returns central 60 bp of a 100 bp input (20 bp context > 5 bp conv RF)."""

        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            y = self.inner(x)
            return {"h0": y["h0"][:, 20:80], "scalar": y["scalar"]}

    model = TrimmedToySeqCNN(base)
    r_win = pmnn.GenericPyTorchRunner(model, in_window=100, out_window=60, device=device)
    r_crop = pmnn.GenericPyTorchRunner(model, in_window=100, out_window=60, device=device)
    r_lin = pmnn.GenericPyTorchRunner(model, in_window=100, out_window=60, device=device)

    pmnn.gvtrack_create_model(
        "sw_win", r_win, input_type="seq", window=100, head="h0",
        reduce="mean", tiled=False, batch_size=64,
    )
    pmnn.gvtrack_create_model(
        "sw_crop", r_crop, input_type="seq", window=100, head="h0",
        reduce="mean", tiled="stitch", stitch_stride=30, stitch_blend="crop", batch_size=64,
    )
    pmnn.gvtrack_create_model(
        "sw_lin", r_lin, input_type="seq", window=100, head="h0",
        reduce="mean", tiled="stitch", stitch_stride=30, stitch_blend="linear", batch_size=64,
    )

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    scope = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [12_000]})
    df = pm.gextract(
        ["sw_win", "sw_crop", "sw_lin"],
        intervals=scope,
        iterator=20,
        colnames=["win", "crop", "lin"],
        progress=False,
    )
    assert len(df) == 100
    # Global chromosome-origin grid:
    # crop (S=30, out=60): core k in [333..399] + 1 bracketing cell each end -> 69 windows
    # linear (S=30, out=60): k in [333..400] -> 68 windows
    assert r_crop.n_stitch_spans == 1 and r_crop.n_windows_scored == 69
    assert r_lin.n_stitch_spans == 1 and r_lin.n_windows_scored == 68
    assert r_win.n_windows_scored == 100
    np.testing.assert_allclose(df["crop"].to_numpy(), df["win"].to_numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(df["lin"].to_numpy(), df["win"].to_numpy(), rtol=1e-5, atol=1e-5)

    # Odd strides (29, 31) in crop mode at BOTH 20 bp and 1 bp (no 1-bin shift!)
    for it_step, end_pos in ((20, 12_000), (1, 10_300)):
        sub_scope = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [end_pos]})
        for odd_stride in (29, 31):
            pm.gvtrack_clear()
            pmnn.clear_model_cache()
            rw = pmnn.GenericPyTorchRunner(model, in_window=100, out_window=60, device=device)
            rc = pmnn.GenericPyTorchRunner(model, in_window=100, out_window=60, device=device)
            pmnn.gvtrack_create_model("ow", rw, window=100, head="h0", tiled=False)
            pmnn.gvtrack_create_model(
                "oc", rc, window=100, head="h0", tiled="stitch",
                stitch_stride=odd_stride, stitch_blend="crop",
            )
            odf = pm.gextract(["ow", "oc"], intervals=sub_scope, iterator=it_step, colnames=["w", "c"], progress=False)
            np.testing.assert_allclose(odf["c"].to_numpy(), odf["w"].to_numpy(), rtol=1e-5, atol=1e-5)

    # Also check chromosome start boundary (start=0) with linear blend at 1 bp resolution
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    pmnn.gvtrack_create_model("sw_win", r_win, input_type="seq", window=100, head="h0", reduce="mean", tiled=False)
    pmnn.gvtrack_create_model(
        "sw_lin", r_lin, input_type="seq", window=100, head="h0", reduce="mean",
        tiled="stitch", stitch_stride=30, stitch_blend="linear",
    )
    edge_scope = pd.DataFrame({"chrom": [chrom0], "start": [0], "end": [200]})
    df_edge = pm.gextract(
        ["sw_win", "sw_lin"], intervals=edge_scope, iterator=1, colnames=["win", "lin"], progress=False,
    )
    assert len(df_edge) == 200 and np.all(np.isfinite(df_edge["lin"].to_numpy()))


def test_stitched_chunk_invariance_across_chrom_boundaries(device: str):
    """Verify global chromosome-origin grid gives identical results across chunked
    verbs (gsummary/gscreen vs gextract) even with off-grid starts (+7 bp), scalar
    heads in crop mode, AND 1-3 row chromosome-boundary fragments (no chunk-dependent
    fallback)."""
    base = ToySeqCNN()

    class TrimmedToySeqCNN(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            y = self.inner(x)
            return {"h0": y["h0"][:, 20:80], "scalar": y["scalar"]}

    model = TrimmedToySeqCNN(base)
    all_ch = pm.gintervals_all()
    chrom0 = str(all_ch["chrom"].iloc[0])
    chrom1 = str(all_ch["chrom"].iloc[1]) if len(all_ch) > 1 else chrom0

    # 1. Off-grid start (+7 bp) over 40 kb @ 20 bp (2000 bins -> crosses 1000-row chunk boundary)
    for blend, stride in (("linear", 30), ("crop", 31), ("crop", 60)):
        pm.gvtrack_clear()
        pmnn.clear_model_cache()
        r = pmnn.GenericPyTorchRunner(model, in_window=100, out_window=60, device=device)
        pmnn.gvtrack_create_model(
            "st_h0", r, window=100, head="h0", tiled="stitch",
            stitch_stride=stride, stitch_blend=blend, batch_size=64,
        )
        pmnn.gvtrack_create_model(
            "st_sc", r, window=100, head="scalar", tiled="stitch",
            stitch_stride=stride, stitch_blend=blend, batch_size=64,
        )
        start = 10_007
        end = start + 40_000
        scope = pd.DataFrame({"chrom": [chrom0], "start": [start], "end": [end]})
        full = pm.gextract(["st_h0", "st_sc"], intervals=scope, iterator=20, colnames=["h0", "sc"], progress=False)
        b = int(full["start"].iloc[1000])
        part = pm.gextract(
            ["st_h0", "st_sc"],
            intervals=pd.DataFrame({"chrom": [chrom0], "start": [b], "end": [end]}),
            iterator=20, colnames=["h0", "sc"], progress=False,
        )
        f2 = full.iloc[1000:].reset_index(drop=True)
        np.testing.assert_allclose(part["h0"].to_numpy(), f2["h0"].to_numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(part["sc"].to_numpy(), f2["sc"].to_numpy(), rtol=1e-5, atol=1e-5)

        summ_h0 = pm.gsummary("st_h0", intervals=scope, iterator=20)
        summ_sc = pm.gsummary("st_sc", intervals=scope, iterator=20)
        np.testing.assert_allclose(float(summ_h0["Sum"]), float(full["h0"].sum()), rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(float(summ_sc["Sum"]), float(full["sc"].sum()), rtol=1e-5, atol=1e-4)

    # 2. Cross-chromosome chunk boundary leaving 1, 2, or 3 fragment rows on chrom1:
    # must stay on the stitch grid identically whether evaluated alone or inside a multi-chrom query!
    for frag in (1, 2, 3):
        n0 = 1000 - frag
        c_scope = pd.DataFrame({
            "chrom": [chrom0, chrom1],
            "start": [10_000, 10_000],
            "end": [10_000 + 20 * n0, 10_000 + 20_000],
        })
        for blend, stride in (("linear", 30), ("crop", 60)):
            pm.gvtrack_clear()
            pmnn.clear_model_cache()
            r = pmnn.GenericPyTorchRunner(model, in_window=100, out_window=60, device=device)
            pmnn.gvtrack_create_model(
                "st_h0", r, window=100, head="h0", tiled="stitch",
                stitch_stride=stride, stitch_blend=blend, batch_size=64,
            )
            pmnn.gvtrack_create_model(
                "st_sc", r, window=100, head="scalar", tiled="stitch",
                stitch_stride=stride, stitch_blend=blend, batch_size=64,
            )
            full = pm.gextract(
                ["st_h0", "st_sc"], intervals=c_scope, iterator=20, colnames=["h0", "sc"], progress=False
            ).sort_values(["intervalID", "start"]).reset_index(drop=True)
            fr = full.iloc[n0 : n0 + frag]
            alone = pm.gextract(
                ["st_h0", "st_sc"], intervals=fr[["chrom", "start", "end"]].reset_index(drop=True),
                iterator=20, colnames=["h0", "sc"], progress=False,
            )
            np.testing.assert_allclose(alone["h0"].to_numpy(), fr["h0"].to_numpy(), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(alone["sc"].to_numpy(), fr["sc"].to_numpy(), rtol=1e-5, atol=1e-5)
            summ_sc = pm.gsummary("st_sc", intervals=c_scope, iterator=20)
            np.testing.assert_allclose(float(summ_sc["Sum"]), float(full["sc"].sum()), rtol=1e-5, atol=1e-4)


def test_track_input_cnn_parity(device: str):
    """Multi-track input 2-layer CNN (scalar + spatial outputs, independent reference,
    and fill_nan=nan handling)."""
    model = ToyTrackCNN(in_channels=2)
    pmnn.gvtrack_create_model(
        "track_cnn",
        model,
        input_type="tracks",
        tracks=["dense_track", "sparse_track"],
        track_binsize=20,
        window=200,  # 10 bins of 20 bp
        fill_nan=0.0,
        device=device,
        tiled=False,
    )
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({
        "chrom": [chrom0, chrom0],
        "start": [10_000, 20_000],
        "end":   [10_020, 20_020],
    })
    res = pm.gextract("track_cnn", intervals=iv, iterator=iv, colnames=["v"], progress=False)
    res_ord = res.sort_values("intervalID").reset_index(drop=True)

    # Independent reference built directly from pm.gextract on the exact 10
    # interval-relative 20 bp bins (no circular call to extract_track_windows_tensor)
    mids = (iv["start"].to_numpy() + iv["end"].to_numpy()) // 2
    x_rows = []
    for c, m in zip(iv["chrom"], mids):
        b_starts = (int(m) - 100) + 20 * np.arange(10, dtype=np.int64)
        bins_df = pd.DataFrame({"chrom": [c] * 10, "start": b_starts, "end": b_starts + 20})
        ex = pm.gextract(
            ["dense_track", "sparse_track"], intervals=bins_df, iterator=bins_df,
            colnames=["t0", "t1"], progress=False,
        ).sort_values("intervalID").reset_index(drop=True)
        arr = np.nan_to_num(ex[["t0", "t1"]].to_numpy(dtype=np.float32), nan=0.0).T  # (2, 10)
        x_rows.append(arr)
    x_ref = np.stack(x_rows, axis=0)
    with torch.inference_mode():
        ref = model.to(device)(torch.from_numpy(x_ref).to(device)).cpu().numpy()
    np.testing.assert_allclose(res_ord["v"].to_numpy(), ref, rtol=1e-5, atol=1e-5)

    # Spatial-output track CNN: out_bin_size must default to track_binsize (20) so
    # interval reduction slices ONLY the bins overlapping [10000, 10020), NOT whole window!
    class SpatialTrackCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(7)
            self.net = nn.Sequential(
                nn.Conv1d(1, 4, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(4, 1, kernel_size=3, padding=1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Add a non-uniform quadratic positional profile so center bins != whole-window mean
            pos = torch.linspace(-1.0, 1.0, x.shape[-1], device=x.device, dtype=x.dtype)
            return self.net(x)[:, 0, :] + (pos * pos).unsqueeze(0)  # (B, L_bins)

    sp_model = SpatialTrackCNN()
    sp_runner = pmnn.gvtrack_create_model(
        "track_cnn_sp",
        sp_model,
        input_type="tracks",
        tracks=["dense_track"],
        track_binsize=20,
        window=200,
        reduce="mean",
        device=device,
        tiled=False,
    )
    assert sp_runner.out_bin_size == 20
    assert sp_runner.out_window == 10
    iv1 = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [10_020]})
    v_sp = float(pm.gextract("track_cnn_sp", intervals=iv1, iterator=iv1, colnames=["v"], progress=False)["v"].iloc[0])
    with torch.inference_mode():
        y_sp = sp_model.to(device)(torch.from_numpy(x_ref[:1, :1, :]).to(device)).cpu().numpy()[0]
    # Window covers [9910, 10110) with 20 bp bins -> [10000, 10020) overlaps bins 4 and 5
    np.testing.assert_allclose(v_sp, float(y_sp[4:6].mean()), rtol=1e-5, atol=1e-5)
    assert abs(v_sp - float(y_sp.mean())) > 1e-4

    # fill_nan=nan must not crash with invalid expression syntax
    x_nan = pmnn.extract_track_windows_tensor(
        pm, ["sparse_track"], np.array([chrom0], dtype=object),
        np.array([10_000], dtype=np.int64), 200, binsize=20, fill_nan=float("nan"),
    )
    assert x_nan.shape == (1, 1, 10)


def test_all_pymisha_verbs(device: str):
    """Verify gscreen, gsummary, gquantiles, gcor, gdist all work on model vtracks."""
    model = ToySeqCNN()
    pmnn.gvtrack_create_model(
        "cnn_v", model, input_type="seq", window=100, out_window=100,
        head="h0", reduce="mean", supports_tiled=True, tile_flank=32,
        tiled="auto", device=device,
    )
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    scope = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [12_000]})

    summ = pm.gsummary("cnn_v", intervals=scope, iterator=20)
    assert summ["Total intervals"] == 100
    assert summ["NaN intervals"] == 0

    q = pm.gquantiles("cnn_v", percentiles=[0.5, 0.9], intervals=scope, iterator=20)
    q_vals = np.asarray(q, dtype=float).ravel()
    assert len(q_vals) == 2 and q_vals[1] >= q_vals[0]

    hits = pm.gscreen(f"cnn_v > {q_vals[0]:.6f}", intervals=scope, iterator=20)
    assert hits is not None and len(hits) > 0

    cor = pm.gcor("cnn_v", "np.where(np.isnan(dense_track), 0, dense_track)", intervals=scope, iterator=20)
    assert np.isfinite(float(np.asarray(cor).ravel()[0]))

    dist = pm.gdist("cnn_v", [-np.inf, q_vals[0], np.inf], intervals=scope, iterator=20)
    assert int(np.sum(dist)) == 100


def test_gextract_variants_explicit_and_ism(device: str):
    if not hasattr(pm, "gextract_variants"):
        pytest.skip("gextract_variants requires pymisha >= 0.20")

    model = ToySeqCNN()
    pmnn.gvtrack_create_model(
        "cnn_ism", model, input_type="seq", window=100, out_window=100,
        head="h0", reduce="center", device=device, tiled=False,
        variant_reach=3,  # +/-3 bp around bin -> focused saturation ISM
    )
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [5000], "end": [5001]})

    # Saturation ISM over +/-3 bp
    ism = pm.gextract_variants("cnn_ism", intervals=iv, iterator=iv)
    assert ism is not None and len(ism) > 0
    # Check exact parity for the center position (pos == 5000)
    center_rows = ism[ism["pos"] == 5000].reset_index(drop=True)
    assert len(center_rows) == 3

    # Manual check of the 3 single-base mutations at pos=5000
    seq = pm.gseq_extract(pd.DataFrame({"chrom": [chrom0], "start": [4950], "end": [5050]}))[0]
    ohe_ref = pmnn.encode_sequences_to_onehot([seq], 100)
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    for _, row in center_rows.iterrows():
        ohe_alt = ohe_ref.copy()
        ohe_alt[0, :, 50] = 0.0
        ohe_alt[0, base_map[row["alt"]], 50] = 1.0
        with torch.inference_mode():
            y_ref = float(model.to(device)(torch.from_numpy(ohe_ref).to(device))["h0"][0, 50].cpu())
            y_alt = float(model.to(device)(torch.from_numpy(ohe_alt).to(device))["h0"][0, 50].cpu())
        np.testing.assert_allclose(row["cnn_ism.ref"], y_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(row["cnn_ism.alt"], y_alt, rtol=1e-5, atol=1e-5)

    # gextract_variants on a tiled="stitch" vtrack must force exact window mode for
    # both ref and alt, matching tiled=False identically!
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    pmnn.gvtrack_create_model(
        "ism_w", model, input_type="seq", window=100, out_window=100,
        head="h0", reduce="center", device=device, tiled=False, variant_reach=3,
    )
    pmnn.gvtrack_create_model(
        "ism_s", model, input_type="seq", window=100, out_window=100,
        head="h0", reduce="center", device=device, tiled="stitch",
        stitch_stride=50, stitch_blend="crop", variant_reach=3,
    )
    rw = pm.gextract_variants("ism_w", intervals=iv, iterator=iv).sort_values(["pos", "alt"]).reset_index(drop=True)
    rs = pm.gextract_variants("ism_s", intervals=iv, iterator=iv).sort_values(["pos", "alt"]).reset_index(drop=True)
    np.testing.assert_allclose(rs["ism_s.ref"].to_numpy(), rw["ism_w.ref"].to_numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(rs["ism_s.alt"].to_numpy(), rw["ism_w.alt"].to_numpy(), rtol=1e-6, atol=1e-6)


def test_active_head_filtering_cache_cleanup_and_multitasking(device: str):
    """Querying 1 head of a 3-head model computes ONLY that head, clears the shared
    cache on exit, and preserves caller's pm.CONFIG['multitasking'] setting."""
    from pymisha_nn import engine as _eng

    class SpyRunner(pmnn.GenericPyTorchRunner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.seen_heads: list[list[str]] = []

        def predict_windows(self, x_np, heads, *, rc_average=False):
            self.seen_heads.append(list(heads))
            return super().predict_windows(x_np, heads, rc_average=rc_average)

    prev_mt = pm.CONFIG.get("multitasking", True)
    pm.CONFIG["multitasking"] = True
    try:
        model = ToySeqCNN()
        runner = SpyRunner(model, in_window=100, out_window=100, device=device)
        pmnn.gvtrack_create_model("sp_h0", runner, window=100, head="h0", tiled=False)
        pmnn.gvtrack_create_model("sp_h1", runner, window=100, head="h1", tiled=False)
        pmnn.gvtrack_create_model("sp_sc", runner, window=100, head="scalar", tiled=False)

        chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
        iv = pd.DataFrame({"chrom": [chrom0], "start": [5000], "end": [5020]})

        # Query only sp_h0 -> must NOT compute h1 or scalar!
        _ = pm.gextract("sp_h0", intervals=iv, iterator=iv, progress=False)
        assert runner.seen_heads == [["h0"]], f"Unexpected heads computed: {runner.seen_heads}"
        assert len(_eng._SHARED_CACHE) == 0, "Shared cache must be cleared after query exit"
        assert pm.CONFIG["multitasking"] is True, "multitasking must be restored after CUDA query"

        # Query two heads together -> single shared pass with only those two heads
        runner.seen_heads.clear()
        _ = pm.gextract(["sp_h0", "sp_sc"], intervals=iv, iterator=iv, progress=False)
        assert runner.seen_heads == [["h0", "scalar"]]
        assert len(_eng._SHARED_CACHE) == 0
    finally:
        pm.CONFIG["multitasking"] = prev_mt


def test_validation_and_gvtrack_filter_rejection(device: str):
    """Vtrack name/clash validation and explicit NotImplementedError on gvtrack_filter."""
    model = ToySeqCNN()
    for bad_name in ("", "1bad", "bad-name", "has space"):
        raised = False
        try:
            pmnn.gvtrack_create_model(bad_name, model, window=100, head="h0", device=device)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid vtrack name {bad_name!r}"

    # Clash with an existing regular track in example DB
    raised = False
    try:
        pmnn.gvtrack_create_model("dense_track", model, window=100, head="h0", device=device)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError when vtrack clashes with existing regular track"

    # Clash with existing intervals set (if example DB has any)
    existing_ivs = pm.gintervals_ls()
    if existing_ivs:
        raised = False
        try:
            pmnn.gvtrack_create_model(existing_ivs[0], model, window=100, head="h0", device=device)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError when vtrack clashes with intervals set {existing_ivs[0]!r}"

    # gvtrack_filter must raise NotImplementedError rather than silently ignoring the filter
    pmnn.gvtrack_create_model("filt_vt", model, window=100, head="h0", device=device, tiled=False)
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    filt = pd.DataFrame({"chrom": [chrom0], "start": [5000], "end": [5010]})
    pm.gvtrack_filter("filt_vt", filt)
    iv = pd.DataFrame({"chrom": [chrom0], "start": [5000], "end": [5020]})
    raised_ni = False
    try:
        pm.gextract("filt_vt", intervals=iv, iterator=iv, progress=False)
    except NotImplementedError:
        raised_ni = True
    assert raised_ni, "Expected NotImplementedError when evaluating a filtered model vtrack"


def test_user_python_vars_in_expressions_after_install(device: str):
    """Regression test: Python variables in expression strings MUST keep working
    across all wrapped pymisha verbs after install(pm) — both without and with
    model vtracks — and must never leak hook._wrapped local names (args/active)."""
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [0], "end": [10_000]})
    thr = 0.2  # noqa: F841
    k = 3.0  # noqa: F841
    args = 2.5  # noqa: F841  (collides with hook._wrapped param name if frame not skipped!)
    breaks = [0.0, 0.1, 0.2, 0.5, 1.0]

    # 1. Non-model track queries using local Python variables
    df_e = pm.gextract("dense_track * k", intervals=iv, iterator=50, colnames=["v"], progress=False)
    df_e_ref = pm.gextract("dense_track * k", intervals=iv, iterator=50, colnames=["v"], progress=False, vars={"k": 3.0})
    np.testing.assert_allclose(df_e["v"].to_numpy(), df_e_ref["v"].to_numpy(), equal_nan=True)

    # Variable named 'args' must resolve to our float 2.5, NOT hook._wrapped's tuple!
    df_args = pm.gextract("dense_track * args", intervals=iv, iterator=50, colnames=["v"], progress=False)
    df_args_ref = pm.gextract("dense_track * 2.5", intervals=iv, iterator=50, colnames=["v"], progress=False)
    np.testing.assert_allclose(df_args["v"].to_numpy(), df_args_ref["v"].to_numpy(), equal_nan=True)

    sc = pm.gscreen("dense_track > thr", intervals=iv, iterator=50)
    sc_ref = pm.gscreen("dense_track > thr", intervals=iv, iterator=50, vars={"thr": 0.2})
    assert (sc is None) == (sc_ref is None)
    if sc is not None:
        assert len(sc) == len(sc_ref)

    su = pm.gsummary("dense_track * k", intervals=iv, iterator=50)
    su_ref = pm.gsummary("dense_track * k", intervals=iv, iterator=50, vars={"k": 3.0})
    np.testing.assert_allclose(float(su["Sum"]), float(su_ref["Sum"]))

    q = pm.gquantiles("dense_track * k", [0.5, 0.9], intervals=iv, iterator=50)
    q_ref = pm.gquantiles("dense_track * k", [0.5, 0.9], intervals=iv, iterator=50, vars={"k": 3.0})
    np.testing.assert_allclose(np.asarray(q, dtype=float), np.asarray(q_ref, dtype=float), equal_nan=True)

    gd = pm.gdist("dense_track * k", breaks, intervals=iv, iterator=50)
    gd_ref = pm.gdist("dense_track * k", breaks, intervals=iv, iterator=50, vars={"k": 3.0})
    np.testing.assert_array_equal(gd, gd_ref)

    mat = pm.gextract_matrix("dense_track * k", intervals=iv, iterator=50)
    mat_ref = pm.gextract_matrix("dense_track * 3.0", intervals=iv, iterator=50)
    np.testing.assert_allclose(mat, mat_ref, equal_nan=True)

    # Undefined variable whose name exists inside hook._wrapped ('active') MUST fail!
    raised_unk = False
    try:
        pm.gextract("dense_track * active", intervals=iv, iterator=50, progress=False)
    except ValueError:
        raised_unk = True
    assert raised_unk, "hook._wrapped local 'active' leaked into user expression namespace!"

    # 2. Model vtrack queries using local Python variables across all verbs
    pmnn.gvtrack_create_model("v_var", ToySeqCNN(), window=100, out_window=100, head="h0", device=device, tiled=False)
    iv2 = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [11_000]})
    scale = 2.0  # noqa: F841
    m_df = pm.gextract("v_var * scale", intervals=iv2, iterator=100, colnames=["v"], progress=False)
    m_ref = pm.gextract("v_var * 2.0", intervals=iv2, iterator=100, colnames=["v"], progress=False)
    np.testing.assert_allclose(m_df["v"].to_numpy(), m_ref["v"].to_numpy(), rtol=1e-5, atol=1e-5)

    m_su = pm.gsummary("v_var * scale", intervals=iv2, iterator=100)
    np.testing.assert_allclose(float(m_su["Sum"]), float(m_ref["v"].sum()), rtol=1e-5, atol=1e-4)

    m_q = pm.gquantiles("v_var * scale", [0.5], intervals=iv2, iterator=100)
    cutoff = float(np.asarray(m_q, dtype=float).ravel()[0])  # noqa: F841
    m_sc = pm.gscreen("v_var * scale > cutoff", intervals=iv2, iterator=100)
    assert m_sc is not None and len(m_sc) > 0

    m_mat = pm.gextract_matrix("v_var * scale", intervals=iv2, iterator=100)
    np.testing.assert_allclose(m_mat.ravel(), m_ref["v"].to_numpy(), rtol=1e-5, atol=1e-5)


def test_cherimoya_multigroup_signal_groups_mapping(device: str):
    """CherimoyaRunner maps track_idx across multi-group signal_groups=[2, 3] AND
    normalizes multi-channel (stranded) groups with one joint softmax across channels*length."""

    class MockCherimoya(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.signal_groups = [2, 3]
            self.trimming = 50

        def forward(self, x: torch.Tensor):
            b = x.shape[0]
            # 5 profile tracks with distinct logits across channels & positions, 2 group counts
            pos = torch.linspace(-1.0, 1.0, 100, device=x.device)
            prof = torch.zeros((b, 5, 100), dtype=torch.float32, device=x.device)
            for t in range(5):
                prof[:, t, :] = float(t) * 0.5 + pos
            cnts = torch.tensor([[3.0, 5.0]], dtype=torch.float32, device=x.device).expand(b, 2)
            return prof, cnts

    mock = MockCherimoya()
    r0 = pmnn.CherimoyaRunner(mock, track_idx=0, in_window=200, out_window=100, device=device)
    r1 = pmnn.CherimoyaRunner(mock, track_idx=1, in_window=200, out_window=100, device=device)
    r3 = pmnn.CherimoyaRunner(mock, track_idx=3, in_window=200, out_window=100, device=device)
    assert r0.group_idx == 0 and r1.group_idx == 0 and r3.group_idx == 1
    x = np.zeros((2, 4, 200), dtype=np.float32)
    o0 = r0.predict_windows(x, ["count", "profile", "profile_prob", "profile_counts"])
    o1 = r1.predict_windows(x, ["count", "profile", "profile_prob", "profile_counts"])
    o3 = r3.predict_windows(x, ["count", "profile"])
    np.testing.assert_allclose(o0["count"], [3.0, 3.0])
    np.testing.assert_allclose(o3["count"], [5.0, 5.0])
    # Stranded group [2] (tracks 0 & 1): joint softmax sums to 1.0 across both strands,
    # and summed profile_counts equals expm1(count)!
    prob_sum = o0["profile_prob"].sum(axis=-1) + o1["profile_prob"].sum(axis=-1)
    cnt_sum = o0["profile_counts"].sum(axis=-1) + o1["profile_counts"].sum(axis=-1)
    np.testing.assert_allclose(prob_sum, [1.0, 1.0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cnt_sum, np.expm1(o0["count"]), rtol=1e-5, atol=1e-4)
    # Channel 1 had higher logits (+0.5) than channel 0, so it must carry >50% of the mass
    assert float(o1["profile_prob"][0].sum()) > float(o0["profile_prob"][0].sum())
    assert pmnn.__version__ == "0.2.0"


def test_gtrack_create_from_model_multihead(device: str):
    """Materialize 2 CNN heads in one shared pass into a temporary isolated misha DB."""
    src_db = pm.gdb_info()["path"]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = os.path.join(tmpdir, "db_copy")
        shutil.copytree(src_db, tmp_db)
        pm.gsetroot(tmp_db)
        pmnn.invalidate_chrom_size_cache()
        pm.gvtrack_clear()

        model = ToySeqCNN()
        runner = pmnn.gvtrack_create_model(
            "m_h0", model, input_type="seq", window=100, out_window=100,
            head="h0", reduce="mean", supports_tiled=True, tile_flank=32,
            tiled=True, device=device,
        )
        pmnn.gvtrack_create_model(
            "m_h1", runner, input_type="seq", window=100, out_window=100,
            head="h1", reduce="mean", supports_tiled=True, tile_flank=32,
            tiled=True, device=device,
        )

        chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
        scope = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [12_000]})
        runner.reset_stats()
        created = pmnn.gtrack_create_from_model(
            {"pred.h0": "m_h0", "pred.h1": "m_h1"},
            description="Toy CNN materialized heads",
            intervals=scope,
            binsize=20,
            overwrite=True,
            attrs={"model": "ToySeqCNN", "source": "pymisha_nn"},
        )
        assert created == ["pred.h0", "pred.h1"]
        assert runner.n_forward_passes == 1  # Both heads materialized in ONE tiled pass!
        assert pm.gtrack_exists("pred.h0") and pm.gtrack_exists("pred.h1")
        assert pm.gtrack_attr_get("pred.h0", "model") == "ToySeqCNN"

        # Compare materialized tracks against live vtrack values
        cmp = pm.gextract(
            ["pred.h0", "m_h0", "pred.h1", "m_h1"],
            intervals=scope,
            iterator=20,
            colnames=["t0", "v0", "t1", "v1"],
            progress=False,
        )
        np.testing.assert_allclose(cmp["t0"].to_numpy(), cmp["v0"].to_numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(cmp["t1"].to_numpy(), cmp["v1"].to_numpy(), rtol=1e-5, atol=1e-5)

        # Safe overwrite: an exception during GPU compute must NOT destroy existing track!
        class FailingModel(nn.Module):
            def forward(self, x):
                raise RuntimeError("simulated GPU OOM during materialization")

        pmnn.gvtrack_create_model("m_fail", FailingModel(), window=100, out_window=100, device=device, tiled=False)
        raised_fail = False
        try:
            pmnn.gtrack_create_from_model(
                {"pred.h0": "m_fail"},
                description="should fail safely",
                intervals=scope,
                binsize=20,
                overwrite=True,
            )
        except RuntimeError:
            raised_fail = True
        assert raised_fail
        assert pm.gtrack_exists("pred.h0"), "Existing track was destroyed on failed overwrite!"
        after = pm.gextract("pred.h0", intervals=scope, iterator=20, colnames=["t0"], progress=False)
        np.testing.assert_allclose(after["t0"].to_numpy(), cmp["t0"].to_numpy(), rtol=1e-6, atol=1e-6)

        # Rollback safety: if the 2nd destination gtrack_mv fails mid-swap, BOTH original
        # pred.h0 and pred.h1 must be restored intact with no leftover temp/backup tracks!
        orig_mv = pm.gtrack_mv

        def _failing_second_dest_mv(src: str, dest: str) -> None:
            if src.startswith("pmnn_tmp_") and dest == "pred.h1":
                raise RuntimeError("simulated disk error on 2nd track swap")
            orig_mv(src, dest)

        pm.gtrack_mv = _failing_second_dest_mv
        raised_swap = False
        try:
            pmnn.gtrack_create_from_model(
                {"pred.h0": "m_h1", "pred.h1": "m_h0"},  # deliberately swapped heads
                description="should roll back cleanly",
                intervals=scope,
                binsize=20,
                overwrite=True,
            )
        except RuntimeError:
            raised_swap = True
        finally:
            pm.gtrack_mv = orig_mv
        assert raised_swap
        assert pm.gtrack_exists("pred.h0") and pm.gtrack_exists("pred.h1")
        rb = pm.gextract(["pred.h0", "pred.h1"], intervals=scope, iterator=20, colnames=["t0", "t1"], progress=False)
        np.testing.assert_allclose(rb["t0"].to_numpy(), cmp["t0"].to_numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(rb["t1"].to_numpy(), cmp["t1"].to_numpy(), rtol=1e-6, atol=1e-6)
        assert not any(t.startswith("pmnn_") for t in pm.gtrack_ls())

        # Sparse materialization path
        sp_iv = pd.DataFrame({"chrom": [chrom0, chrom0], "start": [10_000, 11_000], "end": [10_040, 11_040]})
        pmnn.gtrack_create_from_model(
            {"pred.sp": "m_h0"},
            description="Sparse CNN track",
            intervals=sp_iv,
            sparse=True,
            overwrite=True,
        )
        assert pm.gtrack_exists("pred.sp")
        sp_cmp = pm.gextract(["pred.sp", "m_h0"], intervals=sp_iv, iterator=sp_iv, colnames=["t", "v"], progress=False)
        np.testing.assert_allclose(sp_cmp["t"].to_numpy(), sp_cmp["v"].to_numpy(), rtol=1e-5, atol=1e-5)
