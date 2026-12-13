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
    assert pmnn.__version__ == "0.3.0"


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

        # Rollback safety: if the 2nd destination gtrack_mv fails mid-swap (staged Parquet/fallback path),
        # BOTH original pred.h0 and pred.h1 must be restored intact with no leftover temp/backup tracks!
        from unittest.mock import patch

        orig_mv = pm.gtrack_mv

        def _failing_second_dest_mv(src: str, dest: str) -> None:
            if src.startswith("pmnn_tmp_") and dest == "pred.h1":
                raise RuntimeError("simulated disk error on 2nd track swap")
            orig_mv(src, dest)

        pm.gtrack_mv = _failing_second_dest_mv
        raised_swap = False
        try:
            with patch("pymisha_nn.materialize._has_gtrack_writer", return_value=False):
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



# ---------------------------------------------------------------------------
# Code-review regression tests & invariance test matrix (#1–#16 + improvements)
# ---------------------------------------------------------------------------


def test_materialize_safety_rollback_and_cross_db(device: str):
    """Regressions #2, #11, and row-budgeted dense Parquet sharding + provenance."""
    from unittest.mock import patch

    src_db = pm.gdb_info()["path"]
    with tempfile.TemporaryDirectory() as tmpdir:
        genome_db = os.path.join(tmpdir, "genome")
        project_db = os.path.join(tmpdir, "project")
        shutil.copytree(src_db, genome_db)
        pm.gsetroot(genome_db)
        pmnn.invalidate_chrom_size_cache()
        pm.gvtrack_clear()

        chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
        iv = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [10_040]})
        scope_10k = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [20_000]})

        def const_pair(x: torch.Tensor) -> dict[str, torch.Tensor]:
            b, _, l = x.shape
            return {
                "a": torch.full((b, l), 7.0, device=x.device),
                "b": torch.full((b, l), 11.0, device=x.device),
            }

        r = pmnn.gvtrack_create_model("mat_a", const_pair, window=40, head="a", device=device, tiled=False)
        pmnn.gvtrack_create_model("mat_b", r, window=40, head="b", device=device, tiled=False)

        # 1. Sparse overwrite failure on 2nd head must leave BOTH original tracks + attrs intact!
        pmnn.gtrack_create_from_model(
            {"sp_a": "mat_a", "sp_b": "mat_b"},
            intervals=iv,
            sparse=True,
            overwrite=True,
            attrs={"tag": "orig_v1"},
        )
        orig_create_sparse = pm.gtrack_create_sparse
        calls = {"n": 0}

        def _fail_second_sparse(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("simulated sparse write failure on 2nd head")
            return orig_create_sparse(*args, **kwargs)

        with patch.object(pm, "gtrack_create_sparse", side_effect=_fail_second_sparse):
            raised = False
            try:
                pmnn.gtrack_create_from_model(
                    {"sp_a": "mat_b", "sp_b": "mat_a"},
                    intervals=iv,
                    sparse=True,
                    overwrite=True,
                    attrs={"tag": "new_v2"},
                )
            except OSError:
                raised = True
            assert raised

        assert pm.gtrack_exists("sp_a") and pm.gtrack_exists("sp_b")
        assert pm.gtrack_attr_get("sp_a", "tag") == "orig_v1"
        assert pm.gtrack_attr_get("sp_b", "tag") == "orig_v1"
        chk = pm.gextract(["sp_a", "sp_b"], intervals=iv, iterator=iv, colnames=["a", "b"], progress=False)
        np.testing.assert_allclose(chk["a"].to_numpy(), [7.0])
        np.testing.assert_allclose(chk["b"].to_numpy(), [11.0])
        assert not any(t.startswith("pmnn_") for t in (pm.gtrack_ls() or []))

        # 2. Fallback dense writer failure must also preserve original track intact!
        pmnn.gtrack_create_from_model(
            {"dn_a": "mat_a"},
            intervals=iv,
            binsize=20,
            sparse=False,
            overwrite=True,
            attrs={"tag": "dense_orig"},
        )
        with (
            patch("pymisha_nn.materialize._has_gtrack_writer", return_value=False),
            patch("pymisha_nn.materialize._has_parquet_streaming", return_value=False),
            patch.object(pm, "gtrack_create_dense", side_effect=OSError("simulated dense write error")),
        ):
            raised_dn = False
            try:
                pmnn.gtrack_create_from_model(
                    {"dn_a": "mat_b"},
                    intervals=iv,
                    binsize=20,
                    sparse=False,
                    overwrite=True,
                    attrs={"tag": "dense_new"},
                )
            except OSError:
                raised_dn = True
            assert raised_dn
        assert pm.gtrack_exists("dn_a")
        assert pm.gtrack_attr_get("dn_a", "tag") == "dense_orig"
        chk_dn = pm.gextract("dn_a", intervals=iv, iterator=20, colnames=["a"], progress=False)
        np.testing.assert_allclose(chk_dn["a"].to_numpy(), [7.0, 7.0])

        # 3. overwrite=False must re-check at publication time if destination appeared during inference!
        orig_gextract = pm.gextract

        def _gextract_with_concurrent_creator(*args, **kwargs):
            out = orig_gextract(*args, **kwargs)
            if not pm.gtrack_exists("race_dst"):
                pm.gtrack_create_sparse("race_dst", "concurrent", iv, values=[99.0])
            return out

        with patch.object(pm, "gextract", side_effect=_gextract_with_concurrent_creator):
            raised_race = False
            try:
                pmnn.gtrack_create_from_model(
                    "race_dst",
                    "mat_a",
                    intervals=iv,
                    binsize=20,
                    sparse=True,
                    overwrite=False,
                )
            except (FileExistsError, ValueError):
                raised_race = True
            assert raised_race, "overwrite=False must refuse a destination created during inference"
        race_val = pm.gextract("race_dst", intervals=iv, iterator=iv, colnames=["v"], progress=False)
        np.testing.assert_allclose(race_val["v"].to_numpy(), [99.0])
        assert not any(t.startswith("pmnn_") for t in (pm.gtrack_ls() or []))

        # 4. Row-budgeted dense Parquet chunking: force many small bin-aligned shards
        pmnn.gtrack_create_from_model(
            {"chunked.a": "mat_a", "chunked.b": "mat_b"},
            intervals=scope_10k,
            binsize=20,
            overwrite=True,
            max_rows_per_shard=80,  # 500 bins × 2 heads -> >12 bin-aligned shards
        )
        assert pm.gtrack_attr_get("chunked.a", "pymisha_nn.head") == "a"
        assert pm.gtrack_attr_get("chunked.b", "pymisha_nn.head") == "b"
        ch_cmp = pm.gextract(
            ["chunked.a", "chunked.b"], intervals=scope_10k, iterator=20, colnames=["a", "b"], progress=False
        )
        assert len(ch_cmp) == 500
        np.testing.assert_allclose(ch_cmp["a"].to_numpy(), 7.0)
        np.testing.assert_allclose(ch_cmp["b"].to_numpy(), 11.0)

        # 5. Cross-database overwrite (#11): genome DB + userpath=project must NOT delete
        #    or move a genome-owned track into project on either dense or sparse overwrite!
        if hasattr(pm, "gdb_create_linked") and hasattr(pm, "gtrack_dataset"):
            pm.gtrack_create_sparse("revPersist", "genome original", iv, values=[7.0])
            pm.gdb_create_linked(project_db, genome_db)
            pm.gdb_init(genome_db, userpath=project_db)
            pm.CONFIG["multitasking"] = False
            pmnn.invalidate_chrom_size_cache()
            pmnn.gvtrack_create_model("mat_proj", const_pair, window=40, head="b", device=device, tiled=False)

            for is_sparse in (False, True):
                raised_xdb = False
                try:
                    pmnn.gtrack_create_from_model(
                        "revPersist",
                        "mat_proj",
                        intervals=iv,
                        binsize=20,
                        sparse=is_sparse,
                        overwrite=True,
                    )
                except ValueError as exc:
                    raised_xdb = "database" in str(exc).lower()
                assert raised_xdb, f"Cross-DB overwrite (sparse={is_sparse}) must be refused!"

            # Reopen genome DB independently and verify revPersist is untouched!
            pm.gdb_init(genome_db)
            assert pm.gtrack_exists("revPersist"), "Original track disappeared from genome DB!"
            pers = pm.gextract("revPersist", intervals=iv, iterator=iv, colnames=["v"], progress=False)
            np.testing.assert_allclose(pers["v"].to_numpy(), [7.0])

            # Reopen project DB independently and verify revPersist was NOT moved there!
            pm.gdb_init(project_db)
            assert not pm.gtrack_exists("revPersist")


def test_column_independence_and_invariance_matrix(device: str):
    """Regression #3: adding another column (different reduce_scope or batch_size)
    must NEVER change another column's numeric result, while compatible siblings
    still share one forward pass."""
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [102], "end": [103]})

    def ramp(x: torch.Tensor) -> torch.Tensor:
        return torch.arange(x.shape[-1], device=x.device, dtype=x.dtype).expand(len(x), -1)

    opts = dict(window=100, tiled="stitch", stitch_stride=20, stitch_blend="crop", device=device)
    r = pmnn.gvtrack_create_model("ci_stitch", ramp, **opts)
    pmnn.gvtrack_create_model("ci_whole", r, reduce_scope="output_window", **opts)

    v_stitch_alone = float(pm.gextract("ci_stitch", intervals=iv, iterator=iv, progress=False).iloc[0, 3])
    v_whole_alone = float(pm.gextract("ci_whole", intervals=iv, iterator=iv, progress=False).iloc[0, 3])
    joint = pm.gextract(["ci_stitch", "ci_whole"], intervals=iv, iterator=iv, colnames=["s", "w"], progress=False)
    np.testing.assert_allclose(joint["s"].iloc[0], v_stitch_alone)
    np.testing.assert_allclose(joint["w"].iloc[0], v_whole_alone)
    # Specifically: stitch crop at 102 is 42.0, whole-window mean is 49.5
    np.testing.assert_allclose(v_stitch_alone, 42.0)
    np.testing.assert_allclose(v_whole_alone, 49.5)

    # Compatible window-mode siblings (interval vs output_window, both tiled=False) MUST still share 1 pass
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    r_win = pmnn.gvtrack_create_model("w_iv", ramp, window=100, tiled=False, device=device)
    pmnn.gvtrack_create_model("w_ow", r_win, window=100, tiled=False, reduce_scope="output_window")
    r_win.reset_stats()
    jwin = pm.gextract(["w_iv", "w_ow"], intervals=iv, iterator=iv, colnames=["a", "b"], progress=False)
    assert r_win.n_forward_passes == 1
    np.testing.assert_allclose(jwin["a"].iloc[0], 50.0)
    np.testing.assert_allclose(jwin["b"].iloc[0], 49.5)

    # Sibling with smaller batch_size must NOT have its batch_size ignored!
    class BatchSpyRunner(pmnn.GenericPyTorchRunner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.batch_sizes: list[int] = []

        def predict_windows(self, x_np, heads, *, rc_average=False):
            self.batch_sizes.append(len(x_np))
            return super().predict_windows(x_np, heads, rc_average=rc_average)

    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    spy = BatchSpyRunner(ramp, in_window=100, out_window=100, device=device)
    pmnn.gvtrack_create_model("bs_big", spy, window=100, tiled=False, batch_size=8)
    pmnn.gvtrack_create_model("bs_small", spy, window=100, tiled=False, batch_size=2)
    iv6 = pd.DataFrame({
        "chrom": [chrom0] * 6,
        "start": [1000 + 10 * i for i in range(6)],
        "end": [1005 + 10 * i for i in range(6)],
    })
    _ = pm.gextract(["bs_big", "bs_small"], intervals=iv6, iterator=iv6, progress=False)
    assert 6 in spy.batch_sizes and spy.batch_sizes.count(2) == 3

    # Track-input siblings with fill_nan=nan must still share 1 forward pass (NaN group-key equality)
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    tr_r = pmnn.gvtrack_create_model(
        "nan_h0",
        lambda x: {"h0": torch.zeros_like(x[:, 0, :]), "h1": torch.ones_like(x[:, 0, :])},
        input_type="tracks",
        tracks=["sparse_track"],
        track_binsize=20,
        window=200,
        head="h0",
        fill_nan=float("nan"),
        device=device,
        tiled=False,
    )
    pmnn.gvtrack_create_model(
        "nan_h1",
        tr_r,
        input_type="tracks",
        tracks=["sparse_track"],
        head="h1",
        fill_nan=float("nan"),
        tiled=False,
    )
    tr_r.reset_stats()
    iv_t = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [10_020]})
    res_t = pm.gextract(["nan_h0", "nan_h1"], intervals=iv_t, iterator=iv_t, colnames=["a", "b"], progress=False)
    assert tr_r.n_forward_passes == 1
    np.testing.assert_allclose(res_t["a"].iloc[0], 0.0)
    np.testing.assert_allclose(res_t["b"].iloc[0], 1.0)


def test_cherimoya_rc_strand_swap_and_safe_checkpoint(device: str):
    """Regressions #4, #7 (Cherimoya reuse), #9 (weights_only), and #14 (reused selector)."""

    class AsymStrandedCherimoya(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.signal_groups = [2, 1]

        def forward(self, x: torch.Tensor):
            b, _, l = x.shape
            pos = torch.arange(l, device=x.device, dtype=torch.float32)  # 0..L-1
            # Channel 0 (+): pos * 0.1
            # Channel 1 (-): 2.0 + pos * 0.2
            # Channel 2 (singleton): 5.0 + pos * 0.3
            c0 = (pos * 0.1).expand(b, l)
            c1 = (2.0 + pos * 0.2).expand(b, l)
            c2 = (5.0 + pos * 0.3).expand(b, l)
            prof = torch.stack([c0, c1, c2], dim=1)
            cnts = torch.tensor([[3.0, 4.0]], device=x.device).expand(b, 2)
            return prof, cnts

    m = AsymStrandedCherimoya()
    x_np = np.zeros((2, 4, 10), dtype=np.float32)

    r0 = pmnn.CherimoyaRunner(m, in_window=10, out_window=10, track_idx=0, device=device)
    r1 = pmnn.CherimoyaRunner(m, in_window=10, out_window=10, track_idx=1, device=device)
    r2 = pmnn.CherimoyaRunner(m, in_window=10, out_window=10, track_idx=2, device=device)

    # Exact manual RC reference: fwd channel i averaged with flipped RC partner channel
    with torch.inference_mode():
        p_all, c_all = m.to(device)(torch.from_numpy(x_np).to(device))
        grp0_prob = torch.softmax(p_all[:, 0:2, :].reshape(2, 20), dim=-1).reshape(2, 2, 10).cpu().numpy()
        grp1_prob = torch.softmax(p_all[:, 2, :], dim=-1).cpu().numpy()
        p_np = p_all.cpu().numpy()
        expm1_c = np.expm1(c_all.cpu().numpy())

    out0 = r0.predict_windows(x_np, ["count", "profile", "profile_prob", "profile_counts"], rc_average=True)
    out1 = r1.predict_windows(x_np, ["count", "profile", "profile_prob", "profile_counts"], rc_average=True)
    out2 = r2.predict_windows(x_np, ["count", "profile", "profile_prob", "profile_counts"], rc_average=True)

    # Group 0 (+, -): track 0 pairs with reversed track 1; track 1 pairs with reversed track 0
    np.testing.assert_allclose(out0["profile"], 0.5 * (p_np[:, 0, :] + p_np[:, 1, ::-1]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out1["profile"], 0.5 * (p_np[:, 1, :] + p_np[:, 0, ::-1]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out0["profile_prob"], 0.5 * (grp0_prob[:, 0, :] + grp0_prob[:, 1, ::-1]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out1["profile_prob"], 0.5 * (grp0_prob[:, 1, :] + grp0_prob[:, 0, ::-1]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        out0["profile_counts"],
        0.5 * (grp0_prob[:, 0, :] + grp0_prob[:, 1, ::-1]) * expm1_c[:, 0:1],
        rtol=1e-5,
        atol=1e-4,
    )
    # Singleton group 1: track 2 pairs with reversed track 2
    np.testing.assert_allclose(out2["profile"], 0.5 * (p_np[:, 2, :] + p_np[:, 2, ::-1]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out2["profile_prob"], 0.5 * (grp1_prob + grp1_prob[:, ::-1]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out2["count"], [4.0, 4.0])

    # Explicit inconsistent group_idx MUST be rejected (#4 secondary)
    for bad_t, bad_g in ((0, 1), (1, 1), (2, 0)):
        raised = False
        try:
            pmnn.CherimoyaRunner(m, in_window=10, out_window=10, track_idx=bad_t, group_idx=bad_g, device=device)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for inconsistent track_idx={bad_t}, group_idx={bad_g}"

    # Reusing a CherimoyaRunner preserves geometry (#7) and respects explicit track_idx (#14)!
    from pymisha import _shared

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [100], "end": [101]})

    class ConstPair(nn.Module):
        signal_groups = [2]

        def forward(self, x):
            return (
                torch.stack([torch.ones_like(x[:, 0, :]), 3.0 * torch.ones_like(x[:, 0, :])], dim=1),
                torch.ones_like(x[:, 0, :1]),
            )

    run0 = pmnn.CherimoyaRunner(ConstPair(), in_window=10, out_window=10, track_idx=0, device=device)
    r_same, _ = pmnn.gvtrack_create_cherimoya("ch_same", run0, heads="profile", reduce="mean", tiled=False)
    assert r_same is run0
    assert _shared._VTRACKS["ch_same"]["window"] == 10

    r_other, _ = pmnn.gvtrack_create_cherimoya(
        "ch_other", run0, track_idx=1, heads="profile", reduce="mean", tiled=False
    )
    assert r_other.model is run0.model and r_other.track_idx == 1
    assert _shared._VTRACKS["ch_other"]["window"] == 10
    val_other = float(pm.gextract("ch_other", intervals=iv, iterator=1, progress=False).iloc[0, 3])
    np.testing.assert_allclose(val_other, 3.0)

    # Reusing nondefault runner (track_idx=1) WITHOUT track_idx inherits track_idx=1!
    r_inh, _ = pmnn.gvtrack_create_cherimoya("ch_inh", r_other, heads="profile", reduce="mean", tiled=False)
    assert r_inh is r_other
    val_inh = float(pm.gextract("ch_inh", intervals=iv, iterator=1, progress=False).iloc[0, 3])
    np.testing.assert_allclose(val_inh, 3.0)

    # Conflicting in_window on reused runner MUST raise ValueError
    raised_w = False
    try:
        pmnn.gvtrack_create_cherimoya("ch_badw", run0, in_window=20, heads="profile")
    except ValueError:
        raised_w = True
    assert raised_w

    # Safe checkpoint loading (#9): refuse unrecognized safe files and legacy pickle unless opted in
    with tempfile.TemporaryDirectory() as tmpdir:
        bad_path = os.path.join(tmpdir, "bad.torch")
        torch.save({"foo": torch.zeros(2)}, bad_path)
        raised_bad = False
        try:
            pmnn.CherimoyaRunner(bad_path, device=device)
        except ValueError:
            raised_bad = True
        assert raised_bad

        legacy_path = os.path.join(tmpdir, "legacy.torch")
        torch.save(nn.Conv1d(4, 1, kernel_size=1), legacy_path)
        raised_leg = False
        try:
            pmnn.CherimoyaRunner(legacy_path, device=device)
        except ValueError as exc:
            raised_leg = "allow_unsafe_pickle" in str(exc)
        assert raised_leg, "Legacy pickled nn.Module must be refused unless allow_unsafe_pickle=True"

        r_leg = pmnn.CherimoyaRunner(legacy_path, device=device, allow_unsafe_pickle=True)
        assert isinstance(r_leg.model, nn.Conv1d)


def test_reduction_edge_cases(device: str):
    """Regression #5: callable reducer on 1-bin slices, cumsum NaN/Inf isolation, and lse infinities."""
    from pymisha_nn import engine as eng

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])

    def ramp(x: torch.Tensor) -> torch.Tensor:
        return torch.arange(x.shape[-1], device=x.device, dtype=x.dtype).expand(len(x), -1)

    # 1. Callable reducer MUST run on 1-bin slices (alone and mixed with wider intervals)
    for mode_kw in (
        dict(tiled=False),
        dict(tiled="stitch", stitch_stride=20, stitch_blend="crop"),
    ):
        pm.gvtrack_clear()
        pmnn.clear_model_cache()
        pmnn.gvtrack_create_model(
            "red_cb", ramp, window=100, reduce=lambda a: float(a.mean()) + 10.0, device=device, **mode_kw
        )
        pmnn.gvtrack_create_model("red_base", ramp, window=100, reduce="mean", device=device, **mode_kw)

        iv1 = pd.DataFrame({"chrom": [chrom0], "start": [102], "end": [103]})
        df1 = pm.gextract(["red_base", "red_cb"], intervals=iv1, iterator=iv1, colnames=["b", "c"], progress=False)
        np.testing.assert_allclose(df1["c"].to_numpy(), df1["b"].to_numpy() + 10.0)

        iv_mix = pd.DataFrame({"chrom": [chrom0, chrom0], "start": [102, 200], "end": [103, 210]})
        dfm = pm.gextract(["red_base", "red_cb"], intervals=iv_mix, iterator=iv_mix, colnames=["b", "c"], progress=False)
        np.testing.assert_allclose(dfm["c"].to_numpy(), dfm["b"].to_numpy() + 10.0)

    # 2. NaN and Inf inside a tile MUST NOT poison disjoint intervals
    tile = np.array([np.nan, 0.0, 1.0, 2.0, np.inf, 4.0, 5.0], dtype=np.float64)
    s_vals = eng._reduce_tile_intervals(
        tile, 0, np.array([0, 2, 4, 5]), np.array([2, 4, 6, 7]), out_bin_size=1, reduce="sum"
    )
    m_vals = eng._reduce_tile_intervals(
        tile, 0, np.array([0, 2, 4, 5]), np.array([2, 4, 6, 7]), out_bin_size=1, reduce="mean"
    )
    assert np.isnan(s_vals[0]) and np.isnan(m_vals[0])
    np.testing.assert_allclose(s_vals[1], 3.0)
    np.testing.assert_allclose(m_vals[1], 1.5)
    assert np.isposinf(s_vals[2]) and np.isposinf(m_vals[2])
    np.testing.assert_allclose(s_vals[3], 9.0)
    np.testing.assert_allclose(m_vals[3], 4.5)

    # 3. Log-sum-exp with -inf, +inf, and NaN in both 1D and 2D paths (with zero warnings)
    with warnings.catch_warnings(record=True) as lse_warns:
        warnings.simplefilter("always")
        assert eng._reduce_1d_slice(np.array([-np.inf, -np.inf]), "lse") == -np.inf
        assert eng._reduce_1d_slice(np.array([np.inf, 1.0]), "lse") == np.inf
        assert eng._reduce_1d_slice(np.array([np.inf, np.inf]), "lse") == np.inf
        assert np.isnan(eng._reduce_1d_slice(np.array([np.nan, 1.0]), "lse"))

        arr2d = np.array(
            [
                [-np.inf, -np.inf],
                [np.inf, 1.0],
                [np.inf, np.inf],
                [np.nan, 1.0],
                [0.0, 0.0],
            ],
            dtype=np.float64,
        )
        res2d = eng._reduce_2d_axis1(arr2d, "lse")
    assert not lse_warns, f"Unexpected warning in lse reduction: {[str(w.message) for w in lse_warns]}"
    assert res2d[0] == -np.inf
    assert res2d[1] == np.inf
    assert res2d[2] == np.inf
    assert np.isnan(res2d[3])
    np.testing.assert_allclose(res2d[4], np.log(2.0))


def test_odd_output_linear_stitch_and_nonunit_bins(device: str):
    """Regression #6: odd output width linear stitching overlap bounds AND
    default stride / bin alignment for odd out_window with out_bin_size > 1."""
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])

    def ramp(x: torch.Tensor) -> torch.Tensor:
        return torch.arange(x.shape[-1], device=x.device, dtype=x.dtype).expand(len(x), -1)

    # 1. Odd out_window=5, out_bin_size=1, stride=2, linear blend: full scope == subquery!
    pmnn.gvtrack_create_model(
        "odd_lin", ramp, window=5, out_window=5, tiled="stitch", stitch_stride=2, stitch_blend="linear", device=device
    )
    full = pm.gextract("odd_lin", intervals=pd.DataFrame({"chrom": [chrom0], "start": [100], "end": [110]}), iterator=1, progress=False)
    for pos in range(100, 110):
        sub = pm.gextract("odd_lin", intervals=pd.DataFrame({"chrom": [chrom0], "start": [pos], "end": [pos + 1]}), iterator=1, progress=False)
        np.testing.assert_allclose(sub.iloc[0, 3], full.iloc[pos - 100, 3], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(full.iloc[2, 3], 2.0, rtol=1e-6, atol=1e-6)

    # 2. Odd out_window=5, out_bin_size=2 with DEFAULT stitch_stride=None (must choose 4 bp, not 5 bp!)
    pm.gvtrack_clear()
    pmnn.clear_model_cache()

    def binned_ramp(x: torch.Tensor) -> torch.Tensor:
        return torch.arange(5, device=x.device, dtype=x.dtype).expand(len(x), -1)

    pmnn.gvtrack_create_model(
        "odd_bin2",
        binned_ramp,
        window=10,
        out_window=5,
        out_bin_size=2,
        tiled="stitch",
        stitch_blend="linear",
        device=device,
    )
    full2 = pm.gextract("odd_bin2", intervals=pd.DataFrame({"chrom": [chrom0], "start": [100], "end": [120]}), iterator=2, progress=False)
    assert len(full2) == 10 and np.all(np.isfinite(full2.iloc[:, 3].to_numpy()))
    for k in range(10):
        p = 100 + 2 * k
        sub2 = pm.gextract("odd_bin2", intervals=pd.DataFrame({"chrom": [chrom0], "start": [p], "end": [p + 2]}), iterator=2, progress=False)
        np.testing.assert_allclose(sub2.iloc[0, 3], full2.iloc[k, 3], rtol=1e-6, atol=1e-6)


def test_reused_track_runner_geometry_and_valid_conv_tiling(device: str):
    """Regression #7: reused track runner preserves genomic window in bp (not bins)
    and valid-convolution contiguous tiling accounts for intrinsic model trim."""
    from pymisha import _shared

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])

    # 1. Reused track-input runner keeps 400 bp window (NOT 20 bp!)
    seen_shapes: list[tuple[int, ...]] = []

    def track_fn(x: torch.Tensor) -> torch.Tensor:
        seen_shapes.append(tuple(x.shape))
        return x[:, 0, :]

    r_tr = pmnn.gvtrack_create_model(
        "tr_orig",
        track_fn,
        input_type="tracks",
        tracks=["dense_track"],
        track_binsize=20,
        window=400,
        device=device,
        tiled=False,
    )
    pmnn.gvtrack_create_model(
        "tr_reused",
        r_tr,
        input_type="tracks",
        tracks=["dense_track"],
        track_binsize=20,
        tiled=False,
    )
    assert _shared._VTRACKS["tr_orig"]["window"] == 400
    assert _shared._VTRACKS["tr_reused"]["window"] == 400

    # Conflicting override on reused runner must raise ValueError
    for bad_kw in (dict(window=200), dict(track_binsize=10)):
        raised = False
        try:
            pmnn.gvtrack_create_model(
                "tr_bad", r_tr, input_type="tracks", tracks=["dense_track"], tiled=False, **bad_kw
            )
        except ValueError:
            raised = True
        assert raised

    iv_tr = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [10_020]})
    df_tr = pm.gextract(["tr_orig", "tr_reused"], intervals=iv_tr, iterator=iv_tr, colnames=["a", "b"], progress=False)
    np.testing.assert_allclose(df_tr["a"].to_numpy(), df_tr["b"].to_numpy())
    assert seen_shapes == [(1, 1, 20)]

    # 2. Valid-convolution contiguous tiling (both odd k=3 and even k=4 asymmetric trim)
    for ksize, in_w, out_w, flank in ((3, 10, 8, 1), (3, 10, 8, 4), (4, 10, 7, 3)):
        pm.gvtrack_clear()
        pmnn.clear_model_cache()
        torch.manual_seed(17 + ksize)
        conv = nn.Conv1d(4, 1, kernel_size=ksize, padding=0)
        # Make kernel strongly position-asymmetric so any 1 bp shift fails loudly
        with torch.no_grad():
            for p in range(ksize):
                conv.weight[:, :, p] *= float(p + 1)
        rw = pmnn.GenericPyTorchRunner(
            conv, in_window=in_w, out_window=out_w, supports_tiled=True, tile_flank=flank, device=device
        )
        rt = pmnn.GenericPyTorchRunner(
            conv, in_window=in_w, out_window=out_w, supports_tiled=True, tile_flank=flank, device=device
        )
        pmnn.gvtrack_create_model("vc_w", rw, window=in_w, tiled=False, reduce="mean")
        pmnn.gvtrack_create_model("vc_t", rt, window=in_w, tiled=True, tile_flank=flank, reduce="mean")
        scope = pd.DataFrame({"chrom": [chrom0], "start": [5000], "end": [5060]})
        cmp = pm.gextract(["vc_w", "vc_t"], intervals=scope, iterator=1, colnames=["w", "t"], progress=False)
        assert len(cmp) == 60 and rt.n_tiles_scored == 1
        np.testing.assert_allclose(cmp["t"].to_numpy(), cmp["w"].to_numpy(), rtol=1e-5, atol=1e-5)


def test_registration_validation_and_atomic_multihead(device: str):
    """Regression #10: reject invalid configs upfront and keep multi-head registration atomic."""
    from pymisha import _shared

    model = ToySeqCNN()
    bad_cases = [
        dict(batch_size=-1),
        dict(batch_size=0),
        dict(batch_size=True),
        dict(tiled="stich"),
        dict(tiled=1),
        dict(stitch_blend="invalid"),
        dict(reduce="not_a_reducer"),
        dict(tile_size=0),
        dict(tile_flank=-1),
        dict(window=0),
    ]
    for kwargs in bad_cases:
        raised = False
        try:
            pmnn.gvtrack_create_model("bad_cfg", model, window=kwargs.pop("window", 100), device=device, **kwargs)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid registration kwargs {kwargs!r}"
        assert "bad_cfg" not in _shared._VTRACKS

    # Atomic multi-head registration: invalid 2nd head must NOT leave 1st head installed or overwritten!
    class DummyCheri(nn.Module):
        signal_groups = [1]

        def forward(self, x):
            return torch.zeros((len(x), 1, 10), device=x.device), torch.zeros((len(x), 1), device=x.device)

    pmnn.gvtrack_create_model("at_count", model, window=100, head="scalar", device=device, tiled=False)
    orig_cfg = _shared._VTRACKS["at_count"]
    raised_atom = False
    try:
        pmnn.gvtrack_create_cherimoya(
            "at", DummyCheri(), in_window=10, out_window=10, heads=("count", "nonexistent_head"), device=device
        )
    except ValueError:
        raised_atom = True
    assert raised_atom
    assert _shared._VTRACKS["at_count"] is orig_cfg, "Failed multi-head registration overwrote pre-existing entry!"

    raised_fresh = False
    try:
        pmnn.gvtrack_create_cherimoya(
            "at2", DummyCheri(), in_window=10, out_window=10, heads=("count", "nonexistent_head"), device=device
        )
    except ValueError:
        raised_fresh = True
    assert raised_fresh
    assert "at2_count" not in _shared._VTRACKS


def test_variants_import_order_and_exact_default_reach(device: str):
    """Regressions #12 and #13: import-order-safe gextract_variants + exact default reach filtering."""
    if not hasattr(pm, "gextract_variants"):
        pytest.skip("gextract_variants requires pymisha >= 0.20")

    from pymisha import variants as pm_variants

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])

    # 1. Import-order invariance (#12): calling the underlying unwrapped entry point
    #    (identical to `from pymisha import gextract_variants` before install(pm))
    #    must still force window mode on both ref and alt!
    def ramp(x: torch.Tensor) -> torch.Tensor:
        return torch.arange(x.shape[-1], device=x.device, dtype=x.dtype).expand(len(x), -1)

    pmnn.gvtrack_create_model(
        "var_ramp", ramp, window=100, tiled="stitch", stitch_stride=20, stitch_blend="crop",
        variant_reach=0, device=device,
    )
    iv1 = pd.DataFrame({"chrom": [chrom0], "start": [102], "end": [103]})
    for fn in (pm.gextract_variants, pm_variants.gextract_variants):
        res = fn("var_ramp", iv1, iterator=1)
        assert res is not None and len(res) == 3
        np.testing.assert_allclose(res["var_ramp.ref"].to_numpy(), 50.0)
        np.testing.assert_allclose(res["var_ramp.alt"].to_numpy(), 50.0)

    # 2. Exact default reach filtering (#13): wide bin [100, 140) with window=10 reads ONLY [115, 125)
    def ones(x: torch.Tensor) -> torch.Tensor:
        return torch.ones((len(x), x.shape[-1]), device=x.device, dtype=x.dtype)

    pmnn.gvtrack_create_model("var_small", ones, window=10, tiled=False, device=device)
    iv_wide = pd.DataFrame({"chrom": [chrom0], "start": [100], "end": [140]})
    res_wide = pm.gextract_variants("var_small", iv_wide, iterator=iv_wide)
    assert res_wide is not None
    assert int(res_wide["pos"].min()) == 115 and int(res_wide["pos"].max()) == 124
    assert len(res_wide) == 10 * 3

    # One-base bin [100, 101) with window=10 reads [95, 105)
    iv_one = pd.DataFrame({"chrom": [chrom0], "start": [100], "end": [101]})
    res_one = pm.gextract_variants("var_small", iv_one, iterator=iv_one)
    assert res_one is not None
    assert int(res_one["pos"].min()) == 95 and int(res_one["pos"].max()) == 104
    assert len(res_one) == 10 * 3

    # Chromosome boundary clipped interval [0, 10) with window=20 -> mid=5, read [-5, 15) clipped to [0, 15)
    pmnn.gvtrack_create_model("var_edge", ones, window=20, tiled=False, device=device)
    iv_edge = pd.DataFrame({"chrom": [chrom0], "start": [0], "end": [10]})
    res_edge = pm.gextract_variants("var_edge", iv_edge, iterator=iv_edge)
    assert res_edge is not None
    assert int(res_edge["pos"].min()) == 0 and int(res_edge["pos"].max()) == 14
    assert len(res_edge) == 15 * 3

    # Mixed expression (model + native PWM sequence vtrack): union retains PWM-only positions!
    pssm = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1]])
    pm.gvtrack_create("var_pwm", None, "pwm.max", pssm=pssm, bidirect=False)
    res_mix = pm.gextract_variants("var_small + var_pwm", iv_wide, iterator=iv_wide)
    assert res_mix is not None
    # PWM reads [100, 140 + 2) = [100, 142), which includes positions outside [115, 125)
    assert int(res_mix["pos"].min()) == 100 and int(res_mix["pos"].max()) == 141


def test_collapsed_shifted_intervals_and_2d_dim_projection(device: str):
    """Regressions #15 (collapsed shifted intervals -> NaN consistently across all modes)
    and #16 (gvtrack_iterator(dim=1|2) on 2D intervals)."""
    all_ch = pm.gintervals_all()
    chrom0 = str(all_ch["chrom"].iloc[0])
    chrom1 = str(all_ch["chrom"].iloc[1]) if len(all_ch) > 1 else chrom0

    def ones(x: torch.Tensor) -> torch.Tensor:
        return torch.ones((len(x), x.shape[-1]), device=x.device, dtype=x.dtype)

    # 1. Collapsed (zero-width & inverted) shifted intervals across window, tiled, and stitch modes
    for mode_kw in (
        dict(tiled=False),
        dict(tiled=True, supports_tiled=True, tile_flank=4),
        dict(tiled="stitch", stitch_stride=10, stitch_blend="crop"),
    ):
        for sh_s, sh_e in ((8, -8), (5, -5)):
            pm.gvtrack_clear()
            pmnn.clear_model_cache()
            pmnn.gvtrack_create_model(
                "emp_vt", ones, window=20, sshift=sh_s, eshift=sh_e, device=device, **mode_kw
            )
            iv_bad = pd.DataFrame({"chrom": [chrom0], "start": [100], "end": [110]})
            r_bad = pm.gextract("emp_vt", intervals=iv_bad, iterator=iv_bad, colnames=["v"], progress=False)
            assert np.isnan(r_bad["v"].iloc[0]), f"Collapsed interval must be NaN under {mode_kw}"

            # Mixed valid + collapsed intervals in the same batch/tile!
            iv_mix = pd.DataFrame({
                "chrom": [chrom0, chrom0, chrom0],
                "start": [100, 120, 160],
                "end": [110, 150, 170],
            })
            r_mix = pm.gextract("emp_vt", intervals=iv_mix, iterator=iv_mix, colnames=["v"], progress=False)
            r_mix = r_mix.sort_values("intervalID").reset_index(drop=True)
            assert np.isnan(r_mix["v"].iloc[0])
            np.testing.assert_allclose(r_mix["v"].iloc[1], 1.0)
            assert np.isnan(r_mix["v"].iloc[2])

    # 2. 2D interval projection via gvtrack_iterator(..., dim=1 | 2)
    pm.gvtrack_clear()
    pmnn.clear_model_cache()
    model = ToySeqCNN()
    r = pmnn.gvtrack_create_model("d_ax1", model, window=100, head="h0", device=device, tiled=False)
    pmnn.gvtrack_create_model("d_ax2", r, window=100, head="h0", tiled=False)
    pmnn.gvtrack_create_model("d_nodim", r, window=100, head="h0", tiled=False)
    pm.gvtrack_iterator("d_ax1", dim=1)
    pm.gvtrack_iterator("d_ax2", dim=2)

    cells = pd.DataFrame({
        "chrom1": [chrom0, chrom0],
        "start1": [1000, 3000],
        "end1": [1020, 3020],
        "chrom2": [chrom1, chrom0],
        "start2": [2000, 5000],
        "end2": [2020, 5020],
    })
    df_2d = pm.gextract(
        ["d_ax1", "d_ax2"], intervals=cells, iterator=cells, colnames=["a1", "a2"], progress=False
    ).sort_values("intervalID").reset_index(drop=True)

    iv1 = pd.DataFrame({"chrom": cells["chrom1"], "start": cells["start1"], "end": cells["end1"]})
    iv2 = pd.DataFrame({"chrom": cells["chrom2"], "start": cells["start2"], "end": cells["end2"]})
    ref1 = pm.gextract("d_nodim", intervals=iv1, iterator=iv1, colnames=["v"], progress=False).sort_values("intervalID")["v"].to_numpy()
    ref2 = pm.gextract("d_nodim", intervals=iv2, iterator=iv2, colnames=["v"], progress=False).sort_values("intervalID")["v"].to_numpy()

    np.testing.assert_allclose(df_2d["a1"].to_numpy(), ref1, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(df_2d["a2"].to_numpy(), ref2, rtol=1e-5, atol=1e-5)

    # Evaluating a 1D model vtrack on 2D intervals without dim=1|2 must raise ValueError (not KeyError)
    raised_2d = False
    try:
        pm.gextract("d_nodim", intervals=cells, iterator=cells, progress=False)
    except ValueError:
        raised_2d = True
    assert raised_2d


def test_synthetic_cuthead_v4_contracts(device: str):
    """Regressions #1, #8, and #14 on synthetic CutHeadV4 mocks covering:
    - 8-tuple base_fields() with h_lse
    - biophysical count_head_mode routing through forward_cond
    - bank-free (local_heads) model
    - right_end_mode='exact_joint' passing log_w4 to marginal_1d_probs + bond-aligned tiled lam_int
    - P_nuc queried alone in tiled=True (both nuc=True and nuc=False)
    - reusing CutHeadV4Runner with a different cond= selector
    """

    class _MockBias(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.center_mode = "ema"
            self.p = nn.Parameter(torch.zeros(1))

        def _raw(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, 0, :] * 0.2

        def forward(self, x: torch.Tensor):
            rL = self._raw(x)
            rR = self._raw(x.flip((1, 2))).flip((1,))
            return rL - 0.1, rR - 0.1

    class _MockPhysics(nn.Module):
        def __init__(self, right_end_mode: str = "exact_joint", scale: float = 1.0) -> None:
            super().__init__()
            self.right_end_mode = right_end_mode
            self.scale = scale
            self.tether_w_raw = nn.Parameter(torch.zeros(1))
            self.register_buffer("K_tether", torch.ones(1, 1, 3) / 3.0)
            self.tether_half = 1
            self.c_bg_raw = nn.Parameter(torch.zeros(1))
            self.seen_log_w4: list[bool] = []

        def marginal_1d_probs(self, logits_2d, log_R_sharp=None, log_w4=None):
            self.seen_log_w4.append(log_w4 is not None)
            b = logits_2d.shape[0]
            pL = torch.full((b, 1000), 0.1 * self.scale, device=logits_2d.device)
            pR = torch.full((b, 1000), (0.9 if log_w4 is not None else 0.5) * self.scale, device=logits_2d.device)
            return torch.stack([pL, pR], dim=1)

    class _MockLocalHeads(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("o_ref", torch.tensor(0.5))

        def dna_raw(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((len(x), 1, x.shape[-1]), 0.4, device=x.device)

        def fields(self, slot, O, c=0):
            g_loc = slot[:, 0, :] * (c + 1)
            p_mot = torch.full_like(O, 0.2)
            return g_loc, p_mot, p_mot, p_mot, None

    class _MockCutHead(nn.Module):
        def __init__(self, *, nuc: bool, has_bank: bool, count_mode: str) -> None:
            super().__init__()
            self.n_cond = 2
            self.cond_names = ["C0", "C1"]
            self.nuc = nuc
            self.count_head_mode = count_mode
            self.K = 2 if has_bank else 0
            self.mnase_bias = _MockBias()
            self.bank = None if not has_bank else _MockLocalHeads()
            self.local_heads = _MockLocalHeads()
            self.physics_c = nn.ModuleList([_MockPhysics("exact_joint", 1.0), _MockPhysics("exact_joint", 2.0)])
            self.count_heads = nn.ModuleList([nn.Linear(4, 1), nn.Linear(4, 1)])

        def backbone(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((len(x), 4, x.shape[-1]), 0.5, device=x.device)

        def openness(self, h: torch.Tensor) -> torch.Tensor:
            return torch.full((len(h), h.shape[-1]), 0.6, device=h.device)

        def nuc_protection(self, h: torch.Tensor, return_hazard: bool = False):
            pn = torch.full((len(h), h.shape[-1]), 0.25, device=h.device)
            if return_hazard:
                return pn, pn, pn
            return pn, pn

        def base_fields(self, x: torch.Tensor):
            h = self.backbone(x)
            h_out = h[:, :, 557:1557]
            h_pool = h_out.mean(dim=-1)
            h_lse = torch.logsumexp(h_out, dim=-1)
            O = self.openness(h)
            lbL, lbR = self.mnase_bias(x.float())
            slot = self.local_heads.dna_raw(x)
            if self.nuc:
                pn, _, hn = self.nuc_protection(h, return_hazard=True)
            else:
                pn, hn = None, None
            # 8-tuple!
            return O, lbL, lbR, slot, pn, hn, h_pool, h_lse

        def forward_cond(self, base, c=0, return_tracks=False):
            assert len(base) == 8, f"Expected full 8-tuple passed to forward_cond, got {len(base)}"
            O, lbL, lbR, slot, pn, _hn, h_pool, h_lse = base
            sl = slice(557, 1557)
            g_loc, p_mot, _, _, _ = self.local_heads.fields(slot, O, c=c)
            p_tot = (1.0 - (1.0 - p_mot) * (1.0 - pn)) if pn is not None else p_mot
            G = O * g_loc
            E = (1.0 - p_tot).clamp(min=1e-4)
            A = torch.full_like(O, 0.8 * (c + 1))
            beta_bond = torch.exp(0.5 * (lbL[:, 1:] + lbR[:, :-1]))
            lam_int = torch.nn.functional.pad(
                0.5 * (A[:, :-1] + A[:, 1:]) * 0.5 * (E[:, :-1] + E[:, 1:]) * beta_bond, (0, 1)
            )
            logits_2d = torch.zeros((len(O), 2, 1000), device=O.device)
            plc = torch.full((len(O),), 3.5 + float(c), device=O.device)
            tracks = {
                "G": G[:, sl],
                "G_local": g_loc[:, sl],
                "O": O[:, sl],
                "P": p_tot[:, sl],
                "P_motif": p_mot[:, sl],
                "P_nuc": pn[:, sl] if pn is not None else torch.zeros_like(p_mot[:, sl]),
                "E": E[:, sl],
                "A": A[:, sl],
                "lam_int": lam_int[:, sl],
                "log_beta_L": lbL[:, sl],
                "log_beta_R": lbR[:, sl],
                "log_phys_rate": torch.full((len(O),), 1.2 + float(c), device=O.device),
                "log_R_sharp": torch.zeros_like(O),
                "log_w4": torch.zeros((len(O), 2, 1000, 4), device=O.device),
            }
            return logits_2d, plc, tracks

    x = np.zeros((2, 4, 2114), dtype=np.float32)
    x[:, 0, ::2] = 1.0

    # 1. Bank-free + biophysical count head + 8-tuple + exact_joint log_w4 + P_nuc tiled=True
    m_nuc = _MockCutHead(nuc=True, has_bank=False, count_mode="biophysical")
    r_c0 = pmnn.CutHeadV4Runner(m_nuc, cond=0, device=device)
    out = r_c0.predict_windows(x, ["log1p_count", "G", "P_nuc", "prob_right", "lam_int"])
    np.testing.assert_allclose(out["log1p_count"], [3.5, 3.5])
    np.testing.assert_allclose(out["P_nuc"], 0.25)
    # exact_joint MUST pass log_w4 so prob_right is 0.9 (not fallback 0.5)!
    assert m_nuc.physics_c[0].seen_log_w4 == [True]
    np.testing.assert_allclose(out["prob_right"], 0.9)

    # P_nuc alone in tiled=True on BOTH nuc=True and nuc=False models
    x_tile = np.zeros((1, 4, 2214), dtype=np.float32)
    x_tile[:, 0, ::2] = 1.0
    t_pnuc = r_c0.predict_tile(x_tile, ["P_nuc"], flank=1057)
    assert t_pnuc["P_nuc"].shape == (100,)
    np.testing.assert_allclose(t_pnuc["P_nuc"], 0.25)

    # Tiled lam_int under right_end_mode="exact_joint" must use bond-aligned formula (NOT legacy beta_mid!)
    t_lam = r_c0.predict_tile(x_tile, ["lam_int"], flank=1057)["lam_int"]
    assert t_lam.shape == (100,) and np.all(np.isfinite(t_lam))
    # Verify bond-aligned beta_bond differs from legacy beta_mid on alternating A/N sequence
    lbL_t, lbR_t = r_c0._compute_mnase_bias(torch.from_numpy(x_tile).to(r_c0.device))
    beta_bond_expected = torch.exp(0.5 * (lbL_t[:, 1:] + lbR_t[:, :-1]))[0, 1057:1157].cpu().numpy()
    beta_mid_legacy = torch.exp(0.5 * (lbL_t + lbR_t))[0, 1057:1157].cpu().numpy()
    assert not np.allclose(beta_bond_expected, beta_mid_legacy)
    # Ratio of tiled lam_int to beta_bond must be constant (A_bond * E_bond is constant here)
    ratios = t_lam / beta_bond_expected
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-5, atol=1e-5)

    # nuc=False: P_nuc alone in tiled=True must return zeros (not KeyError)
    m_nonuc = _MockCutHead(nuc=False, has_bank=False, count_mode="biophysical")
    r_nonuc = pmnn.CutHeadV4Runner(m_nonuc, cond=0, device=device)
    t_pnuc0 = r_nonuc.predict_tile(x_tile, ["P_nuc"], flank=1057)
    assert t_pnuc0["P_nuc"].shape == (100,)
    np.testing.assert_allclose(t_pnuc0["P_nuc"], 0.0)

    # Reusing CutHeadV4Runner with a DIFFERENT cond= must score the requested condition (#14)
    r_c1, _ = pmnn.gvtrack_create_cuthead("ch_c1", r_c0, cond="C1", heads="log1p_count", tiled=False)
    assert r_c1.model is r_c0.model and r_c1.cond == 1
    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [2000], "end": [2020]})
    v_c1 = float(pm.gextract("ch_c1", intervals=iv, iterator=iv, progress=False).iloc[0, 3])
    np.testing.assert_allclose(v_c1, 4.5)


def test_hotpath_chrom_sizes_no_gdb_info_reread(device: str):
    """Improvement #2: hot-path gextract must not call pm.gdb_info() on chrom-size cache hits,
    and must still invalidate automatically on pm.gsetroot()."""
    from unittest.mock import patch

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [1000], "end": [1020]})
    pmnn.gvtrack_create_model(
        "hp_vt", lambda x: x.sum(dim=(1, 2)), window=20, device=device, tiled=False
    )
    # Warm chrom_sizes cache
    v0 = float(pm.gextract("hp_vt", intervals=iv, iterator=iv, progress=False).iloc[0, 3])

    # Subsequent calls MUST NOT invoke pm.gdb_info()!
    with patch.object(pm, "gdb_info", side_effect=AssertionError("gdb_info should not be called on cache hit")):
        v1 = float(pm.gextract("hp_vt", intervals=iv, iterator=iv, progress=False).iloc[0, 3])
    np.testing.assert_allclose(v1, v0)


_PM030_SHADOW_TEST_GLOBAL = 999.0


def test_pymisha_030_gpu_verbs_and_gextract_torch(device: str):
    """Verify pymisha >= 0.30 gextract_torch and device=... verbs work natively with model vtracks."""
    if not hasattr(pm, "gextract_torch"):
        pytest.skip("gextract_torch requires pymisha >= 0.29")

    import inspect

    if "device" not in inspect.signature(pm.gsummary).parameters:
        pytest.skip("device= on summary/screen/cor verbs requires pymisha >= 0.30")

    from pymisha_nn.engine import _SHARED_CACHE

    model = ToySeqCNN()
    runner = pmnn.gvtrack_create_model(
        "gpu_m0", model, input_type="seq", window=100, out_window=100,
        head="h0", reduce="mean", supports_tiled=True, tile_flank=32,
        tiled="auto", device=device,
    )
    pmnn.gvtrack_create_model(
        "gpu_m1", runner, input_type="seq", window=100, out_window=100,
        head="h1", reduce="mean", supports_tiled=True, tile_flank=32,
        tiled="auto", device=device,
    )
    # Also register an unused sibling head to verify active-head filtering on gextract_torch
    pmnn.gvtrack_create_model(
        "gpu_m2_unused", runner, input_type="seq", window=100, out_window=100,
        head="h2", reduce="mean", supports_tiled=True, tile_flank=32,
        tiled="auto", device=device,
    )

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    scope = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [12_000]})

    # Reference CPU gextract
    cpu_df = pm.gextract(
        ["gpu_m0", "gpu_m1", "dense_track"],
        intervals=scope,
        iterator=20,
        colnames=["m0", "m1", "dt"],
        progress=False,
    )

    # 1. gextract_torch: shared single forward pass + device tensors + exact parity + cache cleanup
    runner.reset_stats()
    torch_res = pm.gextract_torch(
        ["gpu_m0", "gpu_m1", "dense_track"],
        intervals=scope,
        iterator=20,
        colnames=["m0", "m1", "dt"],
        device=device,
    )
    assert runner.n_forward_passes == 1, f"Expected 1 shared pass in gextract_torch, got {runner.n_forward_passes}"
    assert len(_SHARED_CACHE) == 0, "Model cache must clear after gextract_torch"
    assert isinstance(torch_res["m0"], torch.Tensor)
    assert torch_res["m0"].device.type == torch.device(device).type
    np.testing.assert_allclose(torch_res["m0"].cpu().numpy(), cpu_df["m0"].to_numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(torch_res["m1"].cpu().numpy(), cpu_df["m1"].to_numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        torch_res["dt"].cpu().numpy(), cpu_df["dt"].to_numpy(), rtol=1e-5, atol=1e-5, equal_nan=True
    )

    # 2. gextract(..., device=device)
    runner.reset_stats()
    gpu_df = pm.gextract(
        ["gpu_m0", "gpu_m1", "dense_track"],
        intervals=scope,
        iterator=20,
        colnames=["m0", "m1", "dt"],
        device=device,
        progress=False,
    )
    assert runner.n_forward_passes == 1
    assert len(_SHARED_CACHE) == 0
    np.testing.assert_allclose(gpu_df["m0"].to_numpy(), cpu_df["m0"].to_numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gpu_df["m1"].to_numpy(), cpu_df["m1"].to_numpy(), rtol=1e-5, atol=1e-5)

    # 3. gsummary, gquantiles, gscreen, gcor, gdist, gpartition, glookup, gextract_matrix on device=
    summ_cpu = pm.gsummary("gpu_m0", intervals=scope, iterator=20)
    summ_gpu = pm.gsummary("gpu_m0", intervals=scope, iterator=20, device=device)
    np.testing.assert_allclose(summ_gpu.to_numpy(), summ_cpu.to_numpy(), rtol=1e-5, atol=1e-5, equal_nan=True)

    q_cpu = pm.gquantiles("gpu_m0", [0.25, 0.5, 0.75], intervals=scope, iterator=20)
    q_gpu = pm.gquantiles("gpu_m0", [0.25, 0.5, 0.75], intervals=scope, iterator=20, device=device)
    np.testing.assert_allclose(np.asarray(q_gpu, dtype=float), np.asarray(q_cpu, dtype=float), rtol=1e-5, atol=1e-5)

    med = float(np.asarray(q_gpu, dtype=float).ravel()[1])
    sc_cpu = pm.gscreen(f"gpu_m0 > {med:.6f}", intervals=scope, iterator=20)
    sc_gpu = pm.gscreen(f"gpu_m0 > {med:.6f}", intervals=scope, iterator=20, device=device)
    assert len(sc_gpu) == len(sc_cpu)
    np.testing.assert_array_equal(sc_gpu["start"].to_numpy(), sc_cpu["start"].to_numpy())

    cor_cpu = pm.gcor("gpu_m0", "np.where(np.isnan(dense_track), 0, dense_track)", intervals=scope, iterator=20)
    cor_gpu = pm.gcor(
        "gpu_m0", "np.where(np.isnan(dense_track), 0, dense_track)", intervals=scope, iterator=20, device=device
    )
    np.testing.assert_allclose(
        np.asarray(cor_gpu, dtype=float), np.asarray(cor_cpu, dtype=float), rtol=1e-5, atol=1e-5
    )

    breaks = [-1e9, med, 1e9]
    dist_cpu = pm.gdist("gpu_m0", breaks, intervals=scope, iterator=20)
    dist_gpu = pm.gdist("gpu_m0", breaks, intervals=scope, iterator=20, device=device)
    np.testing.assert_allclose(dist_gpu, dist_cpu)

    part_cpu = pm.gpartition("gpu_m0", breaks, intervals=scope, iterator=20)
    part_gpu = pm.gpartition("gpu_m0", breaks, intervals=scope, iterator=20, device=device)
    assert len(part_gpu) == len(part_cpu)

    lu_cpu = pm.glookup([10.0, 20.0], "gpu_m0", breaks, intervals=scope, iterator=20)
    lu_gpu = pm.glookup([10.0, 20.0], "gpu_m0", breaks, intervals=scope, iterator=20, device=device)
    np.testing.assert_allclose(lu_gpu["value"].to_numpy(), lu_cpu["value"].to_numpy())

    mat_cpu = pm.gextract_matrix("gpu_m0", intervals=scope, iterator=20)
    mat_gpu = pm.gextract_matrix("gpu_m0", intervals=scope, iterator=20, device=device)
    np.testing.assert_allclose(mat_gpu, mat_cpu, rtol=1e-5, atol=1e-5)

    # 4. gtrack_create(..., device=device) in a temp DB
    src_db = pm.gdb_info()["path"]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = os.path.join(tmpdir, "db")
        shutil.copytree(src_db, tmp_db)
        pm.gsetroot(tmp_db)
        pmnn.invalidate_chrom_size_cache()
        pm.gvtrack_clear()
        pmnn.gvtrack_create_model(
            "tc_m0", model, input_type="seq", window=100, out_window=100,
            head="h0", reduce="mean", supports_tiled=True, tile_flank=32,
            tiled="auto", device=device,
        )
        pm.gtrack_create("gpu_created_m0", "from gpu model", "tc_m0", iterator=1000, device=device)
        assert pm.gtrack_exists("gpu_created_m0")
        chk_df = pm.gextract(
            ["gpu_created_m0", "tc_m0"],
            intervals=pd.DataFrame({"chrom": [chrom0], "start": [0], "end": [10_000]}),
            iterator=1000,
            colnames=["disk", "live"],
            progress=False,
        )
        np.testing.assert_allclose(chk_df["disk"].to_numpy(), chk_df["live"].to_numpy(), rtol=1e-5, atol=1e-5)
    if hasattr(pm, "gpu_clear"):
        pm.gpu_clear()


def test_pymisha_030_gtrack_writer_and_fasta_gsetroot(device: str):
    """Verify gtrack_writer native dense path (zero Parquet) and FASTA-only gsetroot inference."""
    from unittest.mock import patch

    if not hasattr(pm, "gtrack_writer"):
        pytest.skip("gtrack_writer requires pymisha >= 0.28")

    # 1. Verify gtrack_create_from_model uses gtrack_writer without Parquet or gtrack_create_dense
    src_db = pm.gdb_info()["path"]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = os.path.join(tmpdir, "db")
        shutil.copytree(src_db, tmp_db)
        pm.gsetroot(tmp_db)
        pmnn.invalidate_chrom_size_cache()
        pm.gvtrack_clear()

        chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
        scope = pd.DataFrame({"chrom": [chrom0], "start": [10_000], "end": [10_200]})
        model = ToySeqCNN()
        r = pmnn.gvtrack_create_model(
            "gw_h0", model, window=100, out_window=100, head="h0", reduce="mean", device=device, tiled=False
        )
        pmnn.gvtrack_create_model(
            "gw_h1", r, window=100, out_window=100, head="h1", reduce="mean", device=device, tiled=False
        )

        with (
            patch("pymisha_nn.materialize._has_parquet_streaming", return_value=False),
            patch.object(pm, "gtrack_create_dense", side_effect=AssertionError("should use gtrack_writer")),
        ):
            pmnn.gtrack_create_from_model(
                {"gw.a": "gw_h0", "gw.b": "gw_h1"},
                intervals=scope,
                binsize=20,
                overwrite=True,
                attrs={"tag": "gw_v1"},
            )

        assert pm.gtrack_exists("gw.a") and pm.gtrack_exists("gw.b")
        assert pm.gtrack_attr_get("gw.a", "tag") == "gw_v1"
        assert pm.gtrack_attr_get("gw.a", "pymisha_nn.head") == "h0"
        assert pm.gtrack_attr_get("gw.b", "pymisha_nn.head") == "h1"

        cmp_df = pm.gextract(
            ["gw.a", "gw.b", "gw_h0", "gw_h1"],
            intervals=scope,
            iterator=20,
            colnames=["da", "db", "la", "lb"],
            progress=False,
        )
        np.testing.assert_allclose(cmp_df["da"].to_numpy(), cmp_df["la"].to_numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(cmp_df["db"].to_numpy(), cmp_df["lb"].to_numpy(), rtol=1e-5, atol=1e-5)

        # Rollback on overwrite=True failure inside gtrack_writer leaves original tracks intact
        with patch.object(pm, "gextract", side_effect=RuntimeError("boom during writer inference")):
            raised = False
            try:
                pmnn.gtrack_create_from_model(
                    {"gw.a": "gw_h1", "gw.b": "gw_h0"},
                    intervals=scope,
                    binsize=20,
                    overwrite=True,
                    attrs={"tag": "gw_v2"},
                )
            except RuntimeError:
                raised = True
            assert raised
        assert pm.gtrack_attr_get("gw.a", "tag") == "gw_v1"
        chk_after = pm.gextract("gw.a", intervals=scope, iterator=20, colnames=["da"], progress=False)
        np.testing.assert_allclose(chk_after["da"].to_numpy(), cmp_df["la"].to_numpy(), rtol=1e-5, atol=1e-5)

        # Publish-time overwrite=False race check inside gtrack_writer
        orig_gextract = pm.gextract

        def _race_create(*args, **kwargs):
            out = orig_gextract(*args, **kwargs)
            if not pm.gtrack_exists("gw_race"):
                pm.gtrack_create_sparse("gw_race", "concurrent", scope.iloc[:1], values=[42.0])
            return out

        with patch.object(pm, "gextract", side_effect=_race_create):
            raised_race = False
            try:
                pmnn.gtrack_create_from_model(
                    "gw_race", "gw_h0", intervals=scope, binsize=20, overwrite=False
                )
            except (FileExistsError, ValueError):
                raised_race = True
            assert raised_race
        rv = pm.gextract("gw_race", intervals=scope.iloc[:1], iterator=scope.iloc[:1], colnames=["v"], progress=False)
        np.testing.assert_allclose(rv["v"].to_numpy(), [42.0])

        # 2. FASTA-only gsetroot (pymisha >= 0.30)
        if hasattr(pm._shared, "_FASTA"):
            fa_path = os.path.join(tmpdir, "mini.fa")
            fai_path = fa_path + ".fai"
            seq = ("ACGTACGTNN" * 200)  # 2000 bp
            with open(fa_path, "w") as fh:
                fh.write(">contig1\n")
                for i in range(0, len(seq), 80):
                    fh.write(seq[i : i + 80] + "\n")
            # Standard .fai: name, length, offset (after '>contig1\n' = 9), line_bases=80, line_width=81
            with open(fai_path, "w") as fh:
                fh.write(f"contig1\t{len(seq)}\t9\t80\t81\n")

            pm.gsetroot(fa_path)
            pm.gvtrack_clear()
            pmnn.gvtrack_create_model(
                "fa_m", model, window=100, out_window=100, head="h0", reduce="mean",
                device=device, tiled=False, variant_reach=2,
            )
            fa_iv = pd.DataFrame({"chrom": ["contig1"], "start": [500], "end": [600]})
            fa_df = pm.gextract("fa_m", intervals=fa_iv, iterator=20, colnames=["v"], progress=False)
            assert len(fa_df) == 5 and np.all(np.isfinite(fa_df["v"].to_numpy()))

            fa_torch = pm.gextract_torch("fa_m", intervals=fa_iv, iterator=20, colnames=["v"], device=device)
            np.testing.assert_allclose(fa_torch["v"].cpu().numpy(), fa_df["v"].to_numpy(), rtol=1e-5, atol=1e-5)

            fa_var = pm.gextract_variants(
                "fa_m",
                intervals=pd.DataFrame({"chrom": ["contig1"], "start": [500], "end": [501]}),
                iterator=1,
            )
            assert fa_var is not None and len(fa_var) > 0


def test_pymisha_030_namespace_and_gwith_vtracks(device: str):
    """Verify pymisha >= 0.30 _hidden_globals scoping is preserved and gwith_vtracks works."""
    from pymisha import expr as pm_expr

    if not hasattr(pm_expr, "_is_pymisha_frame") or not hasattr(pm, "gwith_vtracks"):
        pytest.skip("Requires pymisha >= 0.30 (_is_pymisha_frame and gwith_vtracks)")

    chrom0 = str(pm.gintervals_all()["chrom"].iloc[0])
    iv = pd.DataFrame({"chrom": [chrom0], "start": [0], "end": [1000]})

    # Enclosing function defines _PM030_SHADOW_TEST_GLOBAL as a local that inner() does NOT reference:
    # pymisha 0.30.2 must hide the module global _PM030_SHADOW_TEST_GLOBAL rather than silently reading 999.0.
    def outer():
        _PM030_SHADOW_TEST_GLOBAL = 123.0  # noqa: F841

        def inner():
            return pm.gextract("dense_track * _PM030_SHADOW_TEST_GLOBAL", intervals=iv, iterator=50, progress=False)

        return inner()

    raised = False
    try:
        outer()
    except (ValueError, NameError, pm.error):
        raised = True
    assert raised, "pymisha 0.30 _hidden_globals must not be bypassed by pymisha_nn hook!"

    # gwith_vtracks cleanly restores model vtracks on exit
    pm.gvtrack_clear()
    with pm.gwith_vtracks():
        pmnn.gvtrack_create_model(
            "scoped_m", ToySeqCNN(), window=100, out_window=100, head="h0", device=device, tiled=False
        )
        assert "scoped_m" in pm.gvtrack_ls()
        df = pm.gextract("scoped_m", intervals=iv, iterator=100, colnames=["v"], progress=False)
        assert len(df) == 10
    assert "scoped_m" not in pm.gvtrack_ls()
