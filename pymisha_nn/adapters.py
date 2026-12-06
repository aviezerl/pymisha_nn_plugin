"""Model runners and registration APIs for pymisha_nn.

Provides:
- ``GenericPyTorchRunner``: wraps any PyTorch ``nn.Module`` or Python callable
  for DNA-sequence or multi-track CNNs.
- ``CutHeadV4Runner``: first-class adapter for biophysical ``CutHeadV4`` models
  (exposing ``log1p_count``, ``G``, ``G_local``, ``P_motif``, ``P``, ``P_nuc``,
  ``O``, ``A``, ``E``, ``lam_int``, ``log_beta_L``, ``log_beta_R``,
  ``log_beta_L_raw``, ``log_beta_R_raw``, ``occ_dna:k``, ``prob_left``,
  ``prob_right``, ``log_phys_rate``), with deterministic frozen bias centering
  for legacy ``batch``-centered checkpoints and support for both legacy and
  newer ``right_end_mode="exact"`` checkpoints.
- ``CherimoyaRunner``: adapter for Cherimoya 0.2.x / 0.3.x checkpoints
  (including multi-group / stranded ``signal_groups`` models).
- ``gvtrack_create_model``, ``gvtrack_create_cuthead``, ``gvtrack_create_cherimoya``.
"""

from __future__ import annotations

import copy
import inspect
import numbers
import os
import re
import sys
import warnings
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .engine import ModelRunner, clear_model_cache
from .hook import install
from .inputs import extract_seq_windows_onehot

_VTRACK_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.]*$")


def _validate_vtrack_name(pm: Any, vtrack_name: str) -> None:
    """Mirror pymisha's ``gvtrack_create`` name and clash validation."""
    if not isinstance(vtrack_name, str) or not vtrack_name:
        raise ValueError("vtrack_name must be a non-empty string")
    if not _VTRACK_NAME_RE.match(vtrack_name):
        raise ValueError(
            f"Invalid virtual track name {vtrack_name!r}: must start with a letter "
            "and contain only letters, digits, underscores, and dots"
        )
    # Check clash against active DB tracks / intervals sets (when a DB is attached)
    from pymisha import _shared

    if getattr(_shared, "_GROOT", None) is not None:
        if pm.gtrack_exists(vtrack_name):
            raise ValueError(
                f"Cannot create virtual track: regular track named {vtrack_name} already exists"
            )
        if pm.gintervals_exists(vtrack_name):
            raise ValueError(
                f"Cannot create virtual track: intervals named {vtrack_name} already exists"
            )


def _register_model_vtrack(
    pm: Any,
    vtrack_name: str,
    *,
    runner: ModelRunner,
    head: str,
    input_type: str = "seq",
    tracks: Sequence[str] | None = None,
    track_binsize: int | None = None,
    fill_nan: float = 0.0,
    window: int | None = None,
    reduce: str | Callable[[np.ndarray], float] = "mean",
    reduce_scope: str = "interval",
    rc_average: bool = False,
    batch_size: int = 128,
    tiled: bool | str = "auto",
    tile_size: int = 32768,
    tile_flank: int | None = None,
    stitch_stride: int | None = None,
    stitch_blend: str = "auto",
    sshift: int = 0,
    eshift: int = 0,
    variant_reach: int | tuple[int, int] | None = None,
) -> None:
    """Validate and insert a ``kind='model'`` entry into ``pymisha._shared._VTRACKS``."""
    install(pm)
    from pymisha import _shared

    _validate_vtrack_name(pm, vtrack_name)
    if input_type not in ("seq", "tracks"):
        raise ValueError(f"input_type must be 'seq' or 'tracks', got {input_type!r}")
    if input_type == "tracks":
        if not tracks:
            raise ValueError("tracks must be a non-empty list of track names when input_type='tracks'")
        if track_binsize is None or int(track_binsize) <= 0:
            raise ValueError("track_binsize must be a positive integer when input_type='tracks'")
        if rc_average:
            raise ValueError("rc_average=True is only valid for input_type='seq'")
    if reduce_scope not in ("interval", "output_window"):
        raise ValueError(f"reduce_scope must be 'interval' or 'output_window', got {reduce_scope!r}")

    w = int(window if window is not None else runner.in_window)
    flank = int(tile_flank if tile_flank is not None else runner.tile_flank)

    cfg: dict[str, Any] = {
        "kind": "model",
        "src": None,
        "func": "model",
        "params": {
            "head": head,
            "input_type": input_type,
            "window": w,
            "device": str(runner.device),
        },
        "sshift": int(sshift),
        "eshift": int(eshift),
        "filter": None,
        "filter_key": None,
        "filter_stats": None,
        # pymisha_nn payload
        "runner": runner,
        "head": str(head),
        "input_type": input_type,
        "tracks": list(tracks) if tracks is not None else None,
        "track_binsize": int(track_binsize) if track_binsize is not None else None,
        "fill_nan": float(fill_nan),
        "window": w,
        "reduce": reduce,
        "reduce_scope": reduce_scope,
        "rc_average": bool(rc_average),
        "batch_size": int(batch_size),
        "tiled": tiled,
        "tile_size": int(tile_size),
        "tile_flank": flank,
        "stitch_stride": int(stitch_stride) if stitch_stride is not None else None,
        "stitch_blend": str(stitch_blend),
        "variant_reach": variant_reach,
    }
    _shared._VTRACKS[vtrack_name] = cfg
    clear_model_cache()


# ---------------------------------------------------------------------------
# Generic PyTorch nn.Module / callable runner
# ---------------------------------------------------------------------------


def _extract_head_from_raw(raw: Any, head: str) -> torch.Tensor | np.ndarray:
    """Resolve *head* from a raw model output (Tensor, dict, tuple/list)."""
    if isinstance(raw, dict):
        if head in raw:
            return raw[head]
        raise KeyError(f"Head {head!r} not in model output keys {sorted(raw.keys())}")
    if isinstance(raw, (tuple, list)):
        if head == "default":
            return raw[0]
        if head.isdigit():
            return raw[int(head)]
        raise KeyError(f"Tuple/list model output expects head='default' or integer index, got {head!r}")
    if head in ("default", "0"):
        return raw
    if head.startswith("ch:"):
        ch = int(head.split(":", 1)[1])
        return raw[:, ch]
    raise KeyError(f"Cannot resolve head {head!r} on tensor output of shape {getattr(raw, 'shape', None)}")


def _to_numpy_2d_or_1d(val: Any) -> np.ndarray:
    if isinstance(val, torch.Tensor):
        arr = val.detach().float().cpu().numpy()
    else:
        arr = np.asarray(val, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[1] == 1:
        arr = arr[:, 0, :]
    elif arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    return arr


class GenericPyTorchRunner(ModelRunner):
    """Wrap any PyTorch ``nn.Module`` or callable into a ``ModelRunner``."""

    def __init__(
        self,
        model: nn.Module | Callable[[torch.Tensor], Any],
        *,
        in_window: int,
        out_window: int | None = None,
        out_bin_size: int = 1,
        output_transform: Callable[[Any], Any] | None = None,
        supports_tiled: bool = False,
        tile_flank: int | None = None,
        device: str | torch.device = "cuda",
        amp_dtype: str | torch.dtype | None = None,
        rc_swap_pairs: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            in_window=in_window,
            out_window=out_window,
            out_bin_size=out_bin_size,
            tile_flank=tile_flank,
            device=device,
            amp_dtype=amp_dtype,
            rc_swap_pairs=rc_swap_pairs,
        )
        self.model = model
        self.output_transform = output_transform
        self._supports_tiled = bool(supports_tiled)
        if isinstance(self.model, nn.Module):
            self.model.to(self.device)
            self.model.eval()

    def supports_tiled_heads(self, heads: Sequence[str], *, strict: bool = True) -> bool:
        return self._supports_tiled

    def _run_raw(self, x_t: torch.Tensor, heads: Sequence[str]) -> dict[str, np.ndarray]:
        with torch.inference_mode(), self._autocast_ctx():
            raw = self.model(x_t)
            if self.output_transform is not None:
                raw = self.output_transform(raw)
        out: dict[str, np.ndarray] = {}
        for h in heads:
            out[h] = _to_numpy_2d_or_1d(_extract_head_from_raw(raw, h))
        return out

    def predict_windows(
        self,
        x_np: np.ndarray,
        heads: Sequence[str],
        *,
        rc_average: bool = False,
    ) -> dict[str, np.ndarray]:
        needed = sorted(
            set(heads)
            | ({self.rc_swap_pairs[h] for h in heads if h in self.rc_swap_pairs} if rc_average else set())
        )
        x_t = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32)).to(
            self.device, non_blocking=True
        )
        fwd = self._run_raw(x_t, needed)
        self.n_forward_passes += 1
        self.n_windows_scored += len(x_np)
        if not rc_average:
            return {h: fwd[h] for h in heads}
        x_rc = x_t.flip(dims=(1, 2))
        rev = self._run_raw(x_rc, needed)
        self.n_forward_passes += 1
        return self._combine_rc_dict(fwd, rev, heads, is_tile=False)

    def predict_tile(
        self,
        x_tile_np: np.ndarray,
        heads: Sequence[str],
        *,
        flank: int,
        rc_average: bool = False,
    ) -> dict[str, np.ndarray]:
        if not self._supports_tiled:
            raise RuntimeError("GenericPyTorchRunner was created with supports_tiled=False")
        needed = sorted(
            set(heads)
            | ({self.rc_swap_pairs[h] for h in heads if h in self.rc_swap_pairs} if rc_average else set())
        )
        x_t = torch.from_numpy(np.ascontiguousarray(x_tile_np, dtype=np.float32)).to(
            self.device, non_blocking=True
        )
        crop_bins = flank // self.out_bin_size

        def _crop_dict(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            cropped: dict[str, np.ndarray] = {}
            for k, arr in d.items():
                if arr.ndim == 2:
                    arr_1d = arr[0]
                elif arr.ndim == 1:
                    arr_1d = arr
                else:
                    raise ValueError(f"Tiled head {k!r} must have shape (1, L) or (L,), got {arr.shape}")
                if crop_bins > 0:
                    arr_1d = arr_1d[crop_bins:-crop_bins]
                cropped[k] = arr_1d
            return cropped

        fwd = _crop_dict(self._run_raw(x_t, needed))
        self.n_forward_passes += 1
        self.n_tiles_scored += 1
        if not rc_average:
            return {h: fwd[h] for h in heads}
        x_rc = x_t.flip(dims=(1, 2))
        rev = _crop_dict(self._run_raw(x_rc, needed))
        self.n_forward_passes += 1
        return self._combine_rc_dict(fwd, rev, heads, is_tile=True)


# ---------------------------------------------------------------------------
# CutHeadV4 biophysical 2D ChEC-seq runner
# ---------------------------------------------------------------------------

_CUTHEAD_WINDOW_ONLY_HEADS = {"prob_left", "prob_right", "log_phys_rate"}
_CUTHEAD_BIAS_CENTERED_HEADS = {
    "log_beta_L",
    "log_beta_R",
    "lam_int",
    "prob_left",
    "prob_right",
    "log_phys_rate",
}
_CUTHEAD_EXACT_TILED_HEADS = {
    "G_local",
    "occ_dna_max",
    "occ_dna_sum",
    "log_beta_L_raw",
    "log_beta_R_raw",
}
_CUTHEAD_SCALAR_HEADS = {"log1p_count", "log_phys_rate"}
_CUTHEAD_1D_HEADS = {
    "G",
    "G_local",
    "O",
    "P",
    "P_motif",
    "P_nuc",
    "E",
    "A",
    "lam_int",
    "log_beta_L",
    "log_beta_R",
    "log_beta_L_raw",
    "log_beta_R_raw",
    "prob_left",
    "prob_right",
    "occ_dna_max",
    "occ_dna_sum",
}
_CUTHEAD_RC_SWAPS = {
    "log_beta_L": "log_beta_R",
    "log_beta_R": "log_beta_L",
    "log_beta_L_raw": "log_beta_R_raw",
    "log_beta_R_raw": "log_beta_L_raw",
    "prob_left": "prob_right",
    "prob_right": "prob_left",
}


def _import_cuthead_v4(cuthead_pkg_dir: str | None = None):
    try:
        from cuthead_v4 import CutHeadV4
        return CutHeadV4
    except ImportError:
        default_dir = "/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/vplot2d"
        cand = cuthead_pkg_dir or default_dir
        if os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)
        from cuthead_v4 import CutHeadV4
        return CutHeadV4


def _validate_cuthead_head(head: str, K: int) -> None:
    if head in _CUTHEAD_SCALAR_HEADS or head in _CUTHEAD_1D_HEADS:
        return
    if head.startswith("occ_dna:"):
        idx = int(head.split(":", 1)[1])
        if 0 <= idx < K:
            return
        raise ValueError(f"occ_dna filter index {idx} out of range [0, {K})")
    raise ValueError(
        f"Unknown CutHeadV4 head {head!r}. Supported: "
        f"{sorted(_CUTHEAD_SCALAR_HEADS | _CUTHEAD_1D_HEADS)} or 'occ_dna:<0..{K-1}>'"
    )


def _coerce_numeric_bias_center(val: Any) -> float | None:
    """Coerce numeric scalars (Python int/float, numpy float32/int64, 0-d ndarray/Tensor)
    to Python float, returning None if *val* is not a real numeric scalar."""
    if isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, numbers.Real):
        return float(val)
    if isinstance(val, np.ndarray) and val.ndim == 0:
        if np.issubdtype(val.dtype, np.number) and not np.issubdtype(val.dtype, np.complexfloating):
            return float(val.item())
        return None
    if isinstance(val, torch.Tensor) and val.ndim == 0 and val.dtype != torch.bool and not val.is_complex():
        return float(val.item())
    return None


def _load_loci_chroms_mids(
    loci: str | os.PathLike[str] | Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(chroms, mids)`` from a vplot2d ``.npz`` file or an intervals DataFrame."""
    import pandas as pd

    if isinstance(loci, (str, os.PathLike)):
        with np.load(str(loci), allow_pickle=False) as d:
            chroms = np.asarray(d["chroms"]).astype(str)
            if "mids" in d:
                mids = np.asarray(d["mids"], dtype=np.int64)
            else:
                mids = (
                    np.asarray(d["starts"], dtype=np.int64)
                    + np.asarray(d["ends"], dtype=np.int64)
                ) // 2
        return chroms, mids
    if isinstance(loci, pd.DataFrame):
        chroms = loci["chrom"].astype(str).to_numpy()
        if "mid" in loci.columns:
            mids = loci["mid"].to_numpy(dtype=np.int64)
        else:
            mids = (loci["start"].to_numpy(dtype=np.int64) + loci["end"].to_numpy(dtype=np.int64)) // 2
        return chroms, mids
    raise TypeError(f"Expected path to .npz file or DataFrame, got {type(loci).__name__}")


def calibrate_cuthead_bias_center(
    model_or_path: Any,
    peaks: str | os.PathLike[str] | Any,
    negatives: str | os.PathLike[str] | Any | None = None,
    *,
    negative_ratio: float = 0.25,
    jitter: int = 500,
    jitter_negatives: bool = True,
    n_peaks: int = 2048,
    seed: int = 0,
    batch_size: int = 128,
    device: str | torch.device | None = None,
    cuthead_pkg_dir: str | None = None,
) -> float:
    """Calibrate a deterministic MNase bias centering constant for a legacy
    ``bias_center_mode='batch'`` ``CutHeadV4`` checkpoint using its training loci.

    Samples up to *n_peaks* peak loci plus ``round(n_peaks * negative_ratio)``
    negative loci (when *negatives* is given), jittered uniformly in
    ``[-jitter, +jitter]``, and returns ``0.5 * (mean(log_bL) + mean(log_bR))``.
    Pass training-chromosome-filtered DataFrames if your `.npz` files also include
    validation/test chromosomes. Never mutates an existing runner or model's device.
    """
    import pymisha as pm
    from pymisha import _shared

    if getattr(_shared, "_GROOT", None) is None:
        raise RuntimeError(
            "No active pymisha genome database (call pm.gsetroot(...) before "
            "calibrate_cuthead_bias_center())."
        )

    if isinstance(model_or_path, (str, os.PathLike)):
        dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        if dev.type == "cuda" and not torch.cuda.is_available():
            dev = torch.device("cpu")
        CutHeadV4 = _import_cuthead_v4(cuthead_pkg_dir)
        model = CutHeadV4.load(str(model_or_path), device=str(dev))
        bias_mod = model.mnase_bias.to(dev)
        bias_mod.eval()
    else:
        model = model_or_path.model if isinstance(model_or_path, CutHeadV4Runner) else model_or_path
        src_bias = model.mnase_bias
        src_dev = next(src_bias.parameters()).device
        if device is None:
            dev = src_dev
            bias_mod = src_bias
        else:
            dev = torch.device(device)
            if dev.type == "cuda" and not torch.cuda.is_available():
                dev = torch.device("cpu")
            # Deep-copy the tiny mnase_bias submodule instead of moving caller's model in-place!
            if dev != src_dev:
                bias_mod = copy.deepcopy(src_bias).to(dev)
                bias_mod.eval()
            else:
                bias_mod = src_bias

    rng = np.random.default_rng(int(seed))
    p_chroms, p_mids = _load_loci_chroms_mids(peaks)
    if len(p_mids) == 0:
        raise ValueError("peaks contains 0 loci")
    k_p = min(int(n_peaks), len(p_mids))
    p_idx = rng.choice(len(p_mids), size=k_p, replace=False)
    p_chroms = p_chroms[p_idx]
    p_mids = p_mids[p_idx]
    if jitter > 0:
        p_mids = p_mids + rng.integers(-int(jitter), int(jitter) + 1, size=k_p)

    chrom_parts = [p_chroms.astype(object)]
    start_parts = [p_mids - 1057]

    if negatives is not None and negative_ratio > 0.0:
        n_chroms, n_mids = _load_loci_chroms_mids(negatives)
        if len(n_mids) > 0:
            k_n = min(max(1, int(round(k_p * float(negative_ratio)))), len(n_mids))
            n_idx = rng.choice(len(n_mids), size=k_n, replace=False)
            sel_n_mids = n_mids[n_idx]
            if jitter > 0 and jitter_negatives:
                sel_n_mids = sel_n_mids + rng.integers(-int(jitter), int(jitter) + 1, size=k_n)
            chrom_parts.append(n_chroms[n_idx].astype(object))
            start_parts.append(sel_n_mids - 1057)

    all_chroms = np.concatenate(chrom_parts)
    all_starts = np.concatenate(start_parts)
    x_np = extract_seq_windows_onehot(pm, all_chroms, all_starts, 2114)

    total_sum = 0.0
    total_count = 0
    bs = max(1, int(batch_size))
    with torch.inference_mode():
        for i in range(0, len(x_np), bs):
            xt = torch.from_numpy(np.ascontiguousarray(x_np[i : i + bs], dtype=np.float32)).to(dev)
            lbL = bias_mod._raw(xt).float()
            lbR = bias_mod._raw(xt.flip(dims=(1, 2))).flip(dims=(1,)).float()
            total_sum += float(0.5 * (lbL.sum().item() + lbR.sum().item()))
            total_count += int(lbL.numel())
    return total_sum / max(total_count, 1)


class CutHeadV4Runner(ModelRunner):
    """Native GPU runner for ``cuthead_v4.CutHeadV4`` checkpoints.

    Parameters
    ----------
    bias_center : None | float | "batch", default None
        Controls MNase bias centering for legacy checkpoints saved with
        ``bias_center_mode="batch"`` (newer ``"ema"`` / ``"none"`` checkpoints
        already store their fixed centering constant and ignore this argument):

        - ``None`` (default): all bias-invariant heads (``log1p_count``, ``G``,
          ``G_local``, ``P_motif``, ``P``, ``P_nuc``, ``O``, ``A``, ``E``,
          ``occ_dna:*``, ``log_beta_*_raw``) work with zero extra arguments;
          requesting any of the 6 bias-centered heads (``log_beta_L/R``,
          ``lam_int``, ``prob_left/right``, ``log_phys_rate``) on a legacy
          batch-centered checkpoint raises ``ValueError`` rather than silently
          using batch-dependent or miscalibrated centering.
        - ``float``: freeze that explicit scalar centering constant (compute
          from the checkpoint's training loci via
          :func:`calibrate_cuthead_bias_center`).
        - ``"batch"``: opt into legacy ``predict_tracks`` per-batch mean
          centering (emits ``RuntimeWarning``; bias-centered heads vary with
          batch composition).
    """

    def __init__(
        self,
        model_or_path: Any,
        *,
        cond: int | str = 0,
        bias_center: str | float | None = None,
        device: str | torch.device = "cuda",
        amp_dtype: str | torch.dtype | None = None,
        cuthead_pkg_dir: str | None = None,
    ) -> None:
        if isinstance(model_or_path, (str, os.PathLike)):
            CutHeadV4 = _import_cuthead_v4(cuthead_pkg_dir)
            dev_str = str(device)
            if dev_str.startswith("cuda") and not torch.cuda.is_available():
                dev_str = "cpu"
            model = CutHeadV4.load(str(model_or_path), device=dev_str)
        else:
            model = model_or_path

        super().__init__(
            in_window=2114,
            out_window=1000,
            out_bin_size=1,
            tile_flank=1057,
            device=device,
            amp_dtype=amp_dtype,
            rc_swap_pairs=_CUTHEAD_RC_SWAPS,
        )
        self.model = model.to(self.device)
        self.model.eval()
        # Pad irregular tail batches to fixed buckets on CUDA so CheriBlock
        # Triton megakernels never re-JIT for every tail batch size.
        self.pad_batch = self.device.type == "cuda"

        if isinstance(cond, str):
            cnames = list(getattr(self.model, "cond_names", []))
            if cond not in cnames:
                raise ValueError(f"Condition {cond!r} not in model.cond_names={cnames}")
            self.cond = cnames.index(cond)
        else:
            self.cond = int(cond)
            if not (0 <= self.cond < int(self.model.n_cond)):
                raise ValueError(f"cond={self.cond} out of range [0, {self.model.n_cond})")

        # MNase bias centering policy: validate bias_center regardless of checkpoint mode
        model_center_mode = getattr(self.model.mnase_bias, "center_mode", "batch")
        self._fixed_bias_mean: float | None = None
        self._requires_bias_center: bool = False

        num_bc: float | None = None
        if bias_center is not None and bias_center != "batch":
            num_bc = _coerce_numeric_bias_center(bias_center)
            if num_bc is None:
                if bias_center == "auto":
                    raise ValueError(
                        "bias_center='auto' was removed in pymisha_nn 0.2.1; pass None "
                        "(default for bias-invariant heads and newer ema/none checkpoints), "
                        "a calibrated float from calibrate_cuthead_bias_center(), or 'batch'."
                    )
                raise ValueError(
                    f"Unsupported bias_center={bias_center!r}; expected None, a real number "
                    "(e.g. from calibrate_cuthead_bias_center()), or 'batch'"
                )
            if not np.isfinite(num_bc):
                raise ValueError(f"bias_center must be finite, got {bias_center!r}")

        if model_center_mode == "batch":
            if bias_center is None:
                self._fixed_bias_mean = None
                self._requires_bias_center = True
            elif bias_center == "batch":
                self._fixed_bias_mean = None
                warnings.warn(
                    "CutHeadV4Runner: bias_center='batch' enabled on a legacy batch-centered "
                    "checkpoint; log_beta_L/R, lam_int, prob_left/right, and log_phys_rate "
                    "will depend on batch composition. Pass bias_center=<float> (from "
                    "calibrate_cuthead_bias_center) for deterministic per-locus values.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                assert num_bc is not None
                self._fixed_bias_mean = num_bc
        elif bias_center is not None:
            warnings.warn(
                f"CutHeadV4Runner: checkpoint already uses bias_center_mode={model_center_mode!r}; "
                f"ignoring explicit bias_center={bias_center!r}.",
                UserWarning,
                stacklevel=2,
            )

        # Check whether V4Physics.marginal_1d_probs accepts log_R_sharp (newer CutHeadV4)
        phys_sig = inspect.signature(self.model.physics_c[self.cond].marginal_1d_probs)
        self._marginal_takes_log_r_sharp = "log_R_sharp" in phys_sig.parameters

    def _check_bias_center_for_heads(self, heads: Sequence[str]) -> None:
        if not self._requires_bias_center:
            return
        bad = [h for h in heads if h in _CUTHEAD_BIAS_CENTERED_HEADS]
        if bad:
            raise ValueError(
                f"Legacy CutHeadV4 checkpoint uses bias_center_mode='batch' (no stored bias_mean), "
                f"so head(s) {bad} depend on batch composition unless calibrated. Either:\n"
                f"  1) Pass bias_center=<float> calibrated from training loci via "
                f"pmnn.calibrate_cuthead_bias_center(ckpt, peaks_npz, negatives_npz),\n"
                f"  2) Pass bias_center='batch' to explicitly opt into legacy per-batch centering, or\n"
                f"  3) Use a checkpoint trained with bias_center_mode='ema' or 'none'."
            )

    @property
    def fixed_bias_mean(self) -> float | None:
        """Frozen MNase bias centering constant (None if model uses ema/none or legacy batch mode)."""
        return self._fixed_bias_mean

    def _compute_mnase_bias(self, x_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._fixed_bias_mean is not None:
            log_bL = self.model.mnase_bias._raw(x_f)
            log_bR = self.model.mnase_bias._raw(x_f.flip(dims=(1, 2))).flip(dims=(1,))
            return log_bL - self._fixed_bias_mean, log_bR - self._fixed_bias_mean
        return self.model.mnase_bias(x_f)

    def _compute_base_fields(self, x_t: torch.Tensor):
        if self._fixed_bias_mean is None:
            return self.model.base_fields(x_t)
        h = self.model.backbone(x_t)
        h_out = h[:, :, 557:1557]
        h_pool = h_out.float().mean(dim=-1)
        O = self.model.openness(h)
        log_bL, log_bR = self._compute_mnase_bias(x_t.float())
        occ_dna = self.model.bank.occupancy_dna(x_t)
        if self.model.nuc:
            P_nuc, N_occ = self.model.nuc_protection(h)
        else:
            P_nuc, N_occ = None, None
        return O, log_bL, log_bR, occ_dna, P_nuc, N_occ, h_pool

    def supports_tiled_heads(self, heads: Sequence[str], *, strict: bool = True) -> bool:
        """Check whether *heads* may use contiguous large-tile mode.

        ``CheriBlock`` normalizes across the full ``(L, C)`` plane, so backbone-
        dependent heads are exact only at 2114 bp. Under ``tiled="auto"``
        (``strict=True``), only strictly shift-equivariant backbone-free heads
        (``G_local``, ``occ_dna*``, ``log_beta_*_raw``) auto-tile.
        """
        if any(h in _CUTHEAD_WINDOW_ONLY_HEADS for h in heads):
            return False
        if strict:
            return all(
                (h in _CUTHEAD_EXACT_TILED_HEADS) or h.startswith("occ_dna:")
                for h in heads
            )
        return True

    def _forward_windows_once(self, x_t: torch.Tensor, heads: Sequence[str]) -> dict[str, np.ndarray]:
        self._check_bias_center_for_heads(heads)
        need_physics = any(
            h in {"E", "A", "lam_int", "prob_left", "prob_right", "log_phys_rate"}
            for h in heads
        )
        need_prob_marginals = any(h in {"prob_left", "prob_right"} for h in heads)
        need_backbone = need_physics or any(
            h in {"log1p_count", "O", "G", "P", "P_motif", "P_nuc"} for h in heads
        )
        need_centered_bias = need_physics or any(
            h in {"log_beta_L", "log_beta_R"} for h in heads
        )
        need_raw_bias = any(h in {"log_beta_L_raw", "log_beta_R_raw"} for h in heads)
        need_occ = need_physics or any(
            h in {"G", "G_local", "P", "P_motif", "occ_dna_max", "occ_dna_sum"}
            or h.startswith("occ_dna:")
            for h in heads
        )
        need_bank_fields = need_physics or any(
            h in {"G", "G_local", "P", "P_motif", "P_nuc"} for h in heads
        )

        sl = slice(557, 1557)  # TRIM : TRIM + OUT_WINDOW
        raw: dict[str, torch.Tensor] = {}

        with torch.inference_mode(), self._autocast_ctx():
            if need_raw_bias:
                lbL_raw = self.model.mnase_bias._raw(x_t.float())
                if "log_beta_L_raw" in heads:
                    raw["log_beta_L_raw"] = lbL_raw[:, sl].float()
                if "log_beta_R_raw" in heads:
                    lbR_raw = self.model.mnase_bias._raw(x_t.float().flip(dims=(1, 2))).flip(dims=(1,))
                    raw["log_beta_R_raw"] = lbR_raw[:, sl].float()

            if not need_backbone and not need_centered_bias:
                if need_occ:
                    occ_dna = self.model.bank.occupancy_dna(x_t)
                    if "occ_dna_max" in heads:
                        raw["occ_dna_max"] = occ_dna[:, :, sl].float().max(dim=1).values
                    if "occ_dna_sum" in heads:
                        raw["occ_dna_sum"] = occ_dna[:, :, sl].float().sum(dim=1)
                    for h in heads:
                        if h.startswith("occ_dna:"):
                            k = int(h.split(":", 1)[1])
                            raw[h] = occ_dna[:, k, sl].float()
                    if "G_local" in heads:
                        g_w = self.model.bank.g(self.cond).float()
                        raw["G_local"] = torch.einsum("k,bkl->bl", g_w, occ_dna[:, :, sl].float())
                return {h: raw[h].detach().cpu().numpy() for h in heads}

            base = self._compute_base_fields(x_t)
            O, log_bL, log_bR, occ_dna, P_nuc, _N_occ, h_pool = base

            if "log1p_count" in heads:
                raw["log1p_count"] = self.model.count_heads[self.cond](h_pool).squeeze(-1).float()
            if "O" in heads:
                raw["O"] = O[:, sl].float()
            if "log_beta_L" in heads:
                raw["log_beta_L"] = log_bL[:, sl].float()
            if "log_beta_R" in heads:
                raw["log_beta_R"] = log_bR[:, sl].float()
            if "occ_dna_max" in heads:
                raw["occ_dna_max"] = occ_dna[:, :, sl].float().max(dim=1).values
            if "occ_dna_sum" in heads:
                raw["occ_dna_sum"] = occ_dna[:, :, sl].float().sum(dim=1)
            for h in heads:
                if h.startswith("occ_dna:"):
                    k = int(h.split(":", 1)[1])
                    raw[h] = occ_dna[:, k, sl].float()

            if need_physics:
                logits_2d, plc, tr = self.model.forward_cond(base, c=self.cond, return_tracks=True)
                raw["log1p_count"] = plc.float()
                for k in (
                    "G", "G_local", "O", "P", "P_motif", "P_nuc",
                    "E", "A", "lam_int", "log_beta_L", "log_beta_R", "log_phys_rate",
                ):
                    if k in heads:
                        raw[k] = tr[k].float()
                if need_prob_marginals:
                    phys = self.model.physics_c[self.cond]
                    if self._marginal_takes_log_r_sharp:
                        marg = phys.marginal_1d_probs(logits_2d, log_R_sharp=tr.get("log_R_sharp"))
                    else:
                        marg = phys.marginal_1d_probs(logits_2d)
                    if "prob_left" in heads:
                        raw["prob_left"] = marg[:, 0, :].float()
                    if "prob_right" in heads:
                        raw["prob_right"] = marg[:, 1, :].float()
            elif need_bank_fields:
                G_local, P_motif, _ = self.model.bank.fields(occ_dna, O, c=self.cond)
                P_total = (1.0 - (1.0 - P_motif) * (1.0 - P_nuc)) if P_nuc is not None else P_motif
                G = O * G_local
                if "G" in heads:
                    raw["G"] = G[:, sl].float()
                if "G_local" in heads:
                    raw["G_local"] = G_local[:, sl].float()
                if "P_motif" in heads:
                    raw["P_motif"] = P_motif[:, sl].float()
                if "P" in heads:
                    raw["P"] = P_total[:, sl].float()
                if "P_nuc" in heads:
                    raw["P_nuc"] = (
                        P_nuc[:, sl] if P_nuc is not None else torch.zeros_like(P_motif[:, sl])
                    ).float()

        return {h: raw[h].detach().cpu().numpy() for h in heads}

    def predict_windows(
        self,
        x_np: np.ndarray,
        heads: Sequence[str],
        *,
        rc_average: bool = False,
    ) -> dict[str, np.ndarray]:
        for h in heads:
            _validate_cuthead_head(h, int(self.model.K))
        needed = sorted(
            set(heads)
            | ({self.rc_swap_pairs[h] for h in heads if h in self.rc_swap_pairs} if rc_average else set())
        )
        x_t = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32)).to(
            self.device, non_blocking=True
        )
        fwd = self._forward_windows_once(x_t, needed)
        self.n_forward_passes += 1
        self.n_windows_scored += len(x_np)
        if not rc_average:
            return {h: fwd[h] for h in heads}
        x_rc = x_t.flip(dims=(1, 2))
        rev = self._forward_windows_once(x_rc, needed)
        self.n_forward_passes += 1
        return self._combine_rc_dict(fwd, rev, heads, is_tile=False)

    def _forward_tile_once(
        self,
        x_t: torch.Tensor,
        heads: Sequence[str],
        *,
        flank: int,
    ) -> dict[str, np.ndarray]:
        """Shift-equivariant tiled forward pass on (1, 4, tile_bp + 2*flank)."""
        self._check_bias_center_for_heads(heads)
        total_len = x_t.shape[2]
        tile_bp = total_len - 2 * flank
        if tile_bp <= 0:
            raise ValueError(f"Tile input length {total_len} <= 2 * flank ({2 * flank})")
        sl = slice(flank, flank + tile_bp)

        need_backbone = any(
            h in {"log1p_count", "O", "G", "P", "P_motif", "P_nuc", "E", "A", "lam_int"}
            for h in heads
        )
        need_bias = any(h in {"log_beta_L", "log_beta_R", "lam_int"} for h in heads)
        need_raw_bias = any(h in {"log_beta_L_raw", "log_beta_R_raw"} for h in heads)
        need_occ = any(
            h in {"G", "G_local", "P", "P_motif", "E", "A", "lam_int", "occ_dna_max", "occ_dna_sum"}
            or h.startswith("occ_dna:")
            for h in heads
        )
        need_bank_fields = any(
            h in {"G", "G_local", "P", "P_motif", "E", "A", "lam_int"}
            for h in heads
        )
        need_A = any(h in {"A", "lam_int"} for h in heads)

        raw: dict[str, torch.Tensor] = {}
        with torch.inference_mode(), self._autocast_ctx():
            h_feat = self.model.backbone(x_t) if need_backbone else None
            O = (
                self.model.openness(h_feat)
                if (
                    h_feat is not None
                    and any(k in heads for k in {"O", "G", "P", "P_motif", "E", "A", "lam_int"})
                )
                else None
            )

            if need_raw_bias:
                lbL_raw = self.model.mnase_bias._raw(x_t.float())
                if "log_beta_L_raw" in heads:
                    raw["log_beta_L_raw"] = lbL_raw[0, sl].float()
                if "log_beta_R_raw" in heads:
                    lbR_raw = self.model.mnase_bias._raw(x_t.float().flip(dims=(1, 2))).flip(dims=(1,))
                    raw["log_beta_R_raw"] = lbR_raw[0, sl].float()

            if "log1p_count" in heads:
                if flank < 500:
                    raise ValueError(f"Tiled log1p_count requires flank >= 500, got {flank}")
                assert h_feat is not None
                with torch.amp.autocast(device_type=self.device.type, enabled=False):
                    per_bp = self.model.count_heads[self.cond](h_feat.float().transpose(1, 2)).squeeze(-1)
                    cs = F.pad(torch.cumsum(per_bp.double(), dim=-1), (1, 0), value=0.0)
                    lo = flank - 500
                    hi = lo + tile_bp
                    rolled = (cs[:, lo + 1000 : hi + 1000] - cs[:, lo:hi]) / 1000.0
                    raw["log1p_count"] = rolled[0].float()

            log_bL = log_bR = None
            if need_bias:
                log_bL, log_bR = self._compute_mnase_bias(x_t.float())
                if "log_beta_L" in heads:
                    raw["log_beta_L"] = log_bL[0, sl].float()
                if "log_beta_R" in heads:
                    raw["log_beta_R"] = log_bR[0, sl].float()

            occ_dna = None
            if need_occ:
                occ_dna = self.model.bank.occupancy_dna(x_t)
                if "occ_dna_max" in heads:
                    raw["occ_dna_max"] = occ_dna[0, :, sl].float().max(dim=0).values
                if "occ_dna_sum" in heads:
                    raw["occ_dna_sum"] = occ_dna[0, :, sl].float().sum(dim=0)
                for h in heads:
                    if h.startswith("occ_dna:"):
                        k = int(h.split(":", 1)[1])
                        raw[h] = occ_dna[0, k, sl].float()

            P_nuc = None
            if self.model.nuc and h_feat is not None and any(k in heads for k in {"P", "P_nuc", "E", "lam_int"}):
                P_nuc, _ = self.model.nuc_protection(h_feat)

            if O is not None and "O" in heads:
                raw["O"] = O[0, sl].float()

            if need_bank_fields:
                assert occ_dna is not None
                O_for_bank = O
                if O_for_bank is None:
                    O_for_bank = torch.full(
                        (1, total_len),
                        float(self.model.bank.o_ref.item()),
                        device=self.device,
                        dtype=torch.float32,
                    )
                G_local, P_motif, _ = self.model.bank.fields(occ_dna, O_for_bank, c=self.cond)
                P_total = (1.0 - (1.0 - P_motif) * (1.0 - P_nuc)) if P_nuc is not None else P_motif
                G = O_for_bank * G_local

                if "G" in heads:
                    raw["G"] = G[0, sl].float()
                if "G_local" in heads:
                    raw["G_local"] = G_local[0, sl].float()
                if "P_motif" in heads:
                    raw["P_motif"] = P_motif[0, sl].float()
                if "P" in heads:
                    raw["P"] = P_total[0, sl].float()
                if "P_nuc" in heads:
                    raw["P_nuc"] = (
                        P_nuc[0, sl] if P_nuc is not None else torch.zeros_like(P_motif[0, sl])
                    ).float()

                E = (1.0 - P_total.float()).clamp(min=1e-4)
                if "E" in heads:
                    raw["E"] = E[0, sl]

                if need_A:
                    with torch.amp.autocast(device_type=self.device.type, enabled=False):
                        phys = self.model.physics_c[self.cond]
                        w_tether = F.softplus(phys.tether_w_raw.float())
                        GK_bank = F.conv1d(
                            G.float().unsqueeze(1),
                            phys.K_tether.float(),
                            padding=phys.tether_half,
                        )
                        GK = (GK_bank * w_tether.view(1, -1, 1)).sum(dim=1)
                        c_bg = F.softplus(phys.c_bg_raw.float())
                        A = c_bg * O_for_bank.float() + GK + 1e-5
                        if "A" in heads:
                            raw["A"] = A[0, sl]
                        if "lam_int" in heads:
                            assert log_bL is not None and log_bR is not None
                            if getattr(phys, "right_end_mode", "legacy") == "exact":
                                beta_bond = torch.exp(0.5 * (log_bL[:, 1:].float() + log_bR[:, :-1].float()))
                                A_bond = 0.5 * (A[:, :-1] + A[:, 1:])
                                E_bond = 0.5 * (E[:, :-1] + E[:, 1:])
                                lam_int = F.pad(A_bond * E_bond * beta_bond, (0, 1))
                            else:
                                beta_mid = torch.exp(0.5 * (log_bL.float() + log_bR.float()))
                                lam_int = A * E * beta_mid
                            raw["lam_int"] = lam_int[0, sl]

        return {h: raw[h].detach().cpu().numpy() for h in heads}

    def predict_tile(
        self,
        x_tile_np: np.ndarray,
        heads: Sequence[str],
        *,
        flank: int,
        rc_average: bool = False,
    ) -> dict[str, np.ndarray]:
        for h in heads:
            _validate_cuthead_head(h, int(self.model.K))
            if h in _CUTHEAD_WINDOW_ONLY_HEADS:
                raise ValueError(f"CutHeadV4 head {h!r} is window-normalized and does not support tiled=True")
        needed = sorted(
            set(heads)
            | ({self.rc_swap_pairs[h] for h in heads if h in self.rc_swap_pairs} if rc_average else set())
        )
        x_t = torch.from_numpy(np.ascontiguousarray(x_tile_np, dtype=np.float32)).to(
            self.device, non_blocking=True
        )
        fwd = self._forward_tile_once(x_t, needed, flank=flank)
        self.n_forward_passes += 1
        self.n_tiles_scored += 1
        if not rc_average:
            return {h: fwd[h] for h in heads}
        x_rc = x_t.flip(dims=(1, 2))
        rev = self._forward_tile_once(x_rc, needed, flank=flank)
        self.n_forward_passes += 1
        return self._combine_rc_dict(fwd, rev, heads, is_tile=True)


# ---------------------------------------------------------------------------
# Cherimoya 0.2.x / 0.3.x runner
# ---------------------------------------------------------------------------


def _resolve_cherimoya_group_span(
    model: Any, track_idx: int, group_idx: int | None
) -> tuple[int, int, int]:
    """Map profile channel *track_idx* to ``(group_idx, group_start, group_end)``
    via ``model.signal_groups``.

    Cherimoya normalizes multi-channel (e.g. stranded ``[2]``) signal groups with
    one joint softmax across ``(group_width * out_length)`` so the group's channels
    sum to 1.0 in probability and ``expm1(count)`` in expected counts.
    """
    sgs = getattr(model, "signal_groups", None)
    if not sgs:
        g = int(track_idx) if group_idx is None else int(group_idx)
        return g, int(track_idx), int(track_idx) + 1
    if group_idx is not None:
        g = int(group_idx)
        if not (0 <= g < len(sgs)):
            raise ValueError(f"group_idx={g} out of range for model.signal_groups={list(sgs)}")
        start = sum(int(w) for w in sgs[:g])
        end = start + int(sgs[g])
        if start <= track_idx < end:
            return g, start, end
        return g, int(track_idx), int(track_idx) + 1
    offset = 0
    for g_idx, width in enumerate(sgs):
        w = int(width)
        if offset <= track_idx < offset + w:
            return g_idx, offset, offset + w
        offset += w
    raise ValueError(
        f"track_idx={track_idx} out of range for model.signal_groups={list(sgs)}"
    )


class CherimoyaRunner(ModelRunner):
    """Adapter for standard 1D Cherimoya checkpoints (`.torch` files).

    Exposes heads:
    - ``"count"``: scalar predicted log-count per window (shape ``(B,)``)
    - ``"profile"``: raw 1 bp profile logits (shape ``(B, out_window)``)
    - ``"profile_prob"``: softmax probabilities over ``out_window``
    - ``"profile_counts"``: ``profile_prob * expm1(count)`` (predicted 1 bp counts)
    """

    def __init__(
        self,
        model_or_path: Any,
        *,
        in_window: int = 2114,
        out_window: int = 1000,
        track_idx: int = 0,
        group_idx: int | None = None,
        device: str | torch.device = "cuda",
        amp_dtype: str | torch.dtype | None = None,
    ) -> None:
        if isinstance(model_or_path, (str, os.PathLike)):
            dev_str = str(device)
            if dev_str.startswith("cuda") and not torch.cuda.is_available():
                dev_str = "cpu"
            loaded = torch.load(str(model_or_path), map_location="cpu", weights_only=False)
            if isinstance(loaded, dict) and "config" in loaded and "state_dict" in loaded:
                from cherimoya import Cherimoya
                model = Cherimoya.load(str(model_or_path), device=dev_str, compile=False)
            elif isinstance(loaded, nn.Module):
                model = loaded
            else:
                raise ValueError(
                    f"Unrecognized Cherimoya checkpoint format in {model_or_path!r}"
                )
        else:
            model = model_or_path
        super().__init__(
            in_window=in_window,
            out_window=out_window,
            out_bin_size=1,
            tile_flank=in_window // 2,
            device=device,
            amp_dtype=amp_dtype,
        )
        self.model = model.to(self.device)
        self.model.eval()
        self.pad_batch = self.device.type == "cuda"
        self.track_idx = int(track_idx)
        self.group_idx, self._group_start, self._group_end = _resolve_cherimoya_group_span(
            self.model, self.track_idx, group_idx
        )

    def _run_once(self, x_t: torch.Tensor, heads: Sequence[str]) -> dict[str, np.ndarray]:
        with torch.inference_mode(), self._autocast_ctx():
            y_prof_all, y_cnt = self.model(x_t)
            y_prof_all = y_prof_all.float()
            y_cnt = y_cnt.float()
            if y_prof_all.ndim == 3:
                y_prof = y_prof_all[:, self.track_idx, :]
            else:
                y_prof = y_prof_all
            if y_cnt.ndim == 2:
                y_cnt = y_cnt[:, self.group_idx]
            out: dict[str, torch.Tensor] = {}
            if "count" in heads:
                out["count"] = y_cnt
            if "profile" in heads:
                out["profile"] = y_prof
            if "profile_prob" in heads or "profile_counts" in heads:
                g_start, g_end = self._group_start, self._group_end
                if y_prof_all.ndim == 3 and (g_end - g_start) > 1 and g_end <= y_prof_all.shape[1]:
                    # Joint softmax over all channels × positions in the signal group
                    # (matches cherimoya's _mixture_loss / ExpectedCountsWrapper).
                    grp = y_prof_all[:, g_start:g_end, :]
                    b_sz, g_w, seq_l = grp.shape
                    grp_prob = F.softmax(grp.reshape(b_sz, g_w * seq_l), dim=-1).reshape(b_sz, g_w, seq_l)
                    prob = grp_prob[:, self.track_idx - g_start, :]
                else:
                    prob = F.softmax(y_prof, dim=-1)
                if "profile_prob" in heads:
                    out["profile_prob"] = prob
                if "profile_counts" in heads:
                    out["profile_counts"] = prob * torch.expm1(y_cnt).clamp(min=0.0).unsqueeze(-1)
        return {h: out[h].detach().cpu().numpy() for h in heads}

    def predict_windows(
        self,
        x_np: np.ndarray,
        heads: Sequence[str],
        *,
        rc_average: bool = False,
    ) -> dict[str, np.ndarray]:
        x_t = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32)).to(
            self.device, non_blocking=True
        )
        fwd = self._run_once(x_t, heads)
        self.n_forward_passes += 1
        self.n_windows_scored += len(x_np)
        if not rc_average:
            return fwd
        x_rc = x_t.flip(dims=(1, 2))
        rev = self._run_once(x_rc, heads)
        self.n_forward_passes += 1
        return self._combine_rc_dict(fwd, rev, heads, is_tile=False)


# ---------------------------------------------------------------------------
# Public registration functions
# ---------------------------------------------------------------------------


def gvtrack_create_model(
    vtrack_name: str,
    model: ModelRunner | nn.Module | Callable[[torch.Tensor], Any],
    *,
    input_type: str = "seq",
    tracks: Sequence[str] | None = None,
    track_binsize: int | None = None,
    fill_nan: float = 0.0,
    window: int | None = None,
    out_window: int | None = None,
    out_bin_size: int | None = None,
    head: str = "default",
    output_transform: Callable[[Any], Any] | None = None,
    reduce: str | Callable[[np.ndarray], float] = "mean",
    reduce_scope: str = "interval",
    rc_average: bool = False,
    device: str | torch.device = "cuda",
    amp_dtype: str | torch.dtype | None = None,
    batch_size: int = 128,
    tiled: bool | str = "auto",
    supports_tiled: bool = False,
    tile_size: int = 32768,
    tile_flank: int | None = None,
    stitch_stride: int | None = None,
    stitch_blend: str = "auto",
    sshift: int = 0,
    eshift: int = 0,
    variant_reach: int | tuple[int, int] | None = None,
) -> ModelRunner:
    """Register any PyTorch CNN or callable as a live pymisha virtual track.

    For ``input_type='tracks'``, ``out_bin_size`` defaults to ``track_binsize``
    and ``out_window`` defaults to ``window // track_binsize`` so spatial
    profile outputs slice to the exact overlapping interval bins.
    """
    import pymisha as pm

    if isinstance(model, ModelRunner):
        runner = model
    else:
        if window is None:
            raise ValueError("window (in bp) must be specified when passing a raw nn.Module / callable")
        if input_type == "tracks":
            if track_binsize is None or int(track_binsize) <= 0:
                raise ValueError("track_binsize must be a positive integer when input_type='tracks'")
            in_len = window // int(track_binsize)
            resolved_out_bin = int(track_binsize) if out_bin_size is None else int(out_bin_size)
            resolved_out_win = in_len if out_window is None else int(out_window)
        else:
            in_len = int(window)
            resolved_out_bin = 1 if out_bin_size is None else int(out_bin_size)
            resolved_out_win = in_len if out_window is None else int(out_window)

        runner = GenericPyTorchRunner(
            model,
            in_window=in_len,
            out_window=resolved_out_win,
            out_bin_size=resolved_out_bin,
            output_transform=output_transform,
            supports_tiled=supports_tiled,
            tile_flank=tile_flank,
            device=device,
            amp_dtype=amp_dtype,
        )

    _register_model_vtrack(
        pm,
        vtrack_name,
        runner=runner,
        head=head,
        input_type=input_type,
        tracks=tracks,
        track_binsize=track_binsize,
        fill_nan=fill_nan,
        window=window if window is not None else runner.in_window,
        reduce=reduce,
        reduce_scope=reduce_scope,
        rc_average=rc_average,
        batch_size=batch_size,
        tiled=tiled,
        tile_size=tile_size,
        tile_flank=tile_flank,
        stitch_stride=stitch_stride,
        stitch_blend=stitch_blend,
        sshift=sshift,
        eshift=eshift,
        variant_reach=variant_reach,
    )
    return runner


def gvtrack_create_cuthead(
    prefix: str,
    model_or_path: Any,
    *,
    heads: Sequence[str] = ("log1p_count", "G", "P_motif", "O", "A"),
    cond: int | str = 0,
    bias_center: str | float | None = None,
    reduce: str | dict[str, str] = "mean",
    reduce_scope: str = "interval",
    rc_average: bool = False,
    device: str | torch.device = "cuda",
    amp_dtype: str | torch.dtype | None = None,
    batch_size: int = 128,
    tiled: bool | str = "auto",
    tile_size: int = 32768,
    stitch_stride: int | None = None,
    stitch_blend: str = "auto",
    sshift: int = 0,
    eshift: int = 0,
    variant_reach: int | tuple[int, int] | None = None,
    cuthead_pkg_dir: str | None = None,
) -> tuple[CutHeadV4Runner, list[str]]:
    """Register one or more biophysical ``CutHeadV4`` virtual tracks sharing one GPU pass."""
    import pymisha as pm

    if isinstance(model_or_path, CutHeadV4Runner):
        if bias_center is not None:
            raise ValueError(
                "bias_center cannot be passed to gvtrack_create_cuthead() when passing an "
                "already-constructed CutHeadV4Runner; set bias_center on CutHeadV4Runner(...) instead."
            )
        runner = model_or_path
    else:
        runner = CutHeadV4Runner(
            model_or_path,
            cond=cond,
            bias_center=bias_center,
            device=device,
            amp_dtype=amp_dtype,
            cuthead_pkg_dir=cuthead_pkg_dir,
        )

    single_str = isinstance(heads, str)
    head_list = [heads] if single_str else list(heads)
    runner._check_bias_center_for_heads(head_list)
    created: list[str] = []

    for h in head_list:
        _validate_cuthead_head(h, int(runner.model.K))
        vname = prefix if single_str else f"{prefix}_{h.replace(':', '_')}"
        if isinstance(reduce, dict):
            h_reduce = reduce.get(h, "center" if h in _CUTHEAD_SCALAR_HEADS else "mean")
        else:
            h_reduce = "center" if h in _CUTHEAD_SCALAR_HEADS else reduce
        h_tiled = False if (h in _CUTHEAD_WINDOW_ONLY_HEADS and tiled is True) else tiled

        _register_model_vtrack(
            pm,
            vname,
            runner=runner,
            head=h,
            input_type="seq",
            window=2114,
            reduce=h_reduce,
            reduce_scope=reduce_scope,
            rc_average=rc_average,
            batch_size=batch_size,
            tiled=h_tiled,
            tile_size=tile_size,
            tile_flank=1057,
            stitch_stride=stitch_stride,
            stitch_blend=stitch_blend,
            sshift=sshift,
            eshift=eshift,
            variant_reach=variant_reach,
        )
        created.append(vname)
    return runner, created


def gvtrack_create_cherimoya(
    prefix: str,
    model_or_path: Any,
    *,
    heads: Sequence[str] = ("count", "profile_counts"),
    in_window: int = 2114,
    out_window: int = 1000,
    track_idx: int = 0,
    group_idx: int | None = None,
    reduce: str | dict[str, str] = "sum",
    reduce_scope: str = "interval",
    rc_average: bool = False,
    device: str | torch.device = "cuda",
    amp_dtype: str | torch.dtype | None = None,
    batch_size: int = 128,
    tiled: bool | str = "auto",
    stitch_stride: int | None = None,
    stitch_blend: str = "auto",
    sshift: int = 0,
    eshift: int = 0,
    variant_reach: int | tuple[int, int] | None = None,
) -> tuple[CherimoyaRunner, list[str]]:
    """Register Cherimoya 1D model virtual tracks sharing one GPU pass."""
    import pymisha as pm

    runner = (
        model_or_path
        if isinstance(model_or_path, CherimoyaRunner)
        else CherimoyaRunner(
            model_or_path,
            in_window=in_window,
            out_window=out_window,
            track_idx=track_idx,
            group_idx=group_idx,
            device=device,
            amp_dtype=amp_dtype,
        )
    )
    single_str = isinstance(heads, str)
    head_list = [heads] if single_str else list(heads)
    created: list[str] = []

    for h in head_list:
        vname = prefix if single_str else f"{prefix}_{h}"
        if isinstance(reduce, dict):
            h_reduce = reduce.get(h, "center" if h == "count" else "sum")
        else:
            h_reduce = "center" if h == "count" else reduce
        _register_model_vtrack(
            pm,
            vname,
            runner=runner,
            head=h,
            input_type="seq",
            window=in_window,
            reduce=h_reduce,
            reduce_scope=reduce_scope,
            rc_average=rc_average,
            batch_size=batch_size,
            tiled=tiled if tiled in ("stitch", False) else "auto",
            stitch_stride=stitch_stride,
            stitch_blend=stitch_blend,
            sshift=sshift,
            eshift=eshift,
            variant_reach=variant_reach,
        )
        created.append(vname)
    return runner, created
