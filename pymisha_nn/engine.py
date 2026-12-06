"""Core evaluation engine for live GPU/CPU PyTorch model virtual tracks in pymisha.

Key features:
- Batched window inference under ``torch.inference_mode()`` with optional AMP and RC-averaging.
- Query-scoped multi-head cache: sibling vtracks referenced in the SAME query
  expression share a single forward pass; unreferenced registered heads are NOT
  computed, and cached arrays are released when the query finishes.
- Contiguous tiled convolutional scanner (``tiled=True`` / ``"auto"``) for strictly
  shift-equivariant models/heads.
- Global chromosome-origin strided window stitching (``tiled="stitch"``): keeps
  every forward pass at exact ``in_window`` length (preserving ``CheriBlock``
  ``(L, C)`` LayerNorm and 2D physics) while anchoring window centers to a fixed
  chromosome-origin grid (multiples of ``stitch_stride``) so ``gextract``,
  chunked verbs (``gscreen``/``gsummary``/``gquantiles``/``gcor``/``gdist``),
  and ``gtrack_create_from_model`` agree identically.
- Single-base variant substitution support (``pm.gextract_variants``), forced to
  exact window mode with consistent batch bucketing for ref and alt.
"""

from __future__ import annotations

import contextlib
import hashlib
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import pandas as pd
import torch

from .inputs import (
    extract_seq_tile_onehot,
    extract_seq_windows_onehot,
    extract_track_windows_tensor,
)


def _resolve_amp_dtype(amp_dtype: str | torch.dtype | None) -> torch.dtype | None:
    if amp_dtype is None:
        return None
    if isinstance(amp_dtype, torch.dtype):
        return amp_dtype
    key = str(amp_dtype).lower()
    if key in ("none", "fp32", "float32", "off", "false"):
        return None
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16
    if key in ("fp16", "float16", "half"):
        return torch.float16
    raise ValueError(f"Unsupported amp_dtype={amp_dtype!r}; use None, 'bf16', or 'fp16'")


class ModelRunner:
    """Base interface for neural models evaluated inside pymisha virtual tracks."""

    in_window: int
    out_window: int
    out_bin_size: int = 1
    tile_flank: int
    device: torch.device
    amp_dtype: torch.dtype | None
    rc_swap_pairs: dict[str, str]
    pad_batch: bool

    def __init__(
        self,
        *,
        in_window: int,
        out_window: int | None = None,
        out_bin_size: int = 1,
        tile_flank: int | None = None,
        device: str | torch.device = "cuda",
        amp_dtype: str | torch.dtype | None = None,
        rc_swap_pairs: dict[str, str] | None = None,
    ) -> None:
        self.in_window = int(in_window)
        self.out_window = int(out_window if out_window is not None else in_window)
        self.out_bin_size = int(out_bin_size)
        self.tile_flank = int(tile_flank if tile_flank is not None else self.in_window // 2)
        if isinstance(device, str) and device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.amp_dtype = _resolve_amp_dtype(amp_dtype)
        self.rc_swap_pairs = dict(rc_swap_pairs or {})
        self.pad_batch = False
        self.n_forward_passes: int = 0
        self.n_windows_scored: int = 0
        self.n_tiles_scored: int = 0
        self.n_stitch_spans: int = 0

    def reset_stats(self) -> None:
        self.n_forward_passes = 0
        self.n_windows_scored = 0
        self.n_tiles_scored = 0
        self.n_stitch_spans = 0

    def supports_tiled_heads(self, heads: Sequence[str], *, strict: bool = True) -> bool:
        """Return True if *all* requested heads can be evaluated in tiled mode.

        When ``strict=True`` (used by ``tiled="auto"``), returns True only if
        tiled evaluation is mathematically shift-equivariant with window mode
        (no per-example sequence-length LayerNorm drift).
        """
        return False

    def predict_windows(
        self,
        x_np: np.ndarray,
        heads: Sequence[str],
        *,
        rc_average: bool = False,
    ) -> dict[str, np.ndarray]:
        """Run one batch ``(B, C, in_window)`` and return ``{head: ndarray}``.

        Each value has shape ``(B,)`` (scalar head) or ``(B, out_L)`` (1D profile).
        """
        raise NotImplementedError

    def predict_tile(
        self,
        x_tile_np: np.ndarray,
        heads: Sequence[str],
        *,
        flank: int,
        rc_average: bool = False,
    ) -> dict[str, np.ndarray]:
        """Run one contiguous tile ``(1, C, tile_bp + 2*flank)`` and return
        ``{head: 1D ndarray of shape (tile_bp // out_bin_size,)}``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support tiled mode")

    def _autocast_ctx(self):
        enabled = self.amp_dtype is not None and self.device.type in ("cuda", "cpu")
        if self.device.type == "cpu" and self.amp_dtype == torch.float16:
            enabled = False
        return torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype if enabled else torch.float32,
            enabled=enabled,
        )

    def _combine_rc_dict(
        self,
        fwd: dict[str, np.ndarray],
        rev: dict[str, np.ndarray],
        heads: Sequence[str],
        *,
        is_tile: bool = False,
    ) -> dict[str, np.ndarray]:
        """Average forward and RC outputs, flipping spatial axes and swapping paired heads."""
        out: dict[str, np.ndarray] = {}
        for h in heads:
            a = fwd[h]
            partner = self.rc_swap_pairs.get(h, h)
            b = rev[partner]
            if is_tile:
                b = b[::-1]
            elif b.ndim >= 2:
                b = b[..., ::-1]
            out[h] = 0.5 * (a + b)
        return out


# ---------------------------------------------------------------------------
# Query-scoped execution context (active heads, variant window lock, cache lifecycle)
# ---------------------------------------------------------------------------


@dataclass
class _QueryContext:
    active_vtracks: frozenset[str] | None = None
    force_window: bool = False
    uniform_bucket: bool = False


_CTX_STACK: list[_QueryContext] = []


def _current_ctx() -> _QueryContext:
    if not _CTX_STACK:
        return _QueryContext()
    # Merge nested contexts conservatively: active_vtracks from innermost non-None,
    # force_window / uniform_bucket OR'd across the stack.
    active: frozenset[str] | None = None
    force_win = False
    unif_bkt = False
    for c in _CTX_STACK:
        if c.active_vtracks is not None:
            active = c.active_vtracks
        if c.force_window:
            force_win = True
        if c.uniform_bucket:
            unif_bkt = True
    return _QueryContext(
        active_vtracks=active,
        force_window=force_win,
        uniform_bucket=unif_bkt,
    )


@contextlib.contextmanager
def query_scope(
    *,
    active_vtracks: set[str] | frozenset[str] | None = None,
    force_window: bool = False,
    uniform_bucket: bool = False,
    clear_cache_on_exit: bool = True,
) -> Iterator[None]:
    """Scope active model vtracks, variant evaluation mode, and cache lifetime."""
    outermost = len(_CTX_STACK) == 0
    _CTX_STACK.append(
        _QueryContext(
            active_vtracks=frozenset(active_vtracks) if active_vtracks is not None else None,
            force_window=bool(force_window),
            uniform_bucket=bool(uniform_bucket),
        )
    )
    try:
        yield
    finally:
        _CTX_STACK.pop()
        if outermost and clear_cache_on_exit:
            clear_model_cache()


# ---------------------------------------------------------------------------
# Compact LRU cache for sibling vtracks sharing one model pass within a query
# ---------------------------------------------------------------------------

_CACHE_MAX_ENTRIES = 2
_SHARED_CACHE: OrderedDict[tuple[Any, ...], dict[str, np.ndarray]] = OrderedDict()


def clear_model_cache() -> None:
    """Clear the shared multi-head chunk cache."""
    _SHARED_CACHE.clear()


def _array_hash(arr: np.ndarray) -> bytes:
    arr_c = np.ascontiguousarray(arr)
    h = hashlib.blake2b(digest_size=16)
    h.update(str(arr_c.shape).encode("ascii"))
    h.update(str(arr_c.dtype).encode("ascii"))
    if arr_c.dtype == object:
        codes, uniques = pd.factorize(arr_c, sort=False)
        h.update(np.ascontiguousarray(codes, dtype=np.int64).tobytes())
        h.update("\x00".join(str(u) for u in uniques).encode("utf-8"))
    else:
        h.update(arr_c.tobytes())
    return h.digest()


def _intervals_fingerprint(
    chroms: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    subs: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[Any, ...]:
    fp: list[Any] = [
        len(starts),
        _array_hash(chroms),
        _array_hash(starts),
        _array_hash(ends),
    ]
    if subs is not None:
        fp.append(_array_hash(np.asarray(subs[0], dtype=np.int64)))
        fp.append(_array_hash(np.asarray(subs[1], dtype=np.int64)))
    else:
        fp.append(None)
    return tuple(fp)


def _eval_group_key(cfg: dict[str, Any]) -> tuple[Any, ...]:
    """Vtracks with the same group key can share a single GPU forward pass."""
    return (
        id(cfg["runner"]),
        cfg.get("input_type", "seq"),
        tuple(cfg.get("tracks") or ()),
        int(cfg.get("track_binsize") or 0),
        float(cfg.get("fill_nan", 0.0)),
        int(cfg["window"]),
        int(cfg.get("sshift", 0)),
        int(cfg.get("eshift", 0)),
        bool(cfg.get("rc_average", False)),
        cfg.get("tiled", "auto"),
        int(cfg.get("tile_size", 32768)),
        int(cfg.get("tile_flank", cfg["window"] // 2)),
        cfg.get("stitch_stride"),
        cfg.get("stitch_blend", "auto"),
    )


def get_model_variant_reach(cfg: dict[str, Any]) -> tuple[int, int]:
    """Return conservative (lo, hi) reach for pymisha's ``gextract_variants``.

    For a bin ``[s, e)`` with shifts ``(sshift, eshift)`` and centered model window
    ``W``, the model reads ``[mid - W//2, mid - W//2 + W)`` where
    ``mid = (s + sshift + e + eshift) // 2``. That interval is guaranteed to lie
    within ``[s + lo, e + hi)`` for ``lo = sshift - W//2``, ``hi = eshift + (W - W//2)``.

    If ``cfg["variant_reach"]`` is set (int radius ``R`` or ``(lo, hi)`` tuple),
    that explicit reach overrides the full input window (useful for focused ISM).
    """
    vr = cfg.get("variant_reach")
    sshift = int(cfg.get("sshift", 0))
    eshift = int(cfg.get("eshift", 0))
    if vr is not None:
        if isinstance(vr, (tuple, list)) and len(vr) == 2:
            return (sshift + int(vr[0]), eshift + int(vr[1]))
        r = int(vr)
        return (sshift - r, eshift + r)
    w = int(cfg["window"])
    half = w // 2
    return (sshift - half, eshift + (w - half))


# ---------------------------------------------------------------------------
# Reduction helpers (window mode & tiled/stitched mode)
# ---------------------------------------------------------------------------

_WIDE_INTERVAL_WARNED: bool = False


def _reduce_1d_slice(arr_1d: np.ndarray, reduce: str | Callable[[np.ndarray], float]) -> float:
    if arr_1d.size == 0:
        return float("nan")
    if callable(reduce):
        return float(reduce(arr_1d))
    r = str(reduce).lower()
    if r in ("mean", "avg"):
        return float(np.mean(arr_1d))
    if r == "sum":
        return float(np.sum(arr_1d))
    if r == "max":
        return float(np.max(arr_1d))
    if r == "min":
        return float(np.min(arr_1d))
    if r == "center":
        return float(arr_1d[arr_1d.size // 2])
    if r == "first":
        return float(arr_1d[0])
    if r == "last":
        return float(arr_1d[-1])
    if r == "lse":
        m = float(np.max(arr_1d))
        return m + float(np.log(np.sum(np.exp(arr_1d - m))))
    raise ValueError(f"Unsupported reduce={reduce!r}")


def _reduce_2d_axis1(arr_2d: np.ndarray, reduce: str | Callable[[np.ndarray], float]) -> np.ndarray:
    """Vectorized reduction of shape (B, K) -> (B,) float64."""
    if arr_2d.shape[1] == 0:
        return np.full(arr_2d.shape[0], np.nan, dtype=np.float64)
    if callable(reduce):
        return np.array([float(reduce(arr_2d[i])) for i in range(arr_2d.shape[0])], dtype=np.float64)
    r = str(reduce).lower()
    if r in ("mean", "avg"):
        return np.mean(arr_2d, axis=1, dtype=np.float64)
    if r == "sum":
        return np.sum(arr_2d, axis=1, dtype=np.float64)
    if r == "max":
        return np.max(arr_2d, axis=1).astype(np.float64, copy=False)
    if r == "min":
        return np.min(arr_2d, axis=1).astype(np.float64, copy=False)
    if r == "center":
        return arr_2d[:, arr_2d.shape[1] // 2].astype(np.float64, copy=False)
    if r == "first":
        return arr_2d[:, 0].astype(np.float64, copy=False)
    if r == "last":
        return arr_2d[:, -1].astype(np.float64, copy=False)
    if r == "lse":
        m = np.max(arr_2d, axis=1, keepdims=True).astype(np.float64)
        return m[:, 0] + np.log(np.sum(np.exp(arr_2d.astype(np.float64) - m), axis=1))
    raise ValueError(f"Unsupported reduce={reduce!r}")


def _reduce_batch_head(
    arr: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    centers: np.ndarray,
    *,
    out_bin_size: int,
    reduce: str | Callable[[np.ndarray], float],
    reduce_scope: str,
) -> np.ndarray:
    """Reduce model batch output (B,) or (B, out_L) to (B,) float64."""
    global _WIDE_INTERVAL_WARNED

    if arr.ndim == 1:
        return np.asarray(arr, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1:
        return np.asarray(arr[:, 0], dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected model head output of shape (B,) or (B, L), got {arr.shape}. "
            "Use a channel selector or custom output_transform to produce a 1D/scalar head."
        )

    b, out_l = arr.shape
    if reduce_scope == "output_window":
        return _reduce_2d_axis1(arr, reduce)
    if reduce_scope != "interval":
        raise ValueError(f"reduce_scope must be 'interval' or 'output_window', got {reduce_scope!r}")

    out_span_bp = out_l * out_bin_size
    if not _WIDE_INTERVAL_WARNED and np.any((ends - starts) > out_span_bp):
        _WIDE_INTERVAL_WARNED = True
        max_w = int(np.max(ends - starts))
        warnings.warn(
            f"Model virtual track received interval(s) wider than the model output window "
            f"({max_w} bp > {out_span_bp} bp); reducing over the centered {out_span_bp} bp "
            f"output window. Use tiled='stitch' or an integer iterator to cover wider intervals.",
            RuntimeWarning,
            stacklevel=4,
        )

    out_starts = centers - (out_span_bp // 2)
    rel_s = np.maximum(0, (starts - out_starts) // out_bin_size)
    rel_e = np.minimum(out_l, (ends - out_starts + out_bin_size - 1) // out_bin_size)

    # Guarantee at least 1 bin when interval width < out_bin_size or rounds to empty
    empty = rel_e <= rel_s
    if np.any(empty):
        c_bin = np.clip((centers - out_starts) // out_bin_size, 0, out_l - 1)
        rel_s = np.where(empty, c_bin, rel_s)
        rel_e = np.where(empty, c_bin + 1, rel_e)

    # Fast vectorized path when every row in the batch maps to the same slice
    if np.all(rel_s == rel_s[0]) and np.all(rel_e == rel_e[0]):
        s0, e0 = int(rel_s[0]), int(rel_e[0])
        if e0 - s0 == 1:
            return arr[:, s0].astype(np.float64, copy=False)
        return _reduce_2d_axis1(arr[:, s0:e0], reduce)

    out = np.empty(b, dtype=np.float64)
    for i in range(b):
        out[i] = _reduce_1d_slice(arr[i, int(rel_s[i]) : int(rel_e[i])], reduce)
    return out


def _reduce_tile_intervals(
    tile_arr: np.ndarray,
    tile_start: int,
    iv_starts: np.ndarray,
    iv_ends: np.ndarray,
    *,
    out_bin_size: int,
    reduce: str | Callable[[np.ndarray], float],
) -> np.ndarray:
    """Aggregate intervals [iv_starts, iv_ends) over a contiguous 1D tile array."""
    tile_len = len(tile_arr)
    rel_s = np.clip((iv_starts - tile_start) // out_bin_size, 0, tile_len - 1)
    rel_e = np.clip((iv_ends - tile_start + out_bin_size - 1) // out_bin_size, 1, tile_len)
    empty = rel_e <= rel_s
    if np.any(empty):
        rel_e = np.where(empty, np.minimum(rel_s + 1, tile_len), rel_e)

    # Single-bin fast path (e.g. iterator=1 on 1 bp tracks)
    if np.all(rel_e - rel_s == 1):
        return tile_arr[rel_s].astype(np.float64, copy=False)

    if not callable(reduce):
        r = str(reduce).lower()
        if r == "center":
            mid = (rel_s + rel_e) // 2
            return tile_arr[mid].astype(np.float64, copy=False)
        if r == "first":
            return tile_arr[rel_s].astype(np.float64, copy=False)
        if r == "last":
            return tile_arr[rel_e - 1].astype(np.float64, copy=False)
        if r in ("sum", "mean", "avg"):
            cs = np.empty(tile_len + 1, dtype=np.float64)
            cs[0] = 0.0
            np.cumsum(tile_arr.astype(np.float64, copy=False), out=cs[1:])
            sums = cs[rel_e] - cs[rel_s]
            if r == "sum":
                return sums
            return sums / (rel_e - rel_s)

        widths = rel_e - rel_s
        if np.all(widths == widths[0]):
            w = int(widths[0])
            if len(rel_s) * w <= 4_000_000:
                idx = rel_s[:, None] + np.arange(w, dtype=np.int64)[None, :]
                return _reduce_2d_axis1(tile_arr[idx], reduce)

    out = np.empty(len(rel_s), dtype=np.float64)
    for i in range(len(rel_s)):
        out[i] = _reduce_1d_slice(tile_arr[int(rel_s[i]) : int(rel_e[i])], reduce)
    return out


# ---------------------------------------------------------------------------
# Tiled & stitched scheduling planners
# ---------------------------------------------------------------------------


@dataclass
class _TilePlan:
    chrom: str
    tile_start: int
    tile_end: int
    row_indices: np.ndarray  # indices into original intervals array


def _build_tile_plans(
    chroms: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    *,
    tile_size: int,
    max_gap: int,
) -> list[_TilePlan]:
    """Cluster intervals per chromosome into contiguous spans of width <= tile_size.

    Every interval is assigned cleanly to a single span covering [s, e). Intervals
    wider than tile_size expand that span so they are never split mid-interval.
    """
    n = len(starts)
    if n == 0:
        return []

    plans: list[_TilePlan] = []
    chrom_order = pd.Series(chroms).groupby(chroms, sort=False).indices

    for chrom, idxs in chrom_order.items():
        idxs = np.asarray(idxs, dtype=np.int64)
        c_s = starts[idxs]
        c_e = ends[idxs]
        order = np.argsort(c_s, kind="mergesort")
        idxs = idxs[order]
        c_s = c_s[order]
        c_e = c_e[order]

        cur_start = int(c_s[0])
        cur_end = int(c_e[0])
        cur_rows = [0]

        for j in range(1, len(idxs)):
            s_j = int(c_s[j])
            e_j = int(c_e[j])
            proposed_end = max(cur_end, e_j)
            if (s_j - cur_end) > max_gap or (proposed_end - cur_start) > tile_size:
                plans.append(
                    _TilePlan(
                        chrom=str(chrom),
                        tile_start=cur_start,
                        tile_end=cur_end,
                        row_indices=idxs[np.asarray(cur_rows, dtype=np.int64)],
                    )
                )
                cur_start = s_j
                cur_end = e_j
                cur_rows = [j]
            else:
                cur_end = proposed_end
                cur_rows.append(j)

        plans.append(
            _TilePlan(
                chrom=str(chrom),
                tile_start=cur_start,
                tile_end=cur_end,
                row_indices=idxs[np.asarray(cur_rows, dtype=np.int64)],
            )
        )
    return plans


def _should_use_tiled(
    tiled_opt: bool | str,
    runner: ModelRunner,
    siblings: list[tuple[str, dict[str, Any]]],
    chroms: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    subs: tuple[np.ndarray, np.ndarray] | None,
    *,
    window: int,
    tile_size: int,
    flank: int,
    force_window: bool,
) -> list[_TilePlan] | None:
    """Decide whether to evaluate via contiguous large tiles; return plans or None."""
    if force_window or tiled_opt is False or tiled_opt == "stitch" or subs is not None:
        return None
    if len(starts) == 0:
        return None
    if siblings[0][1].get("input_type", "seq") != "seq":
        return None
    heads = [cfg["head"] for _, cfg in siblings]
    strict = tiled_opt == "auto"
    if not runner.supports_tiled_heads(heads, strict=strict):
        return None
    for _, cfg in siblings:
        if cfg.get("reduce_scope", "interval") != "interval":
            return None

    plans = _build_tile_plans(chroms, starts, ends, tile_size=tile_size, max_gap=2 * flank)
    if tiled_opt is True:
        return plans

    window_bases = len(starts) * int(window)
    tiled_bases = sum((p.tile_end - p.tile_start) + 2 * flank for p in plans)
    if tiled_bases < 0.5 * window_bases:
        return plans
    return None


def _should_use_stitched(
    tiled_opt: bool | str,
    stitch_stride: int | None,
    runner: ModelRunner,
    siblings: list[tuple[str, dict[str, Any]]],
    chroms: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    subs: tuple[np.ndarray, np.ndarray] | None,
    *,
    force_window: bool,
    max_span_bp: int = 1_000_000,
) -> tuple[list[_TilePlan], int] | None:
    """Decide whether to evaluate via strided exact-length window stitching.

    Activates when ``tiled="stitch"`` OR ``stitch_stride`` is explicitly set,
    keeping every forward pass at the exact ``in_window`` training length while
    placing window centers on a fixed chromosome-origin grid (multiples of
    ``stride``) so chunked verbs and ``gextract`` produce identical values.
    """
    if force_window or subs is not None or len(starts) == 0:
        return None
    if tiled_opt is False:
        return None
    if tiled_opt != "stitch" and stitch_stride is None:
        return None
    if siblings[0][1].get("input_type", "seq") != "seq":
        return None
    if runner.out_window <= 1:
        return None
    for _, cfg in siblings:
        if cfg.get("reduce_scope", "interval") != "interval":
            return None

    out_bp = runner.out_window * runner.out_bin_size
    stride = int(stitch_stride) if stitch_stride is not None else max(runner.out_bin_size, out_bp // 2)
    if stride <= 0 or stride > out_bp:
        raise ValueError(
            f"stitch_stride must be in [1, {out_bp}] (model out_window={runner.out_window} × "
            f"out_bin_size={runner.out_bin_size}), got {stride}"
        )
    if stride % runner.out_bin_size != 0:
        raise ValueError(
            f"stitch_stride ({stride}) must be divisible by out_bin_size ({runner.out_bin_size})"
        )

    plans = _build_tile_plans(
        chroms, starts, ends, tile_size=max_span_bp, max_gap=stride
    )
    return plans, stride


# ---------------------------------------------------------------------------
# Main entry point called by pymisha's patched _compute_vtrack_values
# ---------------------------------------------------------------------------


def compute_model_vtrack(
    pm: Any,
    vtrack_name: str,
    cfg: dict[str, Any],
    intervals: pd.DataFrame,
    *,
    subs: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Evaluate a registered ``kind == "model"`` virtual track over *intervals*."""
    from pymisha import _shared

    # Reject gvtrack_filter explicitly rather than silently ignoring it
    filt = cfg.get("filter")
    if filt is not None and (not isinstance(filt, pd.DataFrame) or len(filt) > 0):
        raise NotImplementedError(
            f"gvtrack_filter is not supported on model virtual track '{vtrack_name}'. "
            "Mask intervals explicitly via gintervals_diff() or an expression filter."
        )

    n = len(intervals)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    ctx = _current_ctx()
    chroms = intervals["chrom"].astype(str).to_numpy(dtype=object)
    raw_starts = intervals["start"].to_numpy(dtype=np.int64, copy=False)
    raw_ends = intervals["end"].to_numpy(dtype=np.int64, copy=False)

    sshift = int(cfg.get("sshift", 0))
    eshift = int(cfg.get("eshift", 0))
    starts = raw_starts + sshift
    ends = raw_ends + eshift

    db_info = pm.gdb_info()
    db_path = str(db_info.get("path", "")) if isinstance(db_info, dict) else str(db_info)
    group_key = _eval_group_key(cfg)
    mode_tag = (ctx.force_window, ctx.uniform_bucket)
    cache_key = (db_path, group_key, mode_tag, _intervals_fingerprint(chroms, starts, ends, subs))

    cached = _SHARED_CACHE.get(cache_key)
    if cached is not None and vtrack_name in cached:
        _SHARED_CACHE.move_to_end(cache_key)
        return cached[vtrack_name]

    # Collect ONLY registered sibling vtracks that are ALSO active in the current query
    # (when called inside a hooked pymisha query); avoids computing unused heads (e.g.
    # skipping 2D physics when only `G` is queried even if `A` is also registered).
    active_set = ctx.active_vtracks
    siblings: list[tuple[str, dict[str, Any]]] = []
    for name, other_cfg in _shared._VTRACKS.items():
        if other_cfg.get("kind") != "model":
            continue
        if active_set is not None and name not in active_set:
            continue
        if _eval_group_key(other_cfg) == group_key:
            siblings.append((name, other_cfg))
    if not any(name == vtrack_name for name, _ in siblings):
        siblings.append((vtrack_name, cfg))

    runner: ModelRunner = cfg["runner"]
    window = int(cfg["window"])
    rc_average = bool(cfg.get("rc_average", False))
    batch_size = int(cfg.get("batch_size", 128))
    tiled_opt = cfg.get("tiled", "auto")
    tile_size = int(cfg.get("tile_size", 32768))
    tile_flank = int(cfg.get("tile_flank", runner.tile_flank))
    stitch_stride = cfg.get("stitch_stride")
    stitch_blend = str(cfg.get("stitch_blend", "auto")).lower()
    heads = sorted({sib_cfg["head"] for _, sib_cfg in siblings})

    tile_plans = _should_use_tiled(
        tiled_opt,
        runner,
        siblings,
        chroms,
        starts,
        ends,
        subs,
        window=window,
        tile_size=tile_size,
        flank=tile_flank,
        force_window=ctx.force_window,
    )
    stitch_decision = (
        None
        if tile_plans is not None
        else _should_use_stitched(
            tiled_opt,
            stitch_stride,
            runner,
            siblings,
            chroms,
            starts,
            ends,
            subs,
            force_window=ctx.force_window,
        )
    )

    # Always initialize to NaN so empty/skipped rows are never uninitialized memory
    results: dict[str, np.ndarray] = {
        sib_name: np.full(n, np.nan, dtype=np.float64) for sib_name, _ in siblings
    }

    if tile_plans is not None:
        _eval_tiled_siblings(
            pm, runner, siblings, heads, tile_plans, starts, ends, results,
            flank=tile_flank, tile_size=tile_size, rc_average=rc_average,
        )
    elif stitch_decision is not None:
        stitch_plans, resolved_stride = stitch_decision
        _eval_stitched_siblings(
            pm, runner, cfg, siblings, heads, stitch_plans, chroms, starts, ends, results,
            window=window, stride=resolved_stride, blend=stitch_blend,
            batch_size=batch_size, rc_average=rc_average,
            uniform_bucket=ctx.uniform_bucket,
        )
    else:
        _eval_window_siblings(
            pm, runner, cfg, siblings, heads, chroms, starts, ends, results,
            subs=subs, window=window, batch_size=batch_size, rc_average=rc_average,
            uniform_bucket=ctx.uniform_bucket,
        )

    # Only retain in the shared cache when >1 sibling vtracks can reuse it in this query
    if len(siblings) > 1 or len(_CTX_STACK) > 0:
        _SHARED_CACHE[cache_key] = results
        while len(_SHARED_CACHE) > _CACHE_MAX_ENTRIES:
            _SHARED_CACHE.popitem(last=False)

    return results[vtrack_name]


def _eval_tiled_siblings(
    pm: Any,
    runner: ModelRunner,
    siblings: list[tuple[str, dict[str, Any]]],
    heads: list[str],
    tile_plans: list[_TilePlan],
    starts: np.ndarray,
    ends: np.ndarray,
    results: dict[str, np.ndarray],
    *,
    flank: int,
    tile_size: int,
    rc_average: bool,
) -> None:
    """Evaluate sibling heads across contiguous chromosome tiles.

    Only right-pads tail tiles to ``tile_size`` when multiple tiles exist AND
    the tail tile is at least half of ``tile_size`` (avoids 35x waste on tiny
    scattered intervals when ``tiled=True`` is explicitly requested).
    """
    multi_tiles = len(tile_plans) > 1
    for plan in tile_plans:
        tile_bp = plan.tile_end - plan.tile_start
        if tile_bp <= 0:
            continue
        pad_to_full = multi_tiles and (tile_size // 2 <= tile_bp < tile_size)
        fetch_end = (plan.tile_start + tile_size + flank) if pad_to_full else (plan.tile_end + flank)
        x_tile = extract_seq_tile_onehot(
            pm, plan.chrom, plan.tile_start - flank, fetch_end
        )
        tile_out = runner.predict_tile(
            x_tile, heads, flank=flank, rc_average=rc_average
        )
        rows = plan.row_indices
        iv_s = starts[rows]
        iv_e = ends[rows]
        out_bins = (tile_bp + runner.out_bin_size - 1) // runner.out_bin_size
        for sib_name, sib_cfg in siblings:
            head_arr = tile_out[sib_cfg["head"]][:out_bins]
            vals = _reduce_tile_intervals(
                head_arr,
                plan.tile_start,
                iv_s,
                iv_e,
                out_bin_size=runner.out_bin_size,
                reduce=sib_cfg.get("reduce", "mean"),
            )
            results[sib_name][rows] = vals


def _predict_windows_padded(
    runner: ModelRunner,
    x_batch: np.ndarray,
    heads: Sequence[str],
    *,
    batch_size: int,
    rc_average: bool,
    uniform_bucket: bool = False,
) -> dict[str, np.ndarray]:
    """Call ``runner.predict_windows`` with fixed-shape batch bucketing when
    ``runner.pad_batch`` is enabled (avoids per-tail-size Triton JIT stalls).

    When ``uniform_bucket=True`` (used inside ``gextract_variants``), always
    pads to ``batch_size`` so ``ref`` (B=1) and ``alt`` (B=N) execute inside the
    exact same Triton kernel bucket (zero batch-bucket noise on ISM deltas).
    """
    b = len(x_batch)
    if not runner.pad_batch or runner.device.type != "cuda" or b == 0 or b == batch_size:
        return runner.predict_windows(x_batch, heads, rc_average=rc_average)
    if uniform_bucket:
        target = batch_size
    else:
        target = 32 if (b <= 32 and batch_size > 32) else batch_size
    if b == target:
        return runner.predict_windows(x_batch, heads, rc_average=rc_average)
    pad_idx = np.arange(target, dtype=np.int64) % b
    x_pad = x_batch[pad_idx]
    out_pad = runner.predict_windows(x_pad, heads, rc_average=rc_average)
    runner.n_windows_scored -= (target - b)
    return {h: arr[:b] for h, arr in out_pad.items()}


def _eval_stitched_siblings(
    pm: Any,
    runner: ModelRunner,
    cfg: dict[str, Any],
    siblings: list[tuple[str, dict[str, Any]]],
    heads: list[str],
    stitch_plans: list[_TilePlan],
    chroms: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    results: dict[str, np.ndarray],
    *,
    window: int,
    stride: int,
    blend: str,
    batch_size: int,
    rc_average: bool,
    uniform_bucket: bool = False,
) -> None:
    """Evaluate exact ``in_window``-length strided windows anchored on a global
    chromosome-origin grid (multiples of ``stride``) and stitch their outputs.

    Because window centers depend ONLY on chromosome coordinates (not chunk or
    query boundaries), ``gextract``, chunked verbs (``gscreen``, ``gsummary``,
    ``gquantiles``, ``gcor``, ``gdist``), and ``gtrack_create_from_model``
    produce identical results on every bin.

    For sparse/isolated clusters where stitching would run >= as many windows as
    exact per-interval evaluation (e.g. scattered peaks), automatically delegates
    those rows to exact centered window mode.
    """
    out_bin = runner.out_bin_size
    out_l = runner.out_window
    out_bp = out_l * out_bin
    half_in = window // 2
    half_out = out_bp // 2

    if blend == "auto":
        use_linear = stride <= (out_bp // 2)
    elif blend == "linear":
        use_linear = stride < out_bp
    elif blend == "crop":
        use_linear = False
    else:
        raise ValueError(f"stitch_blend must be 'auto', 'linear', or 'crop', got {blend!r}")

    if use_linear:
        u = np.arange(out_l, dtype=np.float64) + 0.5
        tri_w = np.minimum(u, out_l - u)  # shape (out_l,)
    else:
        tri_w = None

    stride_bins = stride // out_bin
    crop_lo = (out_l - stride_bins) // 2
    crop_hi = crop_lo + stride_bins
    # Exact center offset for both even and odd stride_bins:
    # (center_k - half_out) + crop_lo * out_bin == k * stride
    crop_center_offset = half_out - crop_lo * out_bin

    # Collect sparse/isolated clusters to evaluate in exact centered window mode
    window_fallback_rows: list[np.ndarray] = []

    for plan in stitch_plans:
        span_s = plan.tile_start
        span_e = plan.tile_end
        if span_e <= span_s:
            continue

        aligned_s = (span_s // out_bin) * out_bin
        aligned_e = ((span_e + out_bin - 1) // out_bin) * out_bin
        aligned_bins = (aligned_e - aligned_s) // out_bin

        if use_linear:
            # Global chromosome-origin grid: c_k = k * stride (k >= 0).
            # Include every k >= 0 whose output [k*stride - half_out, k*stride + half_out)
            # overlaps [aligned_s, aligned_e), plus ensuring c_{k_lo} <= aligned_s and
            # c_{k_hi} >= aligned_e for smooth scalar interpolation across chunk edges.
            k_lo = max(0, min(aligned_s // stride, (aligned_s - half_out) // stride + 1))
            k_hi = max(
                (aligned_e + stride - 1) // stride,
                (aligned_e - 1 + half_out) // stride,
            )
            ks = np.arange(k_lo, k_hi + 1, dtype=np.int64)
            centers = ks * stride
            buf_start = aligned_s
            buf_bins = aligned_bins
        else:
            # Global chromosome-origin grid: window k owns [k * stride, (k + 1) * stride).
            # Add one bracketing grid cell on each end so scalar np.interp never
            # clamps flat at chunk/span edges and agrees identically across chunks.
            k_core_lo = aligned_s // stride
            k_core_hi = (aligned_e - 1) // stride
            k_lo = max(0, k_core_lo - 1)
            k_hi = k_core_hi + 1
            ks = np.arange(k_lo, k_hi + 1, dtype=np.int64)
            centers = ks * stride + crop_center_offset
            buf_start = k_lo * stride
            buf_bins = len(ks) * stride_bins

        n_win = len(centers)

        # Fallback for sparse/isolated clusters (e.g. scattered peaks):
        # if stitching wouldn't save windows vs exact per-interval scoring, use
        # exact centered windows instead of off-center stitched windows!
        if n_win >= len(plan.row_indices):
            window_fallback_rows.append(plan.row_indices)
            continue

        runner.n_stitch_spans += 1
        win_starts = centers - half_in
        win_chroms = np.full(n_win, plan.chrom, dtype=object)

        stitched_spatial: dict[str, np.ndarray] = {}
        stitched_weight: np.ndarray | None = None
        stitched_scalar: dict[str, np.ndarray] = {}
        first_spatial_head: str | None = None

        super_batch = max(batch_size * 4, 512)
        for sb_lo in range(0, n_win, super_batch):
            sb_hi = min(sb_lo + super_batch, n_win)
            x_sb = extract_seq_windows_onehot(
                pm, win_chroms[sb_lo:sb_hi], win_starts[sb_lo:sb_hi], window, subs=None
            )
            sb_len = sb_hi - sb_lo
            for b_lo in range(0, sb_len, batch_size):
                b_hi = min(b_lo + batch_size, sb_len)
                g_lo = sb_lo + b_lo
                g_hi = sb_lo + b_hi

                out_dict = _predict_windows_padded(
                    runner,
                    x_sb[b_lo:b_hi],
                    heads,
                    batch_size=batch_size,
                    rc_average=rc_average,
                    uniform_bucket=uniform_bucket,
                )

                for h in heads:
                    arr = out_dict[h]
                    if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
                        vals_1d = arr.ravel().astype(np.float64, copy=False)
                        if h not in stitched_scalar:
                            stitched_scalar[h] = np.empty(n_win, dtype=np.float64)
                        stitched_scalar[h][g_lo:g_hi] = vals_1d
                    elif arr.ndim == 2:
                        if use_linear:
                            if h not in stitched_spatial:
                                stitched_spatial[h] = np.zeros(buf_bins, dtype=np.float64)
                            if first_spatial_head is None:
                                first_spatial_head = h
                                stitched_weight = np.zeros(buf_bins, dtype=np.float64)
                            add_w = h == first_spatial_head
                            buf = stitched_spatial[h]
                            assert tri_w is not None and stitched_weight is not None
                            for j in range(g_hi - g_lo):
                                w_idx = g_lo + j
                                w_out_s = int(centers[w_idx]) - half_out
                                ov_s = max(buf_start, w_out_s)
                                ov_e = min(aligned_e, w_out_s + out_bp)
                                if ov_e <= ov_s:
                                    continue
                                dst_s = (ov_s - buf_start) // out_bin
                                dst_e = (ov_e - buf_start) // out_bin
                                src_s = (ov_s - w_out_s) // out_bin
                                src_e = src_s + (dst_e - dst_s)
                                buf[dst_s:dst_e] += arr[j, src_s:src_e] * tri_w[src_s:src_e]
                                if add_w:
                                    stitched_weight[dst_s:dst_e] += tri_w[src_s:src_e]
                        else:
                            if h not in stitched_spatial:
                                stitched_spatial[h] = np.empty(buf_bins, dtype=np.float32)
                            cropped = arr[:, crop_lo:crop_hi].reshape(-1)
                            stitched_spatial[h][g_lo * stride_bins : g_hi * stride_bins] = cropped
                    else:
                        raise ValueError(
                            f"Head {h!r} returned unsupported shape {arr.shape} in stitched mode"
                        )

        if use_linear and stitched_weight is not None:
            safe_w = np.where(stitched_weight > 0.0, stitched_weight, 1.0)
            for h in stitched_spatial:
                stitched_spatial[h] /= safe_w

        rows = plan.row_indices
        iv_s = starts[rows]
        iv_e = ends[rows]
        iv_mid = (iv_s + iv_e) // 2

        for sib_name, sib_cfg in siblings:
            h = sib_cfg["head"]
            if h in stitched_spatial:
                results[sib_name][rows] = _reduce_tile_intervals(
                    stitched_spatial[h],
                    buf_start,
                    iv_s,
                    iv_e,
                    out_bin_size=out_bin,
                    reduce=sib_cfg.get("reduce", "mean"),
                )
            elif h in stitched_scalar:
                results[sib_name][rows] = np.interp(iv_mid, centers, stitched_scalar[h])
            else:
                raise RuntimeError(f"Head {h!r} missing from stitched output buffers")

    # Evaluate any sparse/isolated clusters in exact centered window mode in one batched call
    if window_fallback_rows:
        fb_rows = np.concatenate(window_fallback_rows)
        fb_results = {sib_name: np.full(len(fb_rows), np.nan, dtype=np.float64) for sib_name, _ in siblings}
        _eval_window_siblings(
            pm,
            runner,
            cfg,
            siblings,
            heads,
            chroms[fb_rows],
            starts[fb_rows],
            ends[fb_rows],
            fb_results,
            subs=None,
            window=window,
            batch_size=batch_size,
            rc_average=rc_average,
            uniform_bucket=uniform_bucket,
        )
        for sib_name in results:
            results[sib_name][fb_rows] = fb_results[sib_name]


def _eval_window_siblings(
    pm: Any,
    runner: ModelRunner,
    cfg: dict[str, Any],
    siblings: list[tuple[str, dict[str, Any]]],
    heads: list[str],
    chroms: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    results: dict[str, np.ndarray],
    *,
    subs: tuple[np.ndarray, np.ndarray] | None,
    window: int,
    batch_size: int,
    rc_average: bool,
    uniform_bucket: bool = False,
) -> None:
    """Evaluate sibling heads batch-by-batch over centered windows."""
    n = len(starts)
    centers = (starts + ends) // 2  # integer midpoint (A7)
    half = window // 2
    win_starts = centers - half
    input_type = cfg.get("input_type", "seq")
    tracks = cfg.get("tracks")
    track_binsize = int(cfg.get("track_binsize") or 1)
    fill_nan = float(cfg.get("fill_nan", 0.0))

    super_batch = max(batch_size * 4, 512)
    for sb_lo in range(0, n, super_batch):
        sb_hi = min(sb_lo + super_batch, n)
        sb_subs = None
        if subs is not None:
            sb_subs = (subs[0][sb_lo:sb_hi], subs[1][sb_lo:sb_hi])

        if input_type == "seq":
            x_sb = extract_seq_windows_onehot(
                pm, chroms[sb_lo:sb_hi], win_starts[sb_lo:sb_hi], window, subs=sb_subs
            )
        elif input_type == "tracks":
            x_sb = extract_track_windows_tensor(
                pm,
                tracks,
                chroms[sb_lo:sb_hi],
                win_starts[sb_lo:sb_hi],
                window,
                binsize=track_binsize,
                fill_nan=fill_nan,
            )
        else:
            raise ValueError(f"Unsupported input_type={input_type!r}; use 'seq' or 'tracks'")

        sb_len = sb_hi - sb_lo
        for b_lo in range(0, sb_len, batch_size):
            b_hi = min(b_lo + batch_size, sb_len)
            g_lo = sb_lo + b_lo
            g_hi = sb_lo + b_hi

            out_dict = _predict_windows_padded(
                runner,
                x_sb[b_lo:b_hi],
                heads,
                batch_size=batch_size,
                rc_average=rc_average,
                uniform_bucket=uniform_bucket,
            )
            b_s = starts[g_lo:g_hi]
            b_e = ends[g_lo:g_hi]
            b_c = centers[g_lo:g_hi]

            for sib_name, sib_cfg in siblings:
                head_arr = out_dict[sib_cfg["head"]]
                results[sib_name][g_lo:g_hi] = _reduce_batch_head(
                    head_arr,
                    b_s,
                    b_e,
                    b_c,
                    out_bin_size=runner.out_bin_size,
                    reduce=sib_cfg.get("reduce", "mean"),
                    reduce_scope=sib_cfg.get("reduce_scope", "interval"),
                )
