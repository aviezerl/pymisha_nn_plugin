"""``ModelRunner``: the base class of the model wrappers, and a pymisha model source.

A runner is passed to ``pm.gvtrack_create(name, runner, head=...)`` as is: it has the
attributes pymisha reads from a sequence model (``seq_len``, ``bin_size``, ``track_names``,
``score``, ``stride``, ``batch_size``). pymisha places the input windows, extracts their
sequence, calls ``score`` in batches and reduces the output bins; the runner turns base codes
into one-hot input, runs the model (with optional AMP and reverse-complement averaging) and
returns the bins of every head in ``track_names``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch


def _check_int_param(val: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    i = int(val)
    if i < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val!r}")
    return i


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
    """Base interface for neural models evaluated inside pymisha virtual tracks.

    Subclasses implement :meth:`predict_windows`. The runner is itself a pymisha model
    source: register a head with ``pm.gvtrack_create(name, runner, head=...)``; the head
    must be in ``track_names``. Virtual tracks on one runner share its forward passes.

    pymisha attributes: ``seq_len`` (``in_window * in_bin_size``), ``bin_size``
    (``out_bin_size``), ``track_names``, ``score``, ``stride`` (None: the whole output
    span) and ``batch_size``. ``rc_average`` makes ``score`` average the forward and
    reverse-complement predictions (``rc_swap_pairs`` names strand-paired heads).
    """

    in_window: int
    in_bin_size: int = 1
    out_window: int
    out_bin_size: int = 1
    device: torch.device
    amp_dtype: torch.dtype | None
    rc_swap_pairs: dict[str, str]
    pad_batch: bool
    checkpoint_path: str | None = None

    def __init__(
        self,
        *,
        in_window: int,
        out_window: int | None = None,
        out_bin_size: int = 1,
        in_bin_size: int = 1,
        device: str | torch.device = "cuda",
        amp_dtype: str | torch.dtype | None = None,
        rc_swap_pairs: dict[str, str] | None = None,
        track_names: Sequence[str] | None = None,
        rc_average: bool = False,
        batch_size: int = 128,
        stride: int | None = None,
    ) -> None:
        self.in_window = _check_int_param(in_window, "in_window", minimum=1)
        self.in_bin_size = _check_int_param(in_bin_size, "in_bin_size", minimum=1)
        self.out_window = _check_int_param(
            out_window if out_window is not None else self.in_window, "out_window", minimum=1
        )
        self.out_bin_size = _check_int_param(out_bin_size, "out_bin_size", minimum=1)
        if isinstance(device, str) and device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.amp_dtype = _resolve_amp_dtype(amp_dtype)
        self.rc_swap_pairs = dict(rc_swap_pairs or {})
        self.track_names: list[str] = [str(h) for h in (track_names or ())]
        self.rc_average = bool(rc_average)
        self.batch_size = _check_int_param(batch_size, "batch_size", minimum=1)
        self.stride = None if stride is None else _check_int_param(stride, "stride", minimum=1)
        self.pad_batch = False
        self.checkpoint_path = None
        self._has_vtracks = False   # set once gvtrack_create_model registers a head
        self.n_forward_passes: int = 0
        self.n_windows_scored: int = 0

    @property
    def in_window_bp(self) -> int:
        """Genomic input span in base pairs (``in_window * in_bin_size``)."""
        return self.in_window * self.in_bin_size

    @property
    def seq_len(self) -> int:
        """Input window in bp (pymisha model source attribute)."""
        return self.in_window_bp

    @property
    def bin_size(self) -> int:
        """bp per output bin (pymisha model source attribute)."""
        return self.out_bin_size

    def reset_stats(self) -> None:
        self.n_forward_passes = 0
        self.n_windows_scored = 0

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

    def predict_padded(
        self, x_np: np.ndarray, heads: Sequence[str], *, rc_average: bool = False
    ) -> dict[str, np.ndarray]:
        """:meth:`predict_windows`, with a short batch padded to ``batch_size`` when
        ``pad_batch`` is set on CUDA, so every call runs at one batch shape."""
        b = len(x_np)
        target = self.batch_size
        if not self.pad_batch or self.device.type != "cuda" or b == 0 or b >= target:
            return self.predict_windows(x_np, heads, rc_average=rc_average)
        out = self.predict_windows(x_np[np.arange(target) % b], heads, rc_average=rc_average)
        self.n_windows_scored -= target - b
        return {h: arr[:b] for h, arr in out.items()}

    def score(self, codes: np.ndarray) -> np.ndarray:
        """pymisha model source call: ``(n, seq_len)`` int8 base codes (0..3 = A, C, G, T;
        -1 = N or past a chromosome end, one-hot all zeros) to ``(n, bins, len(track_names))``.
        """
        if self.in_bin_size != 1:
            raise ValueError(
                f"{type(self).__name__} reads tracks, not sequence; it has no sequence score. "
                "Register it with pymisha_nn.gvtrack_create_model(..., input_type='tracks')."
            )
        if not self.track_names:
            raise ValueError(f"{type(self).__name__}.track_names is empty; list the heads to score")
        codes = np.asarray(codes)
        n, length = codes.shape
        x = np.zeros((n, 4, length), dtype=np.float32)
        r, p = np.nonzero(codes >= 0)
        x[r, codes[r, p].astype(np.int64), p] = 1.0
        out = self.predict_padded(x, self.track_names, rc_average=self.rc_average)
        cols = []
        for h in self.track_names:
            a = np.asarray(out[h])
            if a.ndim != 2:
                raise ValueError(
                    f"Head {h!r} gives {a.ndim - 1}-D output per window, not a profile of bins; "
                    "register it with pymisha_nn.gvtrack_create_model, which reads a "
                    "one-value-per-window head as a function of intervals."
                )
            cols.append(a)
        return np.stack(cols, axis=-1)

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
    ) -> dict[str, np.ndarray]:
        """Average forward and RC outputs, flipping spatial axes and swapping paired heads."""
        out: dict[str, np.ndarray] = {}
        for h in heads:
            a = fwd[h]
            partner = self.rc_swap_pairs.get(h, h)
            b = rev[partner]
            if b.ndim >= 2:
                b = b[..., ::-1]
            out[h] = 0.5 * (a + b)
        return out
