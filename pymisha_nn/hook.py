"""Idempotent runtime hooks into pymisha's virtual-track, GPU, query & variant evaluators.

Does NOT modify any files in the installed pymisha conda environment.
Calling ``install(pm)`` (done automatically when creating a model vtrack)
wraps four minimal extension points in pymisha:

1. ``_compute_vtrack_values`` across ``vtracks``, ``extract``, ``summary``,
   and ``variants`` — routes ``kind == "model"`` vtracks to ``pymisha_nn``.
2. ``_gpu.Resident.vtrack`` (pymisha >= 0.29) — routes ``kind == "model"``
   vtracks evaluated via ``gextract_torch`` or ``device="cuda"`` / ``device="cpu"``
   on ``gextract``, ``gscreen``, ``gsummary``, ``gquantiles``, ``gdist``, ``gcor``,
   ``glookup``, ``gpartition``, ``gtrack_create``, ``gextract_matrix``, and
   ``gextract_windows`` directly to ``pymisha_nn`` and returns device tensors.
3. ``variants._gvariants_reach``, ``variants._gvariants_bin_positions``, and
   ``variants._gextract_variants_impl`` (resolved at call time by BOTH
   ``pm.gextract_variants`` and an earlier ``from pymisha import gextract_variants``)
   — supplies sequence reach, filters default reach candidates to exact per-row
   model input windows before scoring, and forces exact window mode with uniform
   batch bucketing for both ``ref`` and ``alt`` evaluations.
4. Top-level query entry points (``gextract``, ``gextract_torch``, ``gextract_matrix``,
   ``gextract_windows``, ``gextract_to_npy``, ``gscreen``, ``gsummary``, ``gquantiles``,
   ``gdist``, ``gcor``, ``glookup``, ``gpartition``, ``gsample``, ``gtrack_create``,
   ``gintervals_summary``, ``gintervals_quantiles``, ``gbins_summary``, ``gbins_quantiles``)
   — scopes:
     - which sibling model vtracks are active (never computing unused heads),
     - automatic cache cleanup when the query exits (no lingering multi-GB arrays),
     - ref-counted, lock-protected ``CONFIG["multitasking"] = False`` ONLY while
       a CUDA model vtrack is active in the query (protecting mixed physical+model
       queries from C++ fork() after CUDA init, and restoring the user's setting
       when the last active CUDA query exits).
"""

from __future__ import annotations

import functools
import inspect
import sys
import threading
from typing import Any, Callable

import numpy as np
import pandas as pd

from .engine import _current_ctx, compute_model_vtrack, get_model_variant_reach, query_scope

_INSTALLED_ATTR = "_pymisha_nn_installed"

_MT_LOCK = threading.Lock()
_MT_ACTIVE_CUDA = 0
_MT_SAVED: bool | None = None


def _find_referenced_model_vtracks(expr_objs: list[Any]) -> set[str]:
    """Return the subset of registered ``kind='model'`` vtracks referenced in *expr_objs*."""
    from pymisha import _shared
    from pymisha.expr import _parse_expr_vars

    model_vts = {
        name
        for name, cfg in _shared._VTRACKS.items()
        if cfg.get("kind") == "model"
    }
    if not model_vts:
        return set()

    used: set[str] = set()
    for obj in expr_objs:
        if obj is None:
            continue
        if isinstance(obj, str):
            strs = [obj]
        elif isinstance(obj, dict):
            strs = [s for s in obj.values() if isinstance(s, str)]
        elif isinstance(obj, (list, tuple)):
            strs = [s for s in obj if isinstance(s, str)]
        else:
            continue
        for s in strs:
            try:
                _, _, vts, _ = _parse_expr_vars(s, set(), model_vts)
                used.update(vts)
            except Exception:
                # Fallback token check if expression contains unusual syntax
                for vt in model_vts:
                    if vt in s:
                        used.add(vt)
    return used


def _uses_cuda_model(vtrack_names: set[str]) -> bool:
    from pymisha import _shared

    for vt in vtrack_names:
        cfg = _shared._VTRACKS.get(vt)
        if cfg is None or cfg.get("kind") != "model":
            continue
        runner = cfg.get("runner")
        if runner is not None and getattr(runner, "device", None) is not None:
            if runner.device.type == "cuda":
                return True
    return False


def _enter_cuda_multitasking_guard(pm: Any) -> None:
    global _MT_ACTIVE_CUDA, _MT_SAVED
    with _MT_LOCK:
        if _MT_ACTIVE_CUDA == 0:
            _MT_SAVED = bool(pm.CONFIG.get("multitasking", True))
            if _MT_SAVED:
                pm.CONFIG["multitasking"] = False
        _MT_ACTIVE_CUDA += 1


def _exit_cuda_multitasking_guard(pm: Any) -> None:
    global _MT_ACTIVE_CUDA, _MT_SAVED
    with _MT_LOCK:
        _MT_ACTIVE_CUDA = max(0, _MT_ACTIVE_CUDA - 1)
        if _MT_ACTIVE_CUDA == 0 and _MT_SAVED is not None:
            pm.CONFIG["multitasking"] = _MT_SAVED
            _MT_SAVED = None


def _wrap_query_fn(
    pm: Any,
    orig_fn: Callable[..., Any],
    expr_extractor: Callable[[tuple[Any, ...], dict[str, Any]], list[Any]],
    *,
    force_window: bool = False,
    uniform_bucket: bool = False,
    track_variant_expr: bool = False,
) -> Callable[..., Any]:
    @functools.wraps(orig_fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        expr_objs = expr_extractor(args, kwargs)
        active = _find_referenced_model_vtracks(expr_objs)
        if not active:
            return orig_fn(*args, **kwargs)

        variant_expr: str | None = None
        if track_variant_expr:
            raw_expr = args[0] if args else kwargs.get("expr")
            if isinstance(raw_expr, str):
                variant_expr = raw_expr

        use_cuda = _uses_cuda_model(active)
        if use_cuda:
            _enter_cuda_multitasking_guard(pm)
        try:
            with query_scope(
                active_vtracks=active,
                force_window=force_window,
                uniform_bucket=uniform_bucket,
                variant_expr=variant_expr,
                clear_cache_on_exit=True,
            ):
                return orig_fn(*args, **kwargs)
        finally:
            if use_cuda:
                _exit_cuda_multitasking_guard(pm)

    return _wrapped


def _first_arg_or_expr(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Any]:
    if args:
        return [args[0]]
    return [kwargs.get("expr")]


def _all_pos_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Any]:
    return list(args)


def _even_pos_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Any]:
    return list(args[0::2])


def _gbins_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Any]:
    out = list(args[0::2])
    if "expr" in kwargs:
        out.append(kwargs["expr"])
    return out


def _windows_tracks_arg(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Any]:
    if len(args) > 1:
        return [args[1]]
    if "tracks" in kwargs:
        return [kwargs["tracks"]]
    return []


def _glookup_expr_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Any]:
    # glookup(lookup_table, expr1, breaks1, expr2, breaks2, ...)
    return list(args[1::2])


def _gtrack_create_expr_arg(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Any]:
    # gtrack_create(track, description, expr, ...)
    if len(args) > 2:
        return [args[2]]
    if "expr" in kwargs:
        return [kwargs["expr"]]
    return []


_HOOK_GLOBALS = globals()


def _patched_caller_namespace(depth: int = 1) -> dict[str, Any]:
    """Drop-in replacement for ``pymisha.expr._caller_namespace`` that skips
    any ``pymisha_nn.hook`` wrapper frames so user Python variables in
    expression strings resolve identically before and after ``install(pm)``,
    without ever leaking ``hook._wrapped`` locals (``args``, ``kwargs``, etc.).
    """
    frame = sys._getframe(depth + 1)
    f = None
    try:
        while frame is not None and frame.f_globals.get("__name__") == __name__:
            frame = frame.f_back
        if frame is None:
            return {}
        caller_globals = frame.f_globals
        ns = dict(caller_globals)
        f = frame
        chain = []
        while f is not None and f.f_globals is caller_globals:
            chain.append(f.f_locals)
            f = f.f_back
        for locals_dict in reversed(chain):
            ns.update(locals_dict)
        return ns
    finally:
        del frame
        del f


def install(pm: Any) -> Any:
    """Install pymisha_nn hooks into an imported ``pymisha`` module (idempotent)."""
    if getattr(pm, _INSTALLED_ATTR, False):
        return pm

    from pymisha import _shared, expr as pm_expr, extract, summary, vtracks

    if not hasattr(vtracks, "_compute_vtrack_values") or not hasattr(_shared, "_VTRACKS"):
        raise RuntimeError(
            "Incompatible pymisha version: missing required vtracks._compute_vtrack_values "
            "or _shared._VTRACKS hook points."
        )

    # Keep user Python variable resolution identical before and after install()
    # across all pymisha verbs (including queries with no model vtracks).
    # On pymisha >= 0.30, expr._is_pymisha_frame is used by BOTH _caller_namespace
    # and the C++ _scan_namespace bridge, preserving _hidden_globals and enclosing
    # scope semantics without replacing _caller_namespace.
    if hasattr(pm_expr, "_is_pymisha_frame"):
        orig_is_pm_frame = pm_expr._is_pymisha_frame

        def _patched_is_pymisha_frame(frame: Any) -> bool:
            if frame.f_globals is _HOOK_GLOBALS:
                return True
            return bool(orig_is_pm_frame(frame))

        pm_expr._is_pymisha_frame = _patched_is_pymisha_frame
        try:
            from pymisha import windows as pm_windows
        except ImportError:
            pm_windows = None
    elif hasattr(pm_expr, "_caller_namespace"):
        pm_expr._caller_namespace = _patched_caller_namespace
        if hasattr(extract, "_caller_namespace"):
            extract._caller_namespace = _patched_caller_namespace
        if hasattr(summary, "_caller_namespace"):
            summary._caller_namespace = _patched_caller_namespace
        try:
            from pymisha import windows as pm_windows
            if hasattr(pm_windows, "_caller_namespace"):
                pm_windows._caller_namespace = _patched_caller_namespace
        except ImportError:
            pm_windows = None
    else:
        try:
            from pymisha import windows as pm_windows
        except ImportError:
            pm_windows = None

    orig_compute = vtracks._compute_vtrack_values

    def _patched_compute_vtrack_values(
        vtrack_name: str,
        intervals: Any,
        subs: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> Any:
        cfg = _shared._VTRACKS.get(vtrack_name)
        if cfg is not None and cfg.get("kind") == "model":
            return compute_model_vtrack(pm, vtrack_name, cfg, intervals, subs=subs)
        if subs is None:
            return orig_compute(vtrack_name, intervals)
        return orig_compute(vtrack_name, intervals, subs=subs)

    vtracks._compute_vtrack_values = _patched_compute_vtrack_values
    extract._compute_vtrack_values = _patched_compute_vtrack_values
    summary._compute_vtrack_values = _patched_compute_vtrack_values

    # Hook pymisha._gpu (pymisha >= 0.29) so gextract_torch and all device=... verbs
    # natively evaluate kind == "model" virtual tracks and return device tensors.
    try:
        from pymisha import _gpu as pm_gpu
    except ImportError:
        pm_gpu = None

    if pm_gpu is not None:
        if hasattr(pm_gpu, "Resident") and hasattr(pm_gpu.Resident, "vtrack"):
            orig_gpu_vtrack = pm_gpu.Resident.vtrack

            def _patched_gpu_vtrack(self: Any, name: str, c: Any, s: Any, e: Any) -> Any:
                cfg = _shared._VTRACKS.get(name)
                if cfg is not None and cfg.get("kind") == "model":
                    if cfg.get("dim"):
                        return orig_gpu_vtrack(self, name, c, s, e)
                    if len(c) == 0:
                        return self.torch.empty(0, dtype=self.torch.float64, device=self.device)
                    chroms = np.asarray(self.names, dtype=object)[c.detach().cpu().numpy()]
                    intervals_df = pd.DataFrame(
                        {
                            "chrom": chroms,
                            "start": s.detach().cpu().numpy().astype(np.int64, copy=False),
                            "end": e.detach().cpu().numpy().astype(np.int64, copy=False),
                        }
                    )
                    vals = compute_model_vtrack(pm, name, cfg, intervals_df)
                    return self.torch.as_tensor(
                        np.asarray(vals, dtype=np.float64),
                        dtype=self.torch.float64,
                        device=self.device,
                    )
                return orig_gpu_vtrack(self, name, c, s, e)

            pm_gpu.Resident.vtrack = _patched_gpu_vtrack

        if hasattr(pm_gpu, "gextract_torch"):
            wrapped_gt = _wrap_query_fn(pm, pm_gpu.gextract_torch, _first_arg_or_expr)
            pm_gpu.gextract_torch = wrapped_gt
            if hasattr(pm, "gextract_torch"):
                pm.gextract_torch = wrapped_gt

    # Wrap top-level query entry points for active-head filtering, cache release,
    # and scoped CUDA-safe multitasking.
    extract_verbs = [
        ("gextract", _first_arg_or_expr),
        ("gextract_matrix", _first_arg_or_expr),
        ("gextract_to_npy", _first_arg_or_expr),
        ("gscreen", _first_arg_or_expr),
    ]
    for name, extractor in extract_verbs:
        if hasattr(extract, name):
            wrapped = _wrap_query_fn(pm, getattr(extract, name), extractor)
            setattr(extract, name, wrapped)
            if hasattr(pm, name):
                setattr(pm, name, wrapped)

    if pm_windows is not None and hasattr(pm_windows, "gextract_windows"):
        wrapped_gw = _wrap_query_fn(pm, pm_windows.gextract_windows, _windows_tracks_arg)
        pm_windows.gextract_windows = wrapped_gw
        if hasattr(pm, "gextract_windows"):
            pm.gextract_windows = wrapped_gw

    summary_verbs = [
        ("gsummary", _first_arg_or_expr),
        ("gquantiles", _first_arg_or_expr),
        ("gintervals_summary", _first_arg_or_expr),
        ("gintervals_quantiles", _first_arg_or_expr),
        ("gcor", _all_pos_args),
        ("gdist", _even_pos_args),
        ("gbins_summary", _gbins_args),
        ("gbins_quantiles", _gbins_args),
        ("gpartition", _first_arg_or_expr),
        ("gsample", _first_arg_or_expr),
    ]
    for name, extractor in summary_verbs:
        if hasattr(summary, name):
            wrapped = _wrap_query_fn(pm, getattr(summary, name), extractor)
            setattr(summary, name, wrapped)
            if hasattr(pm, name):
                setattr(pm, name, wrapped)

    try:
        from pymisha import lookup as pm_lookup
    except ImportError:
        pm_lookup = None

    if pm_lookup is not None and hasattr(pm_lookup, "glookup"):
        wrapped_lu = _wrap_query_fn(pm, pm_lookup.glookup, _glookup_expr_args)
        pm_lookup.glookup = wrapped_lu
        if hasattr(pm, "glookup"):
            pm.glookup = wrapped_lu

    try:
        from pymisha import tracks as pm_tracks
    except ImportError:
        pm_tracks = None

    if pm_tracks is not None and hasattr(pm_tracks, "gtrack_create"):
        wrapped_tc = _wrap_query_fn(pm, pm_tracks.gtrack_create, _gtrack_create_expr_arg)
        pm_tracks.gtrack_create = wrapped_tc
        if hasattr(pm, "gtrack_create"):
            pm.gtrack_create = wrapped_tc

    # Hook pymisha.variants if present (pymisha >= 0.20)
    try:
        from pymisha import variants as pm_variants
    except ImportError:
        pm_variants = None

    if pm_variants is not None:
        pm_variants._compute_vtrack_values = _patched_compute_vtrack_values
        if hasattr(pm_variants, "gextract"):
            pm_variants.gextract = extract.gextract
        orig_reach = pm_variants._gvariants_reach

        def _patched_gvariants_reach(expr: str) -> np.ndarray:
            used_vts = pm_variants._expr_vtracks(expr)
            model_vts = [
                vt
                for vt in used_vts
                if (_shared._VTRACKS.get(vt) or {}).get("kind") == "model"
            ]
            if not model_vts:
                return orig_reach(expr)

            other_seq_vts = {
                vt
                for vt in used_vts
                if vt not in model_vts
                and (_shared._VTRACKS.get(vt) or {}).get("src") is None
            }
            reaches: list[np.ndarray] = []
            for vt in model_vts:
                cfg = _shared._VTRACKS[vt]
                if cfg.get("input_type", "seq") != "seq":
                    continue
                lo, hi = get_model_variant_reach(cfg)
                reaches.append(np.array([[lo, hi]], dtype=np.int64))

            if other_seq_vts:
                other_arr = pm._pymisha.pm_gvariants_reach(
                    expr, extract._build_vtracks_dict(other_seq_vts)
                )
                if len(other_arr):
                    reaches.append(
                        np.asarray(other_arr, dtype=np.int64).reshape(-1, 2)
                    )

            if not reaches:
                raise ValueError(
                    f'Expression "{expr}" has no sequence virtual track, so no substitution can change it'
                )
            return np.vstack(reaches)

        pm_variants._gvariants_reach = _patched_gvariants_reach

        # Filter default-reach candidate (bin, pos) pairs down to each row's exact
        # model input span [mid - W//2, mid - W//2 + W) before saturation/scoring,
        # taking the union with any explicit variant_reach or non-model sequence vtracks.
        if hasattr(pm_variants, "_gvariants_bin_positions"):
            orig_bin_positions = pm_variants._gvariants_bin_positions

            def _patched_gvariants_bin_positions(
                bins: Any,
                reach: np.ndarray,
                with_ref: bool = True,
            ) -> Any:
                p = orig_bin_positions(bins, reach, with_ref=with_ref)
                if p is None or len(p) == 0:
                    return p
                ctx = _current_ctx()
                expr = ctx.variant_expr
                if not expr:
                    return p
                used_vts = pm_variants._expr_vtracks(expr)
                model_seq_vts = [
                    vt
                    for vt in used_vts
                    if (_shared._VTRACKS.get(vt) or {}).get("kind") == "model"
                    and (_shared._VTRACKS.get(vt) or {}).get("input_type", "seq") == "seq"
                ]
                if not model_seq_vts:
                    return p
                # Preserve explicit variant_reach semantics untouched when every
                # model sequence vtrack specifies variant_reach explicitly.
                if not any(_shared._VTRACKS[vt].get("variant_reach") is None for vt in model_seq_vts):
                    return p

                pb = p["bin"].to_numpy(dtype=np.int64)
                ppos = p["pos"].to_numpy(dtype=np.int64)
                b_starts = bins["start"].to_numpy(dtype=np.int64)
                b_ends = bins["end"].to_numpy(dtype=np.int64)
                keep = np.zeros(len(p), dtype=bool)

                for vt in model_seq_vts:
                    cfg = _shared._VTRACKS[vt]
                    sshift = int(cfg.get("sshift", 0))
                    eshift = int(cfg.get("eshift", 0))
                    s_eff = b_starts + sshift
                    e_eff = b_ends + eshift
                    valid_bin = e_eff > s_eff
                    if cfg.get("variant_reach") is None:
                        mid = (s_eff + e_eff) // 2
                        w = int(cfg["window"])
                        win_lo = mid - (w // 2)
                        win_hi = win_lo + w
                        keep |= valid_bin[pb] & (ppos >= win_lo[pb]) & (ppos < win_hi[pb])
                    else:
                        lo, hi = get_model_variant_reach(cfg)
                        keep |= valid_bin[pb] & (ppos >= (b_starts[pb] + lo)) & (ppos < (b_ends[pb] + hi))

                other_seq_vts = {
                    vt
                    for vt in used_vts
                    if vt not in model_seq_vts
                    and (_shared._VTRACKS.get(vt) or {}).get("kind") != "model"
                    and (_shared._VTRACKS.get(vt) or {}).get("src") is None
                }
                if other_seq_vts:
                    other_arr = pm._pymisha.pm_gvariants_reach(
                        expr, extract._build_vtracks_dict(other_seq_vts)
                    )
                    if len(other_arr):
                        for lo_o, hi_o in np.asarray(other_arr, dtype=np.int64).reshape(-1, 2):
                            keep |= (ppos >= (b_starts[pb] + int(lo_o))) & (ppos < (b_ends[pb] + int(hi_o)))

                return p.loc[keep].reset_index(drop=True)

            pm_variants._gvariants_bin_positions = _patched_gvariants_bin_positions

        # Wrap the internal _gextract_variants_impl when present (resolved dynamically
        # by BOTH pm.gextract_variants AND an earlier `from pymisha import gextract_variants`)
        # so import order can never bypass force_window / uniform_bucket / reach filtering!
        if (
            hasattr(pm_variants, "_gextract_variants_impl")
            and "expr" in inspect.signature(pm_variants._gextract_variants_impl).parameters
        ):
            pm_variants._gextract_variants_impl = _wrap_query_fn(
                pm,
                pm_variants._gextract_variants_impl,
                _first_arg_or_expr,
                force_window=True,
                uniform_bucket=True,
                track_variant_expr=True,
            )
        elif hasattr(pm_variants, "gextract_variants"):
            wrapped_gv = _wrap_query_fn(
                pm,
                pm_variants.gextract_variants,
                _first_arg_or_expr,
                force_window=True,
                uniform_bucket=True,
                track_variant_expr=True,
            )
            pm_variants.gextract_variants = wrapped_gv
            if hasattr(pm, "gextract_variants"):
                pm.gextract_variants = wrapped_gv

    # Attach public API helpers onto pm for ergonomic `pm.gvtrack_create_model(...)` usage
    from .adapters import (
        gvtrack_create_cherimoya,
        gvtrack_create_cuthead,
        gvtrack_create_model,
    )
    from .materialize import gtrack_create_from_model

    pm.gvtrack_create_model = gvtrack_create_model
    pm.gvtrack_create_cuthead = gvtrack_create_cuthead
    pm.gvtrack_create_cherimoya = gvtrack_create_cherimoya
    pm.gtrack_create_from_model = gtrack_create_from_model
    setattr(pm, _INSTALLED_ATTR, True)
    return pm
