"""Fast, pymisha-compliant sequence and multi-track window extractors.

Adheres strictly to pymisha conventions:
- Never re-sorts input intervals through pm.gintervals() (A9 / A14b / A14c).
- Handles soft-masked lowercase genome bases via case-insensitive LUT (A14d).
- Uses integer division // 2 for interval midpoints (A7).
- Zero-pads out-of-chromosome-bound overhangs rather than silently truncating.
- Deduplicates reference window fetches when scoring many variants per locus.
- Avoids rereading DB metadata files (e.g. ``chrom_sizes.txt``) on cache hits.
"""

from __future__ import annotations

import threading
from typing import Any, Sequence

import numpy as np
import pandas as pd

# Case-insensitive ASCII byte -> {0:A, 1:C, 2:G, 3:T, 4:other/N}
_BASE_LUT = np.full(256, 4, dtype=np.uint8)
_BASE_LUT[ord("A")] = 0
_BASE_LUT[ord("a")] = 0
_BASE_LUT[ord("C")] = 1
_BASE_LUT[ord("c")] = 1
_BASE_LUT[ord("G")] = 2
_BASE_LUT[ord("g")] = 2
_BASE_LUT[ord("T")] = 3
_BASE_LUT[ord("t")] = 3

# Base index (0..4) -> 4-channel one-hot row (index 4 -> all zeros)
_OHE_LUT = np.zeros((5, 4), dtype=np.float32)
_OHE_LUT[0, 0] = 1.0
_OHE_LUT[1, 1] = 1.0
_OHE_LUT[2, 2] = 1.0
_OHE_LUT[3, 3] = 1.0

_CHROM_SIZE_LOCK = threading.RLock()
_CHROM_SIZE_CACHE: tuple[str, dict[str, int]] | None = None


def _fast_groot_key(pm: Any) -> str:
    """Return active genome root key (including FASTA and DB generation counter)
    without triggering disk I/O when possible."""
    shared = getattr(pm, "_shared", None)
    if shared is None:
        try:
            from pymisha import _shared as shared  # type: ignore[assignment]
        except Exception:
            shared = None
    if shared is not None:
        groot = getattr(shared, "_GROOT", None)
        if groot is not None:
            fasta = getattr(shared, "_FASTA", None) or ""
            db_gen = getattr(shared, "_DB_GEN", 0)
            return f"{groot}|{fasta}|{db_gen}"
    info = pm.gdb_info()
    return str(info.get("path", "")) if isinstance(info, dict) else str(info)


def get_db_cache_key(pm: Any) -> tuple[str, str, tuple[str, ...]]:
    """Return an in-memory DB identity key ``(groot_key, uroot, datasets)`` for query caches."""
    shared = getattr(pm, "_shared", None)
    if shared is None:
        try:
            from pymisha import _shared as shared  # type: ignore[assignment]
        except Exception:
            shared = None
    if shared is not None and getattr(shared, "_GROOT", None) is not None:
        fasta = getattr(shared, "_FASTA", None) or ""
        db_gen = getattr(shared, "_DB_GEN", 0)
        groot = f"{shared._GROOT}|{fasta}|{db_gen}"
        uroot = str(getattr(shared, "_UROOT", "") or "")
        datasets = tuple(str(d) for d in (getattr(shared, "_GDATASETS", None) or ()))
        return (groot, uroot, datasets)
    return (_fast_groot_key(pm), "", ())


def get_chrom_sizes(pm: Any) -> dict[str, int]:
    """Return {chrom: length} for the active pymisha database, cached per groot
    without re-parsing ``chrom_sizes.txt`` on cache hits."""
    global _CHROM_SIZE_CACHE
    db_path = _fast_groot_key(pm)
    with _CHROM_SIZE_LOCK:
        if _CHROM_SIZE_CACHE is not None and _CHROM_SIZE_CACHE[0] == db_path:
            return _CHROM_SIZE_CACHE[1]
    all_iv = pm.gintervals_all()
    sizes = dict(
        zip(
            all_iv["chrom"].astype(str).tolist(),
            all_iv["end"].astype(np.int64).tolist(),
            strict=True,
        )
    )
    with _CHROM_SIZE_LOCK:
        _CHROM_SIZE_CACHE = (db_path, sizes)
    return sizes


def invalidate_chrom_size_cache() -> None:
    """Clear the cached chromosome size table (e.g. after switching genomes)."""
    global _CHROM_SIZE_CACHE
    with _CHROM_SIZE_LOCK:
        _CHROM_SIZE_CACHE = None


def encode_sequences_to_onehot(
    seqs: Sequence[str],
    window: int,
    left_pads: np.ndarray | None = None,
) -> np.ndarray:
    """Convert DNA strings into a (N, 4, window) float32 array (A, C, G, T; N=0).

    Handles lowercase soft-masked bases and arbitrary per-row left padding when
    a requested window extends past chromosome start or end.
    """
    n = len(seqs)
    out = np.zeros((n, 4, window), dtype=np.float32)
    if n == 0:
        return out

    # Fast batch path: all strings have exact length == window and no padding needed
    if left_pads is None and all(len(s) == window for s in seqs):
        buf = "".join(seqs).encode("ascii")
        codes = _BASE_LUT[np.frombuffer(buf, dtype=np.uint8)].reshape(n, window)
        # _OHE_LUT[codes] has shape (n, window, 4) -> transpose to (n, 4, window)
        out[:] = np.transpose(_OHE_LUT[codes], (0, 2, 1))
        return out

    for i, s in enumerate(seqs):
        if not s:
            continue
        lp = 0 if left_pads is None else int(left_pads[i])
        raw = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
        codes = _BASE_LUT[raw]
        end = min(lp + len(codes), window)
        if end > lp:
            out[i, :, lp:end] = _OHE_LUT[codes[: end - lp]].T
    return out


def extract_seq_windows_onehot(
    pm: Any,
    chroms: np.ndarray,
    win_starts: np.ndarray,
    window: int,
    *,
    subs: tuple[np.ndarray, np.ndarray] | None = None,
    use_gseq_onehot: bool = True,
    chrom_sizes: dict[str, int] | None = None,
) -> np.ndarray:
    """Extract (N, 4, window) float32 one-hot DNA windows from the active pymisha DB.

    Parameters
    ----------
    pm : module
        The imported ``pymisha`` module.
    chroms : ndarray of str, shape (N,)
        Chromosome names (in active DB canonical form).
    win_starts : ndarray of int64, shape (N,)
        0-based genomic start coordinate of each window (may be < 0 or extend past chrom end).
    window : int
        Exact width of each extracted window in base pairs.
    subs : (pos, base_code) optional
        Per-row single-base substitutions from ``gextract_variants``:
        ``pos`` is 0-based genomic coordinate, ``base_code`` in {0,1,2,3} or -1 (no sub).
    use_gseq_onehot : bool, default True
        Use ``pm.gseq_onehot`` C++ fast path when available and all windows are in-bounds.
    chrom_sizes : dict[str, int], optional
        Pre-fetched chromosome lengths (reused across super-batches when provided).

    Returns
    -------
    ndarray of float32, shape (N, 4, window)
    """
    n = len(chroms)
    if n == 0:
        return np.zeros((0, 4, window), dtype=np.float32)

    chroms_str = np.asarray(chroms, dtype=object)
    ws = np.asarray(win_starts, dtype=np.int64)
    we = ws + int(window)
    sizes = chrom_sizes if chrom_sizes is not None else get_chrom_sizes(pm)

    # Deduplicate identical (chrom, win_start) windows — huge speedup under
    # gextract_variants / ISM where hundreds of variants share the same locus.
    if subs is not None and n > 1:
        keys_df = pd.DataFrame({"c": chroms_str, "s": ws})
        uniq_codes, inv = pd.factorize(
            pd.MultiIndex.from_frame(keys_df), sort=False
        )
        n_uniq = len(inv)
        if n_uniq < n:
            first_idx = np.empty(n_uniq, dtype=np.int64)
            # Last occurrence doesn't matter since (chrom, ws) are identical
            first_idx[uniq_codes] = np.arange(n, dtype=np.int64)
            u_ohe = extract_seq_windows_onehot(
                pm,
                chroms_str[first_idx],
                ws[first_idx],
                window,
                subs=None,
                use_gseq_onehot=use_gseq_onehot,
                chrom_sizes=sizes,
            )
            ohe = u_ohe[uniq_codes].copy()
            _apply_subs_inplace(ohe, ws, window, subs)
            return ohe

    clens = np.fromiter(
        (sizes[str(c)] for c in chroms_str), dtype=np.int64, count=n
    )

    c_starts = np.maximum(ws, 0)
    c_ends = np.minimum(we, clens)
    valid = c_ends > c_starts
    all_in_bounds = bool(np.all((ws >= 0) & (we <= clens)))

    # Use C++ gseq_onehot fast path when available in newer pymisha (>=0.25)
    if (
        use_gseq_onehot
        and all_in_bounds
        and hasattr(pm, "gseq_onehot")
    ):
        req_df = pd.DataFrame(
            {"chrom": chroms_str, "start": ws, "end": we}
        )
        ohe = np.asarray(pm.gseq_onehot(req_df), dtype=np.float32)
    elif all_in_bounds:
        req_df = pd.DataFrame(
            {"chrom": chroms_str, "start": ws, "end": we}
        )
        seqs = pm.gseq_extract(req_df)
        ohe = encode_sequences_to_onehot(seqs, window, left_pads=None)
    else:
        ohe = np.zeros((n, 4, window), dtype=np.float32)
        v_idx = np.flatnonzero(valid)
        if len(v_idx) > 0:
            req_df = pd.DataFrame(
                {
                    "chrom": chroms_str[v_idx],
                    "start": c_starts[v_idx],
                    "end": c_ends[v_idx],
                }
            )
            seqs = pm.gseq_extract(req_df)
            left_pads = c_starts[v_idx] - ws[v_idx]
            ohe[v_idx] = encode_sequences_to_onehot(seqs, window, left_pads=left_pads)

    if subs is not None:
        _apply_subs_inplace(ohe, ws, window, subs)

    return ohe


def _apply_subs_inplace(
    ohe: np.ndarray,
    win_starts: np.ndarray,
    window: int,
    subs: tuple[np.ndarray, np.ndarray],
) -> None:
    """Apply per-row single-base substitutions (pos, base_code) in-place on (N, 4, L)."""
    pos = np.asarray(subs[0], dtype=np.int64)
    base = np.asarray(subs[1], dtype=np.int64)
    rel = pos - win_starts
    mask = (base >= 0) & (base < 4) & (rel >= 0) & (rel < window)
    rows = np.flatnonzero(mask)
    if len(rows) == 0:
        return
    r_rel = rel[rows]
    r_base = base[rows]
    ohe[rows, :, r_rel] = 0.0
    ohe[rows, r_base, r_rel] = 1.0


def extract_seq_tile_onehot(
    pm: Any,
    chrom: str,
    tile_start: int,
    tile_end: int,
    *,
    chrom_sizes: dict[str, int] | None = None,
) -> np.ndarray:
    """Extract one contiguous DNA tile [tile_start, tile_end) as (1, 4, L) float32.

    Zero-pads cleanly when tile_start < 0 or tile_end > chrom_len.
    """
    width = int(tile_end - tile_start)
    return extract_seq_windows_onehot(
        pm,
        np.array([chrom], dtype=object),
        np.array([tile_start], dtype=np.int64),
        width,
        subs=None,
        chrom_sizes=chrom_sizes,
    )


def extract_track_windows_tensor(
    pm: Any,
    tracks: Sequence[str],
    chroms: np.ndarray,
    win_starts: np.ndarray,
    window: int,
    *,
    binsize: int,
    fill_nan: float = 0.0,
    chrom_sizes: dict[str, int] | None = None,
) -> np.ndarray:
    """Extract multi-track input windows as (N, C, L_bins) float32 tensor.

    Supports both newer pymisha (`gextract_matrix`) and pymisha 0.14–0.20 via a
    single unified `pm.gextract(tracks, ...)` call (Rule 2: never loop gextract
    over tracks). Handles chromosome-boundary zero/fill_nan padding cleanly.
    """
    n = len(chroms)
    c = len(tracks)
    if window % binsize != 0:
        raise ValueError(
            f"Track-input window ({window}) must be divisible by binsize ({binsize})"
        )
    l_bins = window // binsize
    if n == 0:
        return np.zeros((0, c, l_bins), dtype=np.float32)

    chroms_str = np.asarray(chroms, dtype=object)
    ws = np.asarray(win_starts, dtype=np.int64)
    we = ws + int(window)
    sizes = chrom_sizes if chrom_sizes is not None else get_chrom_sizes(pm)
    clens = np.fromiter(
        (sizes[str(ch)] for ch in chroms_str), dtype=np.int64, count=n
    )
    all_in_bounds = bool(np.all((ws >= 0) & (we <= clens)))

    def _track_exprs(tlist: Sequence[str], fill: float) -> list[str]:
        if np.isnan(fill):
            return list(tlist)
        return [f"np.where(np.isnan({t}), {float(fill)!r}, {t})" for t in tlist]

    # Fast path when pymisha provides gextract_matrix
    if all_in_bounds and hasattr(pm, "gextract_matrix"):
        req_df = pd.DataFrame({"chrom": chroms_str, "start": ws, "end": we})
        exprs = _track_exprs(tracks, fill_nan)
        arr = pm.gextract_matrix(exprs, req_df, iterator=binsize)
        # gextract_matrix returns (N, L) for 1 track or (N, L, C) for >1 tracks
        if arr.ndim == 2:
            arr = arr[:, :, np.newaxis]
        return np.transpose(arr.astype(np.float32, copy=False), (0, 2, 1)).copy()

    # Universal path (pymisha 0.14–0.20+): build interval-relative bins explicitly
    # so bin offsets are anchored to each window's start (A13) and never misaligned.
    offsets = np.arange(l_bins, dtype=np.int64) * binsize
    bin_starts = ws[:, None] + offsets[None, :]  # (N, L_bins)
    bin_ends = bin_starts + binsize
    bin_chroms = np.repeat(chroms_str, l_bins)
    bin_clens = np.repeat(clens, l_bins)
    flat_s = bin_starts.ravel()
    flat_e = bin_ends.ravel()

    valid = (flat_s >= 0) & (flat_e <= bin_clens)
    out = np.full((n * l_bins, c), fill_nan, dtype=np.float32)
    v_idx = np.flatnonzero(valid)

    if len(v_idx) > 0:
        query_df = pd.DataFrame(
            {
                "chrom": bin_chroms[v_idx],
                "start": flat_s[v_idx],
                "end": flat_e[v_idx],
            }
        )
        exprs = _track_exprs(tracks, fill_nan)
        colnames = [f"c{i}" for i in range(c)]
        res = pm.gextract(
            exprs,
            intervals=query_df,
            iterator=query_df,
            colnames=colnames,
            progress=False,
        )
        if res is not None and len(res) > 0:
            # Recover input row order via intervalID (A14)
            res = res.sort_values("intervalID")
            row_ids = res["intervalID"].to_numpy(dtype=np.int64) - 1
            vals = res[colnames].to_numpy(dtype=np.float32, copy=False)
            out[v_idx[row_ids]] = vals

    # Reshape (N * L_bins, C) -> (N, L_bins, C) -> (N, C, L_bins)
    return np.transpose(out.reshape(n, l_bins, c), (0, 2, 1)).copy()
