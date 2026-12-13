"""Materialize one or more model virtual tracks onto disk as pymisha dense/sparse tracks.

Safe, atomic-overwrite design:
- Validates destination track names, database ownership, and attributes before
  starting GPU inference.
- Refuses cross-database overwrites (e.g. overwriting a track owned by the
  parent genome DB or a loaded dataset when ``userpath`` points to a separate
  project DB) so an overwrite can never delete or move a track out of its
  original database.
- Stages ALL outputs AND attributes under temporary names first — for BOTH
  streaming Parquet dense tracks and sparse/fallback tracks — before touching
  any existing destination track.
- Uses a single shared publish-and-rollback routine with a per-database lock,
  re-checking ``overwrite=False`` and DB ownership at publication time, and
  warning explicitly if any backup cannot be restored.
- Bounds peak memory on dense Parquet materialization by a per-shard row budget
  with bin-aligned splits rather than materializing an entire chromosome at once.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import sys
import tempfile
import uuid
import warnings
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

try:
    import fcntl
except ImportError:  # pragma: no cover (Windows)
    fcntl = None  # type: ignore[assignment]

_TRACK_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*$")


def _validate_out_track_name(name: Any) -> str:
    if not isinstance(name, str) or not name or not _TRACK_NAME_RE.match(name):
        raise ValueError(
            f"Invalid output track name {name!r}: must start with a letter and "
            "contain dot-separated segments of letters, digits, and underscores."
        )
    return name


def _validate_attrs(attrs: Mapping[str, Any] | None) -> dict[str, str]:
    if attrs is None:
        return {}
    if not isinstance(attrs, Mapping):
        raise TypeError(f"attrs must be a mapping of str -> str, got {type(attrs).__name__}")
    out: dict[str, str] = {}
    for k, v in attrs.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"attrs keys must be non-empty strings, got {k!r}")
        if "\x00" in k:
            raise ValueError(f"attrs key must not contain NUL bytes: {k!r}")
        sval = "" if v is None else str(v)
        if "\x00" in sval:
            raise ValueError(f"attrs value for {k!r} must not contain NUL bytes")
        out[k] = sval
    return out


def _ensure_parent_track_dirs(pm: Any, track_name: str) -> None:
    if "." in track_name:
        parent = track_name.rsplit(".", 1)[0]
        if hasattr(pm, "gtrack_create_dirs"):
            pm.gtrack_create_dirs(parent)


def _has_gtrack_writer(pm: Any) -> bool:
    return hasattr(pm, "gtrack_writer")


def _has_parquet_streaming(pm: Any) -> bool:
    if not (hasattr(pm, "gtrack_import_parquet") and hasattr(pm, "gtrack_mv")):
        return False
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def _build_writer_attrs(
    out_names: Sequence[str], per_track_attrs: Sequence[dict[str, str]]
) -> dict[str, dict[str, str]]:
    """Invert per-track attribute dicts into ``gtrack_writer``'s ``{attr: {track: val}}`` form."""
    by_attr: dict[str, dict[str, str]] = {}
    for out_name, track_attrs in zip(out_names, per_track_attrs, strict=True):
        for k, v in track_attrs.items():
            if v:
                by_attr.setdefault(k, {})[out_name] = v
    return by_attr


def _canonical_chrom_scopes(
    pm: Any, scope: pd.DataFrame, binsize: int
) -> tuple[list[tuple[str, pd.DataFrame]], int]:
    """Return ``[(chrom, canon_df), ...]`` (one entry per canonical chrom) and max bins/chrom."""
    if len(scope) == 0:
        return [], 0
    canon = scope[["chrom", "start", "end"]].reset_index(drop=True)
    if hasattr(pm, "gintervals_canonic"):
        canon_res = pm.gintervals_canonic(canon)
        if canon_res is None or len(canon_res) == 0:
            return [], 0
        canon = canon_res[["chrom", "start", "end"]].reset_index(drop=True)
    groups: list[tuple[str, pd.DataFrame]] = []
    max_chrom_bins = 0
    for chrom, sub in canon.groupby("chrom", sort=False):
        sub_df = sub[["chrom", "start", "end"]].reset_index(drop=True)
        s = sub_df["start"].to_numpy(dtype=np.int64)
        e = sub_df["end"].to_numpy(dtype=np.int64)
        valid = e > s
        if not np.any(valid):
            continue
        n_bins = int(np.sum((e[valid] + binsize - 1) // binsize - s[valid] // binsize))
        max_chrom_bins = max(max_chrom_bins, n_bins)
        groups.append((str(chrom), sub_df))
    return groups, max_chrom_bins


def _resolve_target_root(pm: Any) -> str:
    """Return the normalized filesystem root where newly created tracks are written."""
    try:
        from pymisha import tracks as pm_tracks

        if hasattr(pm_tracks, "_target_root"):
            root = pm_tracks._target_root()
            if root:
                return os.path.realpath(str(root))
    except Exception:
        pass
    try:
        from pymisha import _shared

        uroot = getattr(_shared, "_UROOT", None)
        groot = getattr(_shared, "_GROOT", None)
        if uroot:
            return os.path.realpath(str(uroot))
        if groot:
            return os.path.realpath(str(groot))
    except Exception:
        pass
    info = pm.gdb_info()
    path = info.get("path", "") if isinstance(info, dict) else str(info)
    return os.path.realpath(str(path)) if path else ""


def _resolve_track_owner(pm: Any, track_name: str, fallback_root: str) -> str:
    """Return the normalized DB root that currently owns *track_name*."""
    if hasattr(pm, "gtrack_dataset"):
        owner = pm.gtrack_dataset(track_name)
        if owner:
            return os.path.realpath(str(owner))
    return fallback_root


def _check_destinations(
    pm: Any,
    out_names: Sequence[str],
    *,
    overwrite: bool,
    target_root: str,
    phase: str,
) -> None:
    """Verify destination names do not clash with intervals, forbidden overwrites, or other DBs."""
    for out_name in out_names:
        if hasattr(pm, "gintervals_exists") and pm.gintervals_exists(out_name):
            raise ValueError(
                f"Cannot write track '{out_name}': an intervals set with the same name already exists."
            )
        if pm.gtrack_exists(out_name):
            owner_root = _resolve_track_owner(pm, out_name, target_root)
            if target_root and owner_root and owner_root != target_root:
                raise ValueError(
                    f"Refusing to overwrite track '{out_name}' owned by database '{owner_root}' "
                    f"while target writable database is '{target_root}' (would remove or move "
                    f"the track out of its original database). Choose a different track name "
                    f"or initialize '{owner_root}' directly."
                )
            if not overwrite:
                if phase == "publish":
                    raise FileExistsError(
                        f"Track '{out_name}' appeared while materializing; refusing to replace "
                        "because overwrite=False."
                    )
                raise ValueError(
                    f"Track '{out_name}' already exists; pass overwrite=True to replace it."
                )


@contextlib.contextmanager
def _db_publish_lock(target_root: str) -> Iterator[None]:
    """Serialize track publication for *target_root* without placing files inside the DB."""
    if fcntl is None or not target_root:
        yield
        return
    digest = hashlib.blake2b(target_root.encode("utf-8"), digest_size=12).hexdigest()
    lock_path = os.path.join(tempfile.gettempdir(), f"pymisha_nn_publish_{digest}.lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _build_provenance_attrs(
    pm: Any,
    vt_name: str,
    user_attrs: dict[str, str],
    *,
    target_root: str,
) -> dict[str, str]:
    """Assemble per-track provenance metadata (user_attrs take precedence)."""
    prov: dict[str, str] = {"pymisha_nn.vtrack": str(vt_name)}
    try:
        from pymisha import _shared

        groot = getattr(_shared, "_GROOT", None)
        if groot:
            prov["pymisha_nn.db"] = str(groot)
        elif target_root:
            prov["pymisha_nn.db"] = target_root

        cfg = _shared._VTRACKS.get(vt_name)
        if cfg is not None and cfg.get("kind") == "model":
            prov["pymisha_nn.head"] = str(cfg.get("head", ""))
            red = cfg.get("reduce", "mean")
            prov["pymisha_nn.reduce"] = red if isinstance(red, str) else getattr(red, "__name__", "callable")
            prov["pymisha_nn.reduce_scope"] = str(cfg.get("reduce_scope", "interval"))
            prov["pymisha_nn.tiled"] = str(cfg.get("tiled", "auto"))
            if cfg.get("stitch_stride") is not None:
                prov["pymisha_nn.stitch_stride"] = str(cfg["stitch_stride"])
                prov["pymisha_nn.stitch_blend"] = str(cfg.get("stitch_blend", "auto"))
            runner = cfg.get("runner")
            if runner is not None:
                prov["pymisha_nn.runner"] = type(runner).__name__
                ckpt = getattr(runner, "checkpoint_path", None)
                if ckpt:
                    prov["pymisha_nn.checkpoint"] = str(ckpt)
    except Exception:
        pass
    merged = {k: v for k, v in prov.items() if v}
    merged.update(user_attrs)
    return merged


def _cleanup_tracks(pm: Any, names: Sequence[str]) -> list[str]:
    failed: list[str] = []
    for name in names:
        try:
            if pm.gtrack_exists(name):
                pm.gtrack_rm(name, force=True)
        except Exception:
            failed.append(name)
    return failed


def _publish_staged_tracks(
    pm: Any,
    tmp_tracks: Sequence[str],
    out_names: Sequence[str],
    per_track_attrs: Sequence[dict[str, str]],
    *,
    overwrite: bool,
    target_root: str,
) -> None:
    """Attach attributes on staged tracks, then atomically swap into *out_names* with rollback."""
    # Stage and validate all attributes on temporary tracks BEFORE touching any destination.
    for tmp_name, track_attrs in zip(tmp_tracks, per_track_attrs, strict=True):
        for k, v in track_attrs.items():
            if v:
                pm.gtrack_attr_set(tmp_name, k, v)

    with _db_publish_lock(target_root):
        _check_destinations(
            pm, out_names, overwrite=overwrite, target_root=target_root, phase="publish"
        )

        bak_token = f"pmnn_bak_{os.getpid()}_{uuid.uuid4().hex[:8]}_"
        backups: list[tuple[str, str]] = []  # (backup_name, orig_out_name)
        moved: list[str] = []
        try:
            for i, (tmp_name, out_name) in enumerate(zip(tmp_tracks, out_names, strict=True)):
                if pm.gtrack_exists(out_name):
                    owner_root = _resolve_track_owner(pm, out_name, target_root)
                    if target_root and owner_root and owner_root != target_root:
                        raise ValueError(
                            f"Refusing to overwrite track '{out_name}' owned by '{owner_root}' "
                            f"from target database '{target_root}'."
                        )
                    if not overwrite:
                        raise FileExistsError(
                            f"Track '{out_name}' already exists; refusing to replace with overwrite=False."
                        )
                    bak_name = f"{bak_token}{i}"
                    pm.gtrack_mv(out_name, bak_name)
                    backups.append((bak_name, out_name))
                _ensure_parent_track_dirs(pm, out_name)
                pm.gtrack_mv(tmp_name, out_name)
                moved.append(out_name)
        except BaseException:
            # Roll back already-moved tracks and restore every backup.
            for out_name in reversed(moved):
                try:
                    if pm.gtrack_exists(out_name):
                        pm.gtrack_rm(out_name, force=True)
                except Exception as rm_exc:
                    warnings.warn(
                        f"gtrack_create_from_model rollback could not remove newly placed "
                        f"track '{out_name}': {rm_exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            unrestored: list[tuple[str, str, Exception]] = []
            for bak_name, orig_name in reversed(backups):
                try:
                    if pm.gtrack_exists(bak_name):
                        pm.gtrack_mv(bak_name, orig_name)
                except Exception as mv_exc:
                    unrestored.append((bak_name, orig_name, mv_exc))
            if unrestored:
                details = "; ".join(
                    f"'{orig}' left at backup '{bak}' ({exc})" for bak, orig, exc in unrestored
                )
                warnings.warn(
                    f"gtrack_create_from_model rollback could not restore backup track(s): {details}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            raise
        else:
            leftover_baks = _cleanup_tracks(pm, [bak for bak, _ in backups])
            if leftover_baks:
                warnings.warn(
                    f"gtrack_create_from_model succeeded but could not remove temporary "
                    f"backup track(s): {leftover_baks}",
                    RuntimeWarning,
                    stacklevel=2,
                )


def _iter_aligned_dense_chunks(
    pm: Any,
    sub_iv: pd.DataFrame,
    binsize: int,
    max_bins_per_chunk: int,
) -> Iterator[pd.DataFrame]:
    """Yield sorted, bin-disjoint chromosome sub-frames capped by *max_bins_per_chunk*."""
    canon = sub_iv[["chrom", "start", "end"]].reset_index(drop=True)
    if len(canon) > 1 and hasattr(pm, "gintervals_canonic"):
        canon = pm.gintervals_canonic(canon)[["chrom", "start", "end"]].reset_index(drop=True)
    if len(canon) == 0:
        return

    chrom = str(canon["chrom"].iloc[0])
    starts = canon["start"].to_numpy(dtype=np.int64)
    ends = canon["end"].to_numpy(dtype=np.int64)
    max_bins = max(1, int(max_bins_per_chunk))

    cur_s: list[int] = []
    cur_e: list[int] = []
    cur_bins = 0
    prev_end_bin = -1

    def _flush() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "chrom": [chrom] * len(cur_s),
                "start": np.asarray(cur_s, dtype=np.int64),
                "end": np.asarray(cur_e, dtype=np.int64),
            }
        )

    for s_raw, e_raw in zip(starts.tolist(), ends.tolist(), strict=True):
        if e_raw <= s_raw:
            continue
        s = int(s_raw)
        e = int(e_raw)
        while s < e:
            start_bin = s // binsize
            end_bin = (e + binsize - 1) // binsize
            row_bins = end_bin - start_bin

            # Flush before adding if we would exceed budget AND the new piece starts
            # strictly past the last bin covered by the current chunk (never splitting
            # a single binsize bin across two Parquet shards).
            if cur_s and (cur_bins + row_bins > max_bins) and start_bin >= prev_end_bin:
                yield _flush()
                cur_s.clear()
                cur_e.clear()
                cur_bins = 0
                prev_end_bin = -1

            if row_bins > max_bins:
                # Split on an exact multiple of binsize so shards are strictly bin-disjoint.
                cut = (start_bin + max_bins) * binsize
                seg_end = min(e, cut)
                cur_s.append(s)
                cur_e.append(seg_end)
                cur_bins += (seg_end + binsize - 1) // binsize - start_bin
                prev_end_bin = (seg_end + binsize - 1) // binsize
                yield _flush()
                cur_s.clear()
                cur_e.clear()
                cur_bins = 0
                prev_end_bin = -1
                s = seg_end
            else:
                cur_s.append(s)
                cur_e.append(e)
                cur_bins += row_bins
                prev_end_bin = max(prev_end_bin, end_bin)
                s = e

    if cur_s:
        yield _flush()


def gtrack_create_from_model(
    tracks: str | Mapping[str, str],
    vtracks: str | Sequence[str] | None = None,
    *,
    description: str = "CNN model prediction track",
    intervals: pd.DataFrame | str | None = None,
    binsize: int = 20,
    sparse: bool = False,
    defval: float = float("nan"),
    overwrite: bool = False,
    attrs: dict[str, str] | None = None,
    max_rows_per_shard: int = 2_000_000,
) -> list[str]:
    """Evaluate model vtrack(s) and materialize them into the active pymisha DB.

    Parameters
    ----------
    tracks : str or dict[str, str]
        Either a single output track name (paired with ``vtracks="vt_name"``), OR
        a mapping ``{out_track_name: vtrack_name}`` to materialize multiple heads
        in ONE shared GPU forward pass.
    vtracks : str or sequence of str, optional
        Required when *tracks* is a single string.
    description : str
        Track description saved into track metadata.
    intervals : DataFrame or str, optional
        Genomic scope to score (defaults to ``pm.gintervals_all()``).
    binsize : int, default 20
        Bin size in bp for dense tracks (ignored when ``sparse=True``).
    sparse : bool, default False
        If True, write sparse tracks at the exact ``intervals`` rows via
        ``gtrack_create_sparse``; otherwise write dense fixed-bin tracks.
    defval : float, default nan
        Fill value for uncovered bins in dense tracks (use NaN for continuous signals).
    overwrite : bool, default False
        If True, safely replace existing destination track(s) ONLY AFTER all
        GPU inference, staging, and attribute writes succeed (existing tracks
        remain intact if anything fails, and cross-database overwrites are refused).
    attrs : dict[str, str], optional
        Provenance attributes written via ``pm.gtrack_attr_set`` (merged with
        automatic ``pymisha_nn.*`` provenance attributes).
    max_rows_per_shard : int, default 2_000_000
        Maximum output values (rows × heads) buffered in memory per dense
        Parquet shard (chromosomes wider than this are split at bin-aligned
        boundaries).
    """
    import pymisha as pm

    if isinstance(tracks, str):
        if not isinstance(vtracks, str) or not vtracks:
            raise ValueError(
                "When 'tracks' is a single track name, 'vtracks' must be a non-empty vtrack name"
            )
        mapping: dict[str, str] = {tracks: vtracks}
    elif isinstance(tracks, Mapping):
        mapping = dict(tracks)
    else:
        raise TypeError("tracks must be a str or Mapping[out_track_name, vtrack_name]")

    if not mapping:
        raise ValueError("tracks mapping must be non-empty")

    for out_name, vt_name in mapping.items():
        _validate_out_track_name(out_name)
        if not isinstance(vt_name, str) or not vt_name:
            raise ValueError(f"vtrack name for destination '{out_name}' must be a non-empty string")

    if not sparse:
        if isinstance(binsize, (bool, np.bool_)) or not isinstance(binsize, (int, np.integer)) or int(binsize) <= 0:
            raise ValueError(f"binsize must be a positive integer, got {binsize!r}")
        binsize_i = int(binsize)
    else:
        binsize_i = int(binsize)

    if isinstance(max_rows_per_shard, (bool, np.bool_)) or int(max_rows_per_shard) <= 0:
        raise ValueError(f"max_rows_per_shard must be a positive integer, got {max_rows_per_shard!r}")

    if isinstance(defval, (bool, np.bool_)) or not isinstance(defval, (int, float, np.number)):
        raise ValueError(f"defval must be a float, got {defval!r}")
    defval_f = float(defval)
    if math.isinf(defval_f):
        raise ValueError(f"defval cannot be infinite, got {defval!r}")

    user_attrs = _validate_attrs(attrs)
    out_names = list(mapping.keys())
    vt_list = list(mapping.values())
    colnames = [f"c{i}" for i in range(len(vt_list))]

    target_root = _resolve_target_root(pm)
    _check_destinations(
        pm, out_names, overwrite=overwrite, target_root=target_root, phase="preflight"
    )

    per_track_attrs = [
        _build_provenance_attrs(pm, vt_name, user_attrs, target_root=target_root)
        for vt_name in vt_list
    ]

    scope = pm.gintervals_all() if intervals is None else intervals
    if isinstance(scope, str):
        scope = pm.gintervals_load(scope)

    pm_max = int(pm.CONFIG.get("max_data_size", 10_000_000) or 10_000_000)

    # Path 0: Native per-chromosome atomic gtrack_writer (pymisha >= 0.28, zero Parquet/pyarrow)
    # Used when defval is NaN (gtrack_writer fills unwritten bins with NaN) and each
    # chromosome fits comfortably within both max_rows_per_shard and CONFIG['max_data_size'].
    if not sparse and math.isnan(defval_f) and _has_gtrack_writer(pm):
        chrom_scopes, max_chrom_bins = _canonical_chrom_scopes(pm, scope, binsize_i)
        max_bins_per_call = max(
            1,
            min(
                int(max_rows_per_shard) // max(len(vt_list), 1),
                max(1, pm_max // max(len(vt_list) + 4, 5)),
            ),
        )
        if not chrom_scopes:
            raise RuntimeError("No intervals were produced while materializing model track(s)")
        if max_chrom_bins <= max_bins_per_call:
            writer_attrs = _build_writer_attrs(out_names, per_track_attrs)
            cm = pm.gtrack_writer(
                out_names,
                binsize=binsize_i,
                description=description,
                overwrite=overwrite,
                attrs=writer_attrs,
            )
            writer = cm.__enter__()
            exited = False
            try:
                n_written = 0
                for chrom, canon_iv in chrom_scopes:
                    res = pm.gextract(
                        vt_list,
                        intervals=canon_iv,
                        iterator=binsize_i,
                        colnames=colnames,
                        progress=False,
                    )
                    if res is not None and len(res) > 0:
                        vals = np.column_stack(
                            [res[col].to_numpy(dtype=np.float32, copy=False) for col in colnames]
                        )
                        writer.write(
                            chrom,
                            res["start"].to_numpy(dtype=np.int64, copy=False),
                            res["end"].to_numpy(dtype=np.int64, copy=False),
                            vals,
                        )
                        n_written += len(res)
                if n_written == 0:
                    raise RuntimeError(
                        "No intervals were produced while materializing model track(s)"
                    )
                with _db_publish_lock(target_root):
                    _check_destinations(
                        pm,
                        out_names,
                        overwrite=overwrite,
                        target_root=target_root,
                        phase="publish",
                    )
                    exited = True
                    cm.__exit__(None, None, None)
            except BaseException:
                if not exited:
                    cm.__exit__(*sys.exc_info())
                raise
            return out_names

    token = f"pmnn_tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}_"
    tmp_tracks = [f"{token}{col}" for col in colnames]

    # Path A: Row-budgeted streaming Parquet import for dense tracks (pymisha >= 0.25 + pyarrow)
    if not sparse and _has_parquet_streaming(pm):
        # Respect both max_rows_per_shard and pymisha's max_data_size cap per gextract call.
        max_bins_per_chunk = max(
            1,
            min(
                int(max_rows_per_shard) // max(len(vt_list), 1),
                max(1, pm_max // max(len(vt_list) + 4, 5)),
            ),
        )
        try:
            with tempfile.TemporaryDirectory(prefix="pymisha_nn_mat_") as tmpdir:
                shard_idx = 0
                for _chrom, sub_iv in scope.groupby("chrom", sort=False):
                    for chunk_iv in _iter_aligned_dense_chunks(pm, sub_iv, binsize_i, max_bins_per_chunk):
                        res = pm.gextract(
                            vt_list,
                            intervals=chunk_iv,
                            iterator=binsize_i,
                            colnames=colnames,
                            progress=False,
                        )
                        if res is not None and len(res) > 0:
                            shard = os.path.join(tmpdir, f"shard_{shard_idx:06d}.parquet")
                            res[["chrom", "start", "end", *colnames]].to_parquet(
                                shard, index=False, compression="snappy"
                            )
                            shard_idx += 1

                if shard_idx == 0:
                    raise RuntimeError("No intervals were produced while materializing model track(s)")

                # Import all columns atomically to temporary names first.
                pm.gtrack_import_parquet(
                    description=description,
                    path=os.path.join(tmpdir, "shard_*.parquet"),
                    binsize=binsize_i,
                    track_prefix=token,
                    columns=colnames,
                    defval=defval_f,
                )

            _publish_staged_tracks(
                pm,
                tmp_tracks,
                out_names,
                per_track_attrs,
                overwrite=overwrite,
                target_root=target_root,
            )
            return out_names
        except BaseException:
            _cleanup_tracks(pm, tmp_tracks)
            raise

    # Path B: Sparse tracks or fallback when Parquet streaming is unavailable.
    # Compute ALL chromosomes and stage ALL outputs under temporary names before
    # replacing any existing destination track.
    per_chrom_dfs: list[pd.DataFrame] = []
    for _chrom, sub_iv in scope.groupby("chrom", sort=False):
        sub_iv = sub_iv[["chrom", "start", "end"]].reset_index(drop=True)
        sub_it = sub_iv if sparse else binsize_i
        res = pm.gextract(
            vt_list,
            intervals=sub_iv,
            iterator=sub_it,
            colnames=colnames,
            progress=False,
        )
        if res is not None and len(res) > 0:
            per_chrom_dfs.append(res[["chrom", "start", "end", *colnames]])

    if not per_chrom_dfs:
        raise RuntimeError("No intervals were produced while materializing model track(s)")

    full_df = pd.concat(per_chrom_dfs, ignore_index=True)
    iv_cols = full_df[["chrom", "start", "end"]]

    try:
        for tmp_name, col in zip(tmp_tracks, colnames, strict=True):
            vals = full_df[col].to_numpy(dtype=np.float64, copy=False)
            if sparse:
                pm.gtrack_create_sparse(
                    tmp_name,
                    description=description,
                    intervals=iv_cols,
                    values=vals,
                )
            else:
                pm.gtrack_create_dense(
                    tmp_name,
                    description=description,
                    intervals=iv_cols,
                    values=vals,
                    binsize=binsize_i,
                    defval=defval_f,
                    func="weighted.mean",
                )

        if hasattr(pm, "gtrack_mv"):
            _publish_staged_tracks(
                pm,
                tmp_tracks,
                out_names,
                per_track_attrs,
                overwrite=overwrite,
                target_root=target_root,
            )
            return out_names

        # Fallback only if an ancient pymisha lacks gtrack_mv (should not occur on >=0.14).
        raise RuntimeError("pymisha.gtrack_mv is required for safe atomic track publication")
    except BaseException:
        _cleanup_tracks(pm, tmp_tracks)
        raise
