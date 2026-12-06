"""Materialize one or more model virtual tracks onto disk as pymisha dense/sparse tracks.

Safe, atomic-overwrite design:
- Never removes existing destination tracks before GPU inference finishes.
- For dense tracks (``sparse=False``) when ``pm.gtrack_import_parquet`` + ``pyarrow``
  are available, streams each chromosome to a temporary Parquet shard (true
  O(1-chromosome) peak RAM), imports all tracks atomically to temporary names,
  and swaps them into place with ``gtrack_mv``.
- For sparse tracks (or older pymisha without ``gtrack_import_parquet``), computes
  all intervals first and only replaces existing tracks after computation succeeds.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def _ensure_parent_track_dirs(pm: object, track_name: str) -> None:
    if "." in track_name:
        parent = track_name.rsplit(".", 1)[0]
        if hasattr(pm, "gtrack_create_dirs"):
            pm.gtrack_create_dirs(parent)


def _has_parquet_streaming(pm: object) -> bool:
    if not (hasattr(pm, "gtrack_import_parquet") and hasattr(pm, "gtrack_mv")):
        return False
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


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
        GPU inference succeeds (existing tracks remain intact if anything fails).
    attrs : dict[str, str], optional
        Provenance attributes written via ``pm.gtrack_attr_set``.
    """
    import pymisha as pm

    if isinstance(tracks, str):
        if not isinstance(vtracks, str):
            raise ValueError("When 'tracks' is a single track name, 'vtracks' must be a single vtrack name")
        mapping: dict[str, str] = {tracks: vtracks}
    elif isinstance(tracks, Mapping):
        mapping = dict(tracks)
    else:
        raise TypeError("tracks must be a str or Mapping[out_track_name, vtrack_name]")

    if not mapping:
        raise ValueError("tracks mapping must be non-empty")

    for out_name in mapping:
        if pm.gtrack_exists(out_name) and not overwrite:
            raise ValueError(
                f"Track '{out_name}' already exists; pass overwrite=True to replace it."
            )

    scope = pm.gintervals_all() if intervals is None else intervals
    if isinstance(scope, str):
        scope = pm.gintervals_load(scope)

    vt_list = list(mapping.values())
    out_names = list(mapping.keys())
    colnames = [f"c{i}" for i in range(len(vt_list))]

    # Path A: True O(1-chrom) streaming Parquet import for dense tracks (pymisha >= 0.25 + pyarrow)
    if not sparse and _has_parquet_streaming(pm):
        token = f"pmnn_tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}_"
        tmp_tracks = [f"{token}{col}" for col in colnames]
        try:
            with tempfile.TemporaryDirectory(prefix="pymisha_nn_mat_") as tmpdir:
                n_shards = 0
                for idx, (chrom, sub_iv) in enumerate(scope.groupby("chrom", sort=False)):
                    sub_iv = sub_iv[["chrom", "start", "end"]].reset_index(drop=True)
                    res = pm.gextract(
                        vt_list,
                        intervals=sub_iv,
                        iterator=int(binsize),
                        colnames=colnames,
                        progress=False,
                    )
                    if res is not None and len(res) > 0:
                        shard = os.path.join(tmpdir, f"shard_{idx:05d}.parquet")
                        res[["chrom", "start", "end", *colnames]].to_parquet(
                            shard, index=False, compression="snappy"
                        )
                        n_shards += 1

                if n_shards == 0:
                    raise RuntimeError("No intervals were produced while materializing model track(s)")

                # Import all columns atomically to temporary names first
                pm.gtrack_import_parquet(
                    description=description,
                    path=os.path.join(tmpdir, "shard_*.parquet"),
                    binsize=int(binsize),
                    track_prefix=token,
                    columns=colnames,
                    defval=float(defval),
                )

            # All data safely materialized in tmp_tracks; swap into destination names
            # using rollback-safe backups so a failure mid-swap restores all originals.
            bak_token = f"pmnn_bak_{os.getpid()}_{uuid.uuid4().hex[:8]}_"
            backups: list[tuple[str, str]] = []  # (backup_name, orig_out_name)
            moved: list[str] = []
            try:
                for i, (tmp_name, out_name) in enumerate(zip(tmp_tracks, out_names, strict=True)):
                    _ensure_parent_track_dirs(pm, out_name)
                    if pm.gtrack_exists(out_name):
                        bak_name = f"{bak_token}{i}"
                        pm.gtrack_mv(out_name, bak_name)
                        backups.append((bak_name, out_name))
                    pm.gtrack_mv(tmp_name, out_name)
                    moved.append(out_name)
                    if attrs:
                        for k, v in attrs.items():
                            pm.gtrack_attr_set(out_name, str(k), str(v))
            except Exception:
                # Roll back already-moved tracks and restore backups
                for out_name in moved:
                    if pm.gtrack_exists(out_name):
                        try:
                            pm.gtrack_rm(out_name, force=True)
                        except Exception:
                            pass
                for bak_name, orig_name in backups:
                    if pm.gtrack_exists(bak_name):
                        try:
                            pm.gtrack_mv(bak_name, orig_name)
                        except Exception:
                            pass
                raise
            else:
                for bak_name, _ in backups:
                    if pm.gtrack_exists(bak_name):
                        try:
                            pm.gtrack_rm(bak_name, force=True)
                        except Exception:
                            pass
            return out_names
        except Exception:
            # Clean up any leftover temp tracks without touching existing user tracks
            for tmp_name in tmp_tracks:
                if pm.gtrack_exists(tmp_name):
                    try:
                        pm.gtrack_rm(tmp_name, force=True)
                    except Exception:
                        pass
            raise

    # Path B: Sparse tracks or fallback when Parquet streaming is unavailable.
    # Compute ALL chromosomes first so existing tracks are never deleted before compute succeeds.
    per_chrom_dfs: list[pd.DataFrame] = []
    for _chrom, sub_iv in scope.groupby("chrom", sort=False):
        sub_iv = sub_iv[["chrom", "start", "end"]].reset_index(drop=True)
        sub_it = sub_iv if sparse else int(binsize)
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

    for out_name, col in zip(out_names, colnames, strict=True):
        vals = full_df[col].to_numpy(dtype=np.float64, copy=False)
        _ensure_parent_track_dirs(pm, out_name)
        if pm.gtrack_exists(out_name):
            pm.gtrack_rm(out_name, force=True)
        if sparse:
            pm.gtrack_create_sparse(
                out_name,
                description=description,
                intervals=iv_cols,
                values=vals,
            )
        else:
            pm.gtrack_create_dense(
                out_name,
                description=description,
                intervals=iv_cols,
                values=vals,
                binsize=int(binsize),
                defval=float(defval),
                func="weighted.mean",
            )
        if attrs:
            for k, v in attrs.items():
                pm.gtrack_attr_set(out_name, str(k), str(v))

    return out_names
