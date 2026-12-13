# `pymisha_nn` User Guide

How to run PyTorch CNNs (`CutHeadV4`, `Cherimoya`, or your own DNA / multi-track `nn.Module`) **live on GPU inside `pymisha`** — usable directly in `gextract`, `gextract_torch`, `gscreen`, `gcor`, `gsummary`, `gquantiles`, `gdist`, `glookup`, `gpartition`, `gextract_variants`, and `device="cuda"` verbs (verified on `pymisha 0.14–0.30.2`).

---

## 1. Setup on WEXAC

`pymisha_nn` is a standalone module — it does not modify your conda environment or your `mm10` track DB.

Add both `pymisha_nn` and (if using `CutHeadV4`) `vplot2d` to `PYTHONPATH`, and run GPU scripts through `bsub` using `seqtfun031` (never run torch/GPU work on the login node):

```bash
#!/bin/bash
#BSUB -J my_cnn_misha
#BSUB -q short-gpu
#BSUB -gpu "num=1:j_exclusive=no:gmem=16G"
#BSUB -R "rusage[mem=32000]"
#BSUB -M 32000
#BSUB -R "affinity[thread*4]"
#BSUB -oo logs/run.%J.log
#BSUB -eo logs/run.%J.err
set -euo pipefail

PY=/home/labs/barkailab/vovam/miniconda/envs/seqtfun031/bin/python
export PYTHONNOUSERSITE=1 TORCHDYNAMO_DISABLE=1
export PYTHONPATH="/home/labs/barkailab/vovam/projects/pymisha_nn:/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/vplot2d:${PYTHONPATH:-}"

$PY my_analysis.py
```

Inside Python:

```python
import pymisha as pm
import pymisha_nn as pmnn

pm.gsetroot("/home/labs/barkailab/vovam/mm10")
pmnn.install(pm)   # hooks pymisha vtrack + variant dispatch (idempotent)
```

---

## 2. Mental Model (3 Steps)

1. **Install the hook once:** `pmnn.install(pm)` (also called automatically by `gvtrack_create_*`).
2. **Register your CNN as virtual track(s):** e.g. `pmnn.gvtrack_create_cuthead("klf5", ckpt_path, heads=(...))`.
3. **Query it like any normal misha track:** pass the vtrack names to `pm.gextract`, `pm.gextract_torch`, `pm.gscreen`, `pm.gcor`, `pm.gsummary`, `pm.gquantiles`, `pm.gdist`, `pm.glookup`, `pm.gpartition`, or `pm.gextract_variants` (including `device="cuda"` on `pymisha >= 0.30`).

When you register multiple heads from the same model (e.g., `klf5_log1p_count`, `klf5_G`, `klf5_P_motif`, `klf5_O`, `klf5_A`) and ask for several of them in **one** `pm.gextract([...], ...)` call, `pymisha_nn` runs **a single shared GPU forward pass** covering **only the heads referenced in that query** (so querying `klf5_G` alone never pays for unused heads like 2D physics), and releases the chunk cache automatically as soon as the query returns.

---

## 3. Picking the Right Speed Mode (`tiled` & `stitch_stride`)

This is the single most important knob to understand:

| What you are querying | Recommended settings | Accuracy vs exact | Speed (A40) |
|---|---|---|---|
| **Peaks, scattered loci, or variants/ISM** | `tiled=False` (or `"auto"`) | Exact (`100%`) | ~4,200 loci/s (`~15 s` for 64k peaks) |
| **Dense scan (`iterator=20` or `1`) of full `CutHeadV4` / `Cherimoya`** — *best accuracy* | `tiled="stitch", stitch_stride=500, stitch_blend="linear", amp_dtype="bf16", batch_size=256` | `r = 0.9997–0.9999` on 1 bp tracks (`0.976` on `log1p_count`) | **2.14 Mb/s** @ 20 bp (~21 min for full `mm10`) |
| **Dense scan (`iterator=20` or `1`) of full `CutHeadV4` / `Cherimoya`** — *max speed* | `tiled="stitch", stitch_stride=1000, stitch_blend="crop", amp_dtype="bf16", batch_size=512` | `r = 0.9985–0.9998` on 1 bp tracks (`0.945` on `log1p_count`) | **3.91 Mb/s** @ 20 bp (~11.6 min for full `mm10`) |
| **Dense scan of backbone-free heads (`G_local`, `occ_dna:*`, `log_beta_L_raw`) or pure-conv CNNs** | `tiled="auto"` | Exact (`r = 1.000000`, diff `0.00`) | **~600 kb/s @ 1 bp** |

### Why `"stitch"` instead of large tiles for `CutHeadV4` / `Cherimoya`?
- `CheriBlock` applies per-example LayerNorm across the entire `(length, channels)` plane. Feeding a 32 kb tile instead of a 2114 bp window changes the LayerNorm statistics.
- **Strided window stitching (`tiled="stitch"`)** keeps every single forward pass at the **exact 2114 bp training length**, stepping on a **global chromosome-origin grid** (multiples of `stitch_stride`, e.g. 500 or 1000 bp) and reusing all 1,000 predicted 1 bp positions:
  - `stitch_blend="linear"` (recommended with `stitch_stride=500`): triangular overlap-add across overlapping 1000 bp outputs — eliminates window-edge seams (`r = 0.9997–0.9999`).
  - `stitch_blend="crop"` (required for `stitch_stride=1000`, optional for `500`): keeps the non-overlapping central `stitch_stride` bp of each window.
  - Scalar heads (`log1p_count`, Cherimoya `count`) are linearly interpolated between consecutive stitched window centers (`r = 0.976` at `S=500`, `0.988` for Cherimoya), with bracketing windows at span edges so values never clamp flat.
  - Because window centers are anchored to chromosome coordinates rather than query starts (with no chunk-dependent window fallback), `gextract`, chunked verbs (`gscreen`, `gsummary`, `gquantiles`, `gcor`, `gdist`), and `gtrack_create_from_model` select identical windows even on off-grid scopes and cross-chromosome chunk boundaries (up to minor CUDA batch-bucket rounding on `CheriBlock` models when chunks fall into different padded batch sizes).
  - For scattered peaks where exact centered windows are desired, use `tiled=False` (or `tiled="auto"`). Inside `gextract_variants`, both `ref` and `alt` are automatically locked to exact window mode with uniform batch bucketing.
  - Speedups on NVIDIA A40 (`CutHeadV4.3`, 5 heads): `~5×` **measured** directly at 10 kb / 20 bp (`23 ms` vs `116 ms`); at 1 Mb, measured stitched throughput (`2.08–3.73 Mb/s` @ 20 bp, `0.54–0.63 Mb/s` @ 1 bp) implies **projected** speedups of `~25–44×` at 20 bp and `~130–150×` at 1 bp relative to warm exact window throughput (`4,205 loci/s`).
- Under `tiled="auto"`, `pymisha_nn` **never** auto-tiles backbone heads — it only auto-tiles strictly shift-equivariant heads (`G_local`, `occ_dna*`, `log_beta_*_raw`) so accuracy never silently drifts.

---

## 4. Recipes

### Recipe 1: `CutHeadV4` Biophysical Models (`gvtrack_create_cuthead`)

#### Available `heads`

| Head | Shape | Meaning | Exact in `tiled="auto"`? | Works in `tiled="stitch"`? |
|---|---|---|---|---|
| `"log1p_count"` | scalar | Predicted `log(1 + total fragments)` in ±500 bp | No (window) | Yes (interpolated) |
| `"G"` | 1 bp | Effective tethered generator field `O * G_local` | No (window) | Yes (`r = 0.9999`) |
| `"P_motif"` | 1 bp | De novo TF motif protection | No (window) | Yes (`r = 0.9999`) |
| `"P_nuc"` | 1 bp | Nucleosome protection (`nuc=True` checkpoints) | No (window) | Yes |
| `"P"` | 1 bp | Total protection (`1 - (1 - P_motif)(1 - P_nuc)`) | No (window) | Yes |
| `"O"` | 1 bp | Smooth chromatin openness | No (window) | Yes (`r = 0.9997`) |
| `"A"` | 1 bp | Local MNase cleavage activity | No (window) | Yes (`r = 0.9998`) |
| `"E"` | 1 bp | Exposure `1 - P` | No (window) | Yes |
| `"lam_int"` | 1 bp | Effective cut intensity `A * E * beta_mid` | No (window) | Yes |
| `"log_beta_L"`, `"log_beta_R"` | 1 bp | Centered MNase bias (native `ema`/`none` checkpoints; see `bias_center` for legacy checkpoints) | No (window) | Yes |
| `"prob_left"`, `"prob_right"` | 1 bp | Marginal 1D fragment-end probabilities from 2D V-plot | No (window) | Yes |
| `"log_phys_rate"` | scalar | Log total 2D physics rate | No (window) | Yes |
| `"G_local"` | 1 bp | Direct DNA generator affinity (no backbone) | **Yes (exact)** | Yes |
| `"occ_dna:<k>"` | 1 bp | Binding probability of motif-bank filter `k` (`0..K-1`) | **Yes (exact)** | Yes |
| `"occ_dna_max"`, `"occ_dna_sum"` | 1 bp | Max / sum occupancy across all `K` motif filters | **Yes (exact)** | Yes |
| `"log_beta_L_raw"`, `"log_beta_R_raw"` | 1 bp | Uncentered MNase bias (matches `score_sequences()`) | **Yes (exact)** | Yes |

> **MNase bias centering on legacy checkpoints (`bias_center`):** Newer `CutHeadV4` checkpoints trained with `bias_center_mode="ema"` or `"none"` already store a fixed centering constant and work out of the box for every head. Older checkpoints saved without `bias_center_mode` default to per-batch mean centering inside `CutHeadV4.predict_tracks()`, which makes `log_beta_L/R`, `lam_int`, `prob_left/right`, and `log_phys_rate` depend on batch composition. With the default `bias_center=None`, all bias-invariant heads (`log1p_count`, `G`, `G_local`, `P_motif`, `P`, `P_nuc`, `O`, `A`, `E`, `occ_dna:*`, `log_beta_*_raw`) work silently, while requesting any of those 6 bias-centered heads on a legacy checkpoint raises `ValueError` rather than guessing an uncalibrated constant. To score those 6 heads on a legacy checkpoint, calibrate the training-mix constant once via `bc = pmnn.calibrate_cuthead_bias_center(ckpt, peaks_npz, negatives_npz, negative_ratio=0.25, jitter=500)` and pass `bias_center=bc` (or pass `bias_center="batch"` to opt into legacy per-batch centering with a `RuntimeWarning`).

#### Scoring peaks alongside real observed tracks

```python
import pandas as pd
import numpy as np
import pymisha as pm
import pymisha_nn as pmnn

pm.gsetroot("/home/labs/barkailab/vovam/mm10")
pmnn.install(pm)

ckpt = "/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/vplot2d/models/KLF5FULL_v4_3_K64_s0/best.pt"

# Registers klf5_log1p_count, klf5_G, klf5_P_motif, klf5_O, klf5_A, klf5_occ_dna_0
runner, vtracks = pmnn.gvtrack_create_cuthead(
    "klf5",
    ckpt,
    heads=("log1p_count", "G", "P_motif", "O", "A", "occ_dna:0"),
    cond=0,            # int index or condition name for multi-condition models
    reduce="mean",     # how 1 bp profiles collapse over each query interval ("mean", "sum", "max", "center", "lse")
    device="cuda",
    amp_dtype="bf16",
    batch_size=256,
    tiled=False,       # exact 2114 bp window per peak
)

# Also create a normal misha vtrack for the observed KLF5 ChEC-seq track
pm.gvtrack_create(
    "obs_klf5",
    "nmumg.chec.klf.bw20bin.repeats.klf5full_1",
    func="sum", sshift=-350, eshift=350,
)

# Load peaks (keep_order=True preserves BED row order)
peaks = pm.gintervals_import_bed("my_peaks.bed", keep_order=True)
peaks = pm.gintervals_normalize(peaks, 300)

# Extract ALL model heads + observed signal in ONE pass (1 GPU pass for all 6 heads!)
df = (
    pm.gextract(
        [*vtracks, "np.log1p(np.where(np.isnan(obs_klf5), 0, obs_klf5))"],
        intervals=peaks,
        iterator=peaks,
        colnames=["pred_cnt", "G", "P_motif", "O", "A", "occ0", "obs_log1p"],
    )
    .sort_values("intervalID")
    .drop(columns="intervalID")
)

# Live correlation across peaks
r = float(pm.gcor("klf5_log1p_count", "np.log1p(np.where(np.isnan(obs_klf5), 0, obs_klf5))",
                  intervals=peaks, iterator=peaks)[0])
print(f"Pearson r = {r:.4f}")
```

#### Fast dense locus / chromosome scan (`tiled="stitch"`)

```python
runner, vtracks = pmnn.gvtrack_create_cuthead(
    "klf5",
    ckpt,
    heads=("log1p_count", "G", "P_motif", "O", "A"),
    device="cuda",
    amp_dtype="bf16",
    batch_size=256,
    tiled="stitch",
    stitch_stride=500,       # or 1000 with stitch_blend="crop" for ~2x faster
    stitch_blend="linear",
)

locus = pd.DataFrame({"chrom": ["chr3"], "start": [93_000_000], "end": [94_000_000]})

# 1 Mb @ 20 bp across all 5 biophysical heads (~0.47 s on A40!)
df = pm.gextract(vtracks, intervals=locus, iterator=20)

# Live biophysical peak calling directly with gscreen:
q99 = float(pm.gquantiles("klf5_G", percentiles=0.99, intervals=locus, iterator=20).iloc[0])
active_generators = pm.gscreen(f"klf5_G > {q99:g} & klf5_O > 0.3", intervals=locus, iterator=20)
```

---

### Recipe 2: `Cherimoya` Checkpoints (`gvtrack_create_cherimoya`)

Works with `cherimoya 0.3.1` `.torch` files via safe `weights_only=True` loading (`compile=False` automatically so Triton/cudagraphs don't conflict); for trusted legacy `0.2.0` full-module pickled `.torch` files, pass `allow_unsafe_pickle=True`:

```python
cheri_ckpt = "/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/cheri031/pooled/KLF5FULL_pooled/KLF5FULL_pooled.torch"

runner, vtracks = pmnn.gvtrack_create_cherimoya(
    "cheri",
    cheri_ckpt,
    heads=("count", "profile_counts"),   # also "profile" (logits), "profile_prob"
    device="cuda",
    amp_dtype="bf16",
    batch_size=256,
    tiled="stitch",                      # or False for peaks
    stitch_stride=500,
    stitch_blend="linear",
)

df = pm.gextract(vtracks, intervals=locus, iterator=20)
```

---

### Recipe 3: Any Custom PyTorch DNA CNN (`gvtrack_create_model`)

Plug in any `nn.Module` (or Python callable) that accepts a float32 tensor `(B, 4, window)` (channels `A, C, G, T`; `N` = all zeros):

```python
# Single-output or multi-output model:
runner = pmnn.gvtrack_create_model(
    "my_pred",
    model=my_cnn,               # nn.Module or callable(x_tensor) -> Tensor | tuple | dict
    input_type="seq",
    window=2114,
    out_window=1000,            # defaults to `window`
    out_bin_size=1,             # bp per output bin (e.g. 32 for Borzoi-like models)
    head="default",             # dict key, tuple index ("0"), channel ("ch:2"), or "default"
    output_transform=None,      # optional fn(raw_out) -> Tensor or dict
    reduce="mean",              # "mean", "sum", "max", "min", "center", "lse", or callable
    reduce_scope="interval",    # "interval" (slice overlap) or "output_window" (whole out_window)
    rc_average=True,            # averages forward + reverse-complement predictions
    device="cuda",
    amp_dtype="bf16",
    batch_size=256,
    supports_tiled=False,       # set True ONLY if model is strictly shift-equivariant (no length-wide norm!)
    tiled="auto",               # or "stitch" + stitch_stride=500
)

# Register a second head sharing the SAME runner (= 1 GPU pass for both):
pmnn.gvtrack_create_model(
    "my_pred_h2",
    model=runner,               # pass the returned runner!
    head="second_head",
    reduce="max",
    rc_average=True,
    batch_size=256,
)
```

---

### Recipe 4: Multi-Track Input CNN (`input_type="tracks"`)

A multi-layer PyTorch CNN operating on existing `pymisha` tracks (direct deep-learning counterpart to R `misha`'s `glm_pred`):

```python
# `my_track_cnn` takes (B, C, L_bins) where C = len(tracks) and L_bins = window // track_binsize.
# For spatial-output track CNNs returning (B, L_bins), out_bin_size automatically defaults to
# track_binsize and out_window to window // track_binsize.
pmnn.gvtrack_create_model(
    "epi_cnn",
    model=my_track_cnn,
    input_type="tracks",
    tracks=[
        "nmumg.chec.klf.bw20bin.repeats.klf5full_1",
        "nmumg.chec.klf.bw20bin.repeats.klf15full_1",
    ],
    track_binsize=20,           # bin size of input tracks in bp
    window=2000,                # 100 bins of 20 bp
    fill_nan=0.0,               # NaN replacement before feeding the CNN
    device="cuda",
    batch_size=256,
    tiled=False,
)

scores = pm.gextract("epi_cnn", intervals=peaks, iterator=peaks)
```

---

### Recipe 5: Live GPU Variant Scoring & Focused ISM (`pm.gextract_variants`)

Works seamlessly with any sequence-input CNN vtrack (reference windows are automatically deduplicated before mutation):

```python
# Single-head vtrack (pass heads="G" as a string to name the vtrack "klf5_g" directly)
pmnn.gvtrack_create_cuthead(
    "klf5_g",
    ckpt,
    heads="G",
    device="cuda",
    batch_size=256,
    tiled=False,
    variant_reach=10,     # optional: +/-10 bp around interval for focused saturation ISM
                          # (omit to use the full +/-1057 bp receptive field for explicit SNP tables)
)

# Option A: Score an explicit table of SNPs (chrom, start [0-based], ref, alt — e.g. from gintervals_import_vcf)
snps = pd.DataFrame({
    "chrom": ["chr1", "chr1"],
    "start": [180029945, 180029948],
    "ref":   ["G", "C"],
    "alt":   ["A", "T"],
})
var_df = pm.gextract_variants("klf5_g", intervals=summit_iv, variants=snps, iterator=summit_iv)
var_df["delta"] = var_df["klf5_g.alt"] - var_df["klf5_g.ref"]

# Option B: Focused saturation mutagenesis (variants=None -> all 3 alts at every base within variant_reach)
ism_df = pm.gextract_variants("klf5_g", intervals=summit_iv, iterator=summit_iv)
```

---

### Recipe 6: Materialize Predictions as On-Disk `pymisha` Tracks (`gtrack_create_from_model`)

`pymisha`'s CPU `gtrack_create` only accepts C++ vtracks (note: on `pymisha >= 0.30`, single-head `pm.gtrack_create(..., device="cuda")` also works for model vtracks). For **multi-head** materialization in **one shared GPU pass** with automatic provenance attributes and cross-DB overwrite protection, use `pmnn.gtrack_create_from_model`. On `pymisha >= 0.28`, dense `defval=nan` tracks whose chromosomes fit within `max_rows_per_shard` are written directly via `pm.gtrack_writer` (zero Parquet/PyArrow temp files, atomic swap + fsync); larger chromosomes or custom `defval` fall back to row-budgeted Parquet streaming (`O(max_rows_per_shard)` peak RAM) or dense/sparse staging — existing destination tracks are never deleted until GPU inference and staging succeed:

```python
# Tip: write derived tracks to a project-local trackdb or dataset rather than cluttering ~/mm10!
pmnn.gtrack_create_from_model(
    {
        "pred.klf5.count": "klf5_log1p_count",
        "pred.klf5.G":     "klf5_G",
        "pred.klf5.P":     "klf5_P_motif",
        "pred.klf5.O":     "klf5_O",
    },
    description="CutHeadV4.3 KLF5FULL predictions (S=500 linear bf16)",
    intervals=region_or_none,   # None = pm.gintervals_all()
    binsize=20,                 # dense fixed-bin track (or sparse=True for irregular intervals)
    defval=float("nan"),        # keep NaN for uncovered continuous bins
    overwrite=True,
    attrs={"model": "KLF5FULL_v4_3_K64_s0", "stride": "500"},
)
```

---

### Recipe 7: `pymisha 0.30+` GPU Tensors (`gextract_torch`), `device="cuda"`, & FASTA-Only Genomes

On `pymisha >= 0.30` (installed in `seqtfun031`), `pymisha_nn` also hooks `pymisha._gpu.Resident.vtrack` and `gextract_torch`:

```python
# 1. Return CUDA tensors directly (1 shared forward pass for klf5 heads + GPU-resident observed track)
out = pm.gextract_torch(
    ["klf5_G", "klf5_O", "obs_klf5"],
    intervals=locus,
    iterator=20,
    colnames=["G", "O", "obs"],
    device="cuda",
)
# out["G"], out["O"], out["obs"] are float64 CUDA tensors

# 2. Mix live neural vtracks with GPU-resident physical tracks in device="cuda" verbs
r = float(pm.gcor("klf5_log1p_count", "obs_klf5", intervals=peaks, iterator=peaks, device="cuda")[0])
hits = pm.gscreen("klf5_G > 0.2 & obs_klf5 > 5", intervals=locus, iterator=20, device="cuda")

# 3. Score a sequence model on ANY indexed FASTA (.fa + .fai) without building a misha DB
pm.gsetroot("/path/to/custom_genome.fa")
with pm.gwith_vtracks():
    pmnn.gvtrack_create_cuthead("fa_klf5", ckpt, heads="G", device="cuda", tiled="stitch", stitch_stride=500)
    fa_df = pm.gextract("fa_klf5", intervals=pm.gintervals("contig1", 0, 50_000), iterator=20)
```

> **Tip:** Call `pm.gpu_clear()` after heavy `device="cuda"` / `gextract_torch` runs to free GPU-cached physical tracks and genome sequence buffers if VRAM is tight.

---

## 5. Quick Gotchas & Tips

- **Always pass `iterator=` explicitly** when an expression contains only model vtracks (e.g. `iterator=peaks` or `iterator=20`), because a model vtrack has no native on-disk bin size.
- **Multitasking is handled automatically:** `pymisha_nn` temporarily disables `pm.CONFIG["multitasking"]` *only* during queries that reference a CUDA model vtrack (preventing `fork()` after CUDA init on mixed physical+model queries) and restores your original setting when the query exits.
- **Keep `gextract` row order aligned:** just like standard `pymisha`, call `.sort_values("intervalID").drop(columns="intervalID")` when matching rows back to an unsorted peaks DataFrame.
- **Raise `max_data_size` for large 1 bp extractions:** e.g. `pm.CONFIG["max_data_size"] = 100_000_000` when pulling >1M rows in one `gextract` call (or iterate chromosome-by-chromosome).
- **`pm.gquantiles` / `pm.gcor` return shapes:** pass `percentiles=` (never `probs=`); `gquantiles` returns a `pandas.Series` (index with `.iloc[0]`) and `gcor` returns a 1D NumPy array (extract scalar with `float(cor[0])`).
- **Standard vtrack helpers & validation:** `pm.gvtrack_ls()`, `pm.gvtrack_info("klf5_G")`, `pm.gvtrack_iterator("klf5_G", sshift=-100, eshift=100)`, `pm.gvtrack_rm("klf5_G")`, `pm.gvtrack_clear()`, and `pm.gwith_vtracks()` (on `pymisha >= 0.28`) all work, and vtrack names follow `pymisha`'s identifier/clash validation (existing tracks and interval sets cannot be shadowed). `pm.gvtrack_filter(...)` is not supported on model vtracks and raises `NotImplementedError`. Call `pmnn.clear_model_cache()` if you ever swap model weights in-place.
- **First-call warmup:** Expect ~8–10 s once per session for `CheriBlock` Triton JIT compilation; all subsequent calls run at full GPU speed (`~2–4 Mb/s` stitched, `~4,200 loci/s` on peaks).
- **Check GPU stats anytime:** `runner.n_forward_passes`, `runner.n_windows_scored`, `runner.n_tiles_scored`, `runner.n_stitch_spans` (reset with `runner.reset_stats()`).
