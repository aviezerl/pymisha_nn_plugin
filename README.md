# `pymisha_nn` — Live GPU PyTorch CNN Virtual Tracks for `pymisha`

A lightweight, zero-fork PyTorch plugin that exposes **any PyTorch `nn.Module` or callable** — DNA sequence-to-function CNNs or multi-track genomic CNNs — as live GPU/CPU virtual tracks inside [`pymisha`](https://github.com/tanaylab/pymisha).

Model predictions can be queried directly inside standard `pymisha` verbs (`gextract`, `gextract_torch`, `gextract_matrix`, `gextract_windows`, `gextract_to_npy`, `gscreen`, `gcor`, `gsummary`, `gquantiles`, `gdist`, `glookup`, `gpartition`, `gsample`, `gextract_variants`, and `gtrack_create(..., device=...)`), combined in expressions with on-disk genomic tracks (on CPU or GPU via `device="cuda"`), or materialized to disk in a single shared GPU pass.

## Key Features

- **Model-agnostic core:** Wrap any PyTorch `nn.Module` or callable taking `(B, 4, L)` one-hot DNA (`A, C, G, T`; `N` and chromosome overhangs zero-padded) or `(B, C, L_bins)` multi-track tensors, returning a tensor, tuple, or dict of heads.
- **Multi-head shared GPU passes:** Register multiple heads from the same `ModelRunner` and query them together in one `gextract([...])` or `gextract_torch([...])` call — the engine runs one shared forward pass for only the heads referenced in that query, then releases cached chunk buffers on exit.
- **Native `pymisha 0.30+` GPU & FASTA integration:** Works inside `pm.gextract_torch()` and `device="cuda"` / `device="cpu"` verbs (returning device tensors alongside GPU-resident physical tracks), supports `pm.gwith_vtracks()`, and runs sequence models directly on indexed FASTA files opened with `pm.gsetroot("genome.fa")`.
- **Three evaluation modes:** Exact centered windows (`tiled=False`), contiguous large-tile scanning for shift-equivariant CNNs (`tiled="auto"` / `True`), and chromosome-origin strided window stitching (`tiled="stitch"`) for models with fixed-window normalization (e.g., LayerNorm or global pooling).
- **Live variant scoring & ISM:** Works directly with `pm.gextract_variants()` (explicit SNP tables or saturation mutagenesis), deduplicating shared reference windows and locking `ref`/`alt` to identical window evaluation.
- **Atomic track materialization:** `gtrack_create_from_model()` writes single or multi-head predictions to dense tracks (using `pymisha >= 0.28`'s native `gtrack_writer` when chromosomes fit in memory, or row-budgeted Parquet streaming otherwise) or sparse tracks, with atomic staging, rollback on failure, and cross-database overwrite protection.
- **Zero-fork installation:** Does not modify your installed `pymisha` package or genome database.

---

## Installation

```bash
pip install git+https://github.com/vmindel/pymisha_nn_plugin.git
```

Or from a local checkout:

```bash
git clone https://github.com/vmindel/pymisha_nn_plugin.git
cd pymisha_nn_plugin
pip install -e .
```

Requires Python `>=3.10`, `torch`, `numpy`, `pandas`, and `pymisha>=0.14,<1.0` (verified on `pymisha 0.14–0.30.2`; optional `pyarrow` enables row-budgeted Parquet fallback for multi-hundred-million-bin chromosomes).

---

## Quickstart: Any PyTorch DNA CNN

### 1. Register a model and query multiple heads in one pass

Any `nn.Module` accepting `(B, 4, window)` float32 one-hot DNA works out of the box. Outputs can be a single tensor `(B,)` / `(B, out_L)` / `(B, C, out_L)`, a tuple, or a `dict[str, Tensor]`:

```python
import torch
import torch.nn as nn
import pymisha as pm
import pymisha_nn as pmnn

class MySeqCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(4, 64, kernel_size=15, padding=7),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=9, padding=4),
            nn.GELU(),
        )
        self.profile_head = nn.Conv1d(64, 1, kernel_size=1)
        self.count_head = nn.Linear(64, 1)

    def forward(self, x):  # x: (B, 4, L)
        h = self.stem(x)
        return {
            "profile": self.profile_head(h)[:, 0, :],  # (B, L) 1 bp profile
            "count": self.count_head(h.mean(dim=-1)).squeeze(-1),  # (B,) scalar
        }

pm.gsetroot("/path/to/genome_db")
pmnn.install(pm)  # idempotent; also called automatically by gvtrack_create_*

model = MySeqCNN()  # load your trained weights here

# Register the first head — returns a reusable ModelRunner
runner = pmnn.gvtrack_create_model(
    "cnn_profile",
    model,
    input_type="seq",
    window=2048,
    out_window=2048,          # omit to match `window`; set smaller for trimmed models
    out_bin_size=1,           # bp per output bin (e.g. 1 for BPNet, 32 for Borzoi-like models)
    head="profile",           # dict key, tuple index ("0"), channel ("ch:2"), or "default"
    reduce="mean",            # "mean", "sum", "max", "min", "center", "first", "last", "lse", or callable
    reduce_scope="interval",  # "interval" (slice overlapping bins) or "output_window" (whole output)
    rc_average=True,          # average forward + reverse-complement predictions
    device="cuda",
    amp_dtype="bf16",         # None (fp32), "bf16", or "fp16"
    batch_size=256,
    tiled=False,              # exact centered windows for peaks / scattered loci
)

# Register a second head sharing the SAME runner (= 1 shared GPU forward pass!)
pmnn.gvtrack_create_model(
    "cnn_count",
    runner,
    head="count",
    rc_average=True,
    batch_size=256,
    tiled=False,
)

# Score peaks alongside an on-disk observed track in one query
peaks = pm.gintervals_import_bed("peaks.bed", keep_order=True)
df = (
    pm.gextract(
        ["cnn_profile", "cnn_count", "np.where(np.isnan(obs_signal), 0, obs_signal)"],
        intervals=peaks,
        iterator=peaks,
        colnames=["pred_prof", "pred_cnt", "obs"],
    )
    .sort_values("intervalID")
    .drop(columns="intervalID")
)

# Standard pymisha verbs work seamlessly on live model virtual tracks (CPU or device="cuda" on pymisha >= 0.30)
r = float(pm.gcor("cnn_count", "np.where(np.isnan(obs_signal), 0, obs_signal)",
                  intervals=peaks, iterator=peaks)[0])
q99 = float(pm.gquantiles("cnn_profile", percentiles=0.99, intervals=peaks, iterator=20).iloc[0])
hits = pm.gscreen(f"cnn_profile > {q99:g}", intervals=peaks, iterator=20)
```

### 2. Native GPU tensors (`gextract_torch`) & FASTA-only genomes (`pymisha >= 0.30`)

On `pymisha >= 0.30`, model virtual tracks integrate directly with `pm.gextract_torch()` and `device="cuda"` across query verbs (`gextract`, `gscreen`, `gsummary`, `gquantiles`, `gdist`, `gcor`, `glookup`, `gpartition`, `gextract_matrix`, `gextract_windows`, `gtrack_create`), and sequence models can also run directly on a plain indexed FASTA without building a track DB:

```python
# Pull model predictions + GPU-resident physical tracks as CUDA tensors in one shared forward pass
t = pm.gextract_torch(
    ["cnn_profile", "cnn_count", "obs_signal"],
    intervals=peaks,
    iterator=20,
    colnames=["prof", "cnt", "obs"],
    device="cuda",
)
# t["prof"], t["cnt"], t["obs"] are torch.Tensor objects on CUDA

# Or run any verb on GPU with device="cuda" (including gcor / gscreen / gtrack_create)
r_gpu = float(pm.gcor("cnn_count", "obs_signal", intervals=peaks, iterator=peaks, device="cuda")[0])

# FASTA-only inference (requires genome.fa + genome.fa.fai; no track DB needed)
pm.gsetroot("/path/to/genome.fa")
with pm.gwith_vtracks():
    pmnn.gvtrack_create_model("fa_cnn", model, window=2048, head="profile", device="cuda")
    df = pm.gextract("fa_cnn", intervals=pm.gintervals("chr1", 10_000, 20_000), iterator=20)
```

> **Tip:** Always pass `iterator=` explicitly when an expression contains only model virtual tracks (since a virtual model has no native on-disk bin size). Standard `pm.gvtrack_iterator(name, sshift=..., eshift=..., dim=1|2)` works for shifting windows and projecting 1D model tracks onto axes of 2D interval queries.

---

## Choosing an Evaluation Mode (`tiled`)

| Mode | When to use | How it works |
|---|---|---|
| `tiled=False` | Peaks, scattered loci, or exact per-interval scoring | Runs one centered `window`-bp forward pass per interval (batched on GPU). |
| `tiled="stitch"` | Dense chromosome/locus scans (`iterator=1` or `20`) on **any** fixed-window architecture (e.g., LayerNorm, global pooling, attention, BPNet/Cherimoya) | Evaluates exact `window`-bp inputs on a global chromosome-origin grid (`stitch_stride`) and stitches outputs with triangular overlap-add (`stitch_blend="linear"`) or central cropping (`stitch_blend="crop"`). Keeps chunked verbs (`gscreen`, `gsummary`, `gcor`) consistent with `gextract`. |
| `tiled="auto"` or `tiled=True` (with `supports_tiled=True`) | Dense scans of **strictly shift-equivariant** pure convolutional models (no length-wide normalization) | Runs one large contiguous tile `(1, 4, tile_bp + 2 * tile_flank)` per span, automatically accounting for valid-convolution trim. Under `"auto"`, only tiles when contiguous tiling computes fewer bases than windows. |

Example dense scan with strided stitching:

```python
pmnn.gvtrack_create_model(
    "cnn_dense",
    model,
    window=2114,
    out_window=1000,
    head="profile",
    reduce="mean",
    device="cuda",
    amp_dtype="bf16",
    batch_size=256,
    tiled="stitch",
    stitch_stride=500,        # step size in bp (divisible by out_bin_size)
    stitch_blend="linear",    # "linear" overlap-add or "crop"
)

locus = pm.gintervals("chr1", 10_000_000, 11_000_000)
dense_df = pm.gextract("cnn_dense", intervals=locus, iterator=20)
```

---

## Multi-Track Input CNNs (`input_type="tracks"`)

Run a PyTorch CNN directly over existing `pymisha` numeric tracks — each window is extracted as a `(B, C, window // track_binsize)` float32 tensor (zero/`fill_nan`-padded at chromosome edges):

```python
# `track_cnn` takes (B, C, L_bins) where C = len(tracks) and L_bins = window // track_binsize
runner = pmnn.gvtrack_create_model(
    "epi_cnn",
    model=track_cnn,
    input_type="tracks",
    tracks=["chip_track_a", "chip_track_b", "atac_track"],
    track_binsize=20,   # bp per input bin
    window=2000,        # 100 input bins of 20 bp
    fill_nan=0.0,       # replacement for missing values inside input tracks
    device="cuda",
    batch_size=256,
    tiled=False,
)

scores = pm.gextract("epi_cnn", intervals=peaks, iterator=peaks)
```

For spatial-output track CNNs returning `(B, L_bins)`, `out_bin_size` defaults to `track_binsize` and `out_window` defaults to `window // track_binsize`.

---

## Live Variant Scoring & In-Silico Mutagenesis (`gextract_variants`)

Sequence-input model virtual tracks integrate directly with `pymisha`'s `gextract_variants` (pymisha `>=0.20`):

```python
# Omit variant_reach to score every base inside each row's exact model window,
# or pass variant_reach=R for focused +/-R bp saturation mutagenesis around intervals.
pmnn.gvtrack_create_model(
    "cnn_ism",
    model,
    window=2048,
    head="profile",
    reduce="center",
    device="cuda",
    batch_size=256,
    tiled=False,
    variant_reach=15,
)

# 1. Saturation mutagenesis (all 3 alt bases per position in reach)
summit = pm.gintervals("chr1", 10_000_500, 10_000_501)
ism_df = pm.gextract_variants("cnn_ism", intervals=summit, iterator=summit)
ism_df["delta"] = ism_df["cnn_ism.alt"] - ism_df["cnn_ism.ref"]

# 2. Explicit SNP table (e.g. from pm.gintervals_import_vcf)
snps = pm.gintervals_import_vcf("variants.vcf")
var_df = pm.gextract_variants("cnn_ism", intervals=peaks, variants=snps, iterator=peaks)
```

Reference windows shared across variants at the same locus are extracted once and mutated in-place, and both `ref` and `alt` are automatically forced to exact window evaluation regardless of import order.

---

## Materializing Predictions to On-Disk Tracks

Write one or multiple model virtual tracks to disk in a single shared GPU pass with `gtrack_create_from_model()`:

```python
pmnn.gtrack_create_from_model(
    {
        "pred.cnn.profile": "cnn_profile",
        "pred.cnn.count":   "cnn_count",
    },
    description="CNN predictions",
    intervals=locus,          # None = pm.gintervals_all()
    binsize=20,               # dense fixed-bin tracks (or sparse=True for irregular intervals)
    defval=float("nan"),
    overwrite=True,
    attrs={"model": "my_seq_cnn_v1"},
)
```

On `pymisha >= 0.28`, dense tracks with `defval=nan` whose chromosomes fit within `max_rows_per_shard` are written directly via `pm.gtrack_writer` (zero temporary Parquet files and no `pyarrow` required); larger chromosomes or custom `defval` fall back to row-budgeted Parquet streaming or dense/sparse staging. In all paths, outputs and attributes are staged atomically with rollback on error, and cross-database overwrites (e.g., overwriting a parent genome track when writing to a separate `userpath` project DB) are refused upfront.

---

## Custom Adapters & Built-in Model Helpers

To integrate custom model families with specialized multi-head logic, subclass `pmnn.ModelRunner` (implementing `predict_windows` and optionally `predict_tile` / `supports_tiled_heads`) and pass it to `pmnn.gvtrack_create_model(...)`.

`pymisha_nn` also ships optional built-in adapters:
- **`gvtrack_create_cherimoya` / `CherimoyaRunner`** — 1D sequence-to-function `cherimoya` checkpoints (including multi-group stranded `signal_groups`, strand-swapping RC averaging, and `weights_only=True` loading).
- **`gvtrack_create_cuthead` / `CutHeadV4Runner`** — biophysical 2D ChEC-seq `CutHeadV4` models.

See [GUIDE.md](GUIDE.md) for detailed recipes, performance tuning, and adapter-specific documentation.

---

## Running Tests

Run the portable synthetic unit & invariance suite (uses `pymisha`'s built-in example DB, no external checkpoints required):

```bash
python tests/run_all.py --unit-only
# or with pytest:
pytest tests/test_unit_synthetic.py
```
