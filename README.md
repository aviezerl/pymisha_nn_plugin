# `pymisha_nn` — Live GPU PyTorch CNN Virtual Tracks for `pymisha`

A lightweight, zero-fork plugin that brings PyTorch sequence-to-function CNNs
(`CutHeadV4`, `Cherimoya`, BPNet, or custom DNA / multi-track `nn.Module`s)
into `pymisha` as live virtual tracks — usable directly inside `gextract`,
`gscreen`, `gcor`, `gsummary`, `gquantiles`, `gdist`, and `gextract_variants`.

**Full user guide & recipes:** see [GUIDE.md](GUIDE.md).

## Quickstart

```python
import pymisha as pm
import pymisha_nn as pmnn

pm.gsetroot("/home/labs/barkailab/vovam/mm10")
pmnn.install(pm)

# Register CutHeadV4 biophysical tracks sharing ONE GPU pass
runner, vtracks = pmnn.gvtrack_create_cuthead(
    "klf5",
    "/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/vplot2d/models/KLF5FULL_v4_3_K64_s0/best.pt",
    heads=("log1p_count", "G", "P_motif", "O", "A"),
    device="cuda",
    tiled="auto",
)

# Query multiple heads in one pass alongside real misha tracks
df = pm.gextract(
    ["klf5_log1p_count", "klf5_G", "klf5_P_motif", "klf5_O"],
    intervals=peaks,
    iterator=peaks,
)

# Live correlation against observed ChEC-seq
pm.gcor("klf5_log1p_count", "nmumg.chec.klf.bw20bin.repeats.klf5full_1", intervals=peaks, iterator=peaks)

# Live variant scoring / focused ISM on GPU
ism = pm.gextract_variants("klf5_G", intervals=summit_iv, iterator=summit_iv)

# Dense scans (iterator=1 or 20) of full CutHeadV4.3 / Cherimoya models:
# exact-length 2114 bp strided window stitching anchored on a global
# chromosome-origin grid (~5x measured at 10 kb / 20 bp; ~25-44x projected at
# 1 Mb / 20 bp and ~130-150x projected at 1 Mb / 1 bp from warm exact window
# throughput; preserves exact CheriBlock (L, C) LayerNorm geometry!)
runner, vtracks = pmnn.gvtrack_create_cuthead(
    "klf5_dense",
    "/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/vplot2d/models/KLF5FULL_v4_3_K64_s0/best.pt",
    heads=("log1p_count", "G", "P_motif", "O", "A"),
    device="cuda",
    amp_dtype="bf16",
    batch_size=256,
    tiled="stitch",
    stitch_stride=500,        # 500 bp with linear overlap-add (or 1000 for max speed)
    stitch_blend="linear",    # "linear" overlap-add or "crop"
)

# Materialize multiple heads onto disk in one shared GPU pass
pmnn.gtrack_create_from_model(
    {"pred.klf5_G": "klf5_dense_G", "pred.klf5_O": "klf5_dense_O"},
    intervals=region,
    binsize=20,
    overwrite=True,
)
```

## Multi-track CNNs (multi-layer upgrade to R `misha` `glm_pred`)

```python
pmnn.gvtrack_create_model(
    "my_track_cnn",
    model=track_convnet,
    input_type="tracks",
    tracks=["track_a", "track_b", "track_c"],
    track_binsize=20,
    window=400,
    fill_nan=0.0,
    device="cuda",
)
```

## Running Tests on WEXAC

```bash
bsub < /home/labs/barkailab/vovam/projects/pymisha_nn/jobs/run_gpu_tests.sh
```
