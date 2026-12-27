# Changelog

## Stage 3

Added subject and color checks after ranking. See [the agent log and evaluation](stage3/README.md).

## Checkpoint 2.1 (CPU Profiling, Adaptive Tile Reuse & ONNX Benchmark)
- Profiled exact machine (`i3-1115G4`, 2 physical / 4 logical cores, `8.27 GB` RAM) and component bottlenecks (`outputs/profile_baseline.json`): image encoding = 96% of indexing, text encoding = 97% of warm query latency.
- Added `src/adaptive_cache.py` (reference-thumbnail cache using `mean_abs_diff < 1.5` and `max_8x8_block_diff < 6.0` to preserve static objects and catch tiny motion) + deduplicated `schema_version=3` `emb_row` pointers (`src/index_store.py`, `src/retrieval.py`).
- Switched `metadata.json` serialization to compact JSON (`598 KB → 280 KB`) and auto-configured PyTorch thread count to physical core count (`2` on `i3-1115G4`).
- Measured end-to-end `AdaptiveTileCache` + compact JSON: **`945 / 1,680` views encoded (43.8% reused)**, index **`3.14 MB → 1.73 MB` (-44.9%)**, indexing **`537.93 s → 322.32 s` (-40.1%)**, **`13/13` same video / `12/13` exact timestamps** (`Q09: 45s→44s`).
- Added `scripts/export_siglip_onnx.py` and `scripts/benchmark_onnx.py`. Verified `ONNX FP32 @ t=2` = **`96.76 ms`** (`cos = 1.000000`, `0.0` drift, `13/13` exact); rejected per-tensor INT8 (`min_cos = 0.9138`, `Q05` regressed, 2.1× slowdown at `t=4`); recorded per-channel INT8 (`MatMul`) = **`55.95 ms`** (`p95 = 64.88 ms`, `13/13` same video, `10/13` exact, `batch=1` caveat).
- Added 2 unit tests in `tests/test_optimization.py` (`10/10` passing).

## Checkpoint 2 (Stage 2 — Small Objects, Details & Backbone Upgrade)
- Ran frozen Stage 1 baseline (`0779fa7`) on `V1–V4` and `Q01–Q13` before editing code (`outputs/stage2_baseline_*`).
- Discovered via frame overlay that `CLIPProcessor`'s default `CenterCrop` deletes **43.75%** of `1920×1080` width (`x < 420` and `x >= 1500`), completely dropping `V2`'s fire hydrant (`Q07`) and slicing `V3`'s red bleachers/drink table (`Q08`, `Q12`).
- Added `src/tiling.py` (overlapping `tiles_3x2`/`tiles_2x2` grids covering 100% of any frame aspect ratio) and fused `global_weight * global + (1 - global_weight) * max_tile` scoring (`src/retrieval.py`).
- Added `float16` embedding persistence (`src/index_store.py`) and upgraded `src/encoder.py` to `AutoModel`/`AutoProcessor` supporting CLIP and SigLIP (`padding="max_length"`, recording `logit_scale`/`logit_bias`).
- Added 3 automated Stage 2 failure/regression tests in `tests/test_stage2.py` (`8/8` tests passing).

## Checkpoint 1 (Stage 1 — Baseline)
- Added disk-persisted semantic video retrieval pipeline (`main.py`) using `openai/clip-vit-base-patch32` (`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`), `1.0 fps` sequential `grab`/`retrieve`, `unwrap_feature_tensor` for `transformers` 4.x/5.x, `Q05` prompt ablation, contact sheet fix, and 5 unit tests.

