# Semantic Video Retrieval — Stage 3

See [Stage 3 results, calibration and agent log](stage3/README.md). Search now applies rejection by default. Earlier benchmark figures below describe Stage 2.

Natural-language search over silent video archives using a two-step, disk-persisted vision–language embedding pipeline (`index` once, `search` separately in a new process).

> Original MP4 clips and dataset archives are kept outside this repository. Dataset attribution (MEVA, Kitware Inc. & IARPA, CC BY 4.0) is retained with the local clips per `CREDIT.txt`.  
> Earlier snapshots remain intact in git history: Stage 1 baseline (`0779fa7374a4ec44ea21bef406129b807daca782`), Stage 2 tiled SigLIP (`8abbf7b181cf3ce45a5457c21e17f3c741de12ad`).

## Setup

Tested on Python **3.12.0** (`11th Gen Intel Core i3-1115G4 @ 3.00GHz`, **2 physical / 4 logical cores**, `8.27 GB` RAM, `oneDNN=True`):

```bash
pip install -r requirements.txt
```

First run downloads `google/siglip-base-patch16-224` (~813 MB `safetensors`) into the local HF cache; subsequent runs work offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`).

## Usage (Required Interface — Unchanged)

Run both commands from the repository root with any unseen videos folder and queries JSON:

```bash
python main.py index --videos path/to/videos --out index
python main.py search --index index --queries path/to/queries.json --out answers.json
```

Default config: `--model google/siglip-base-patch16-224 --tiling tiles_3x2 --dtype float16 --global-weight 0.5 --fps 1.0` with **adaptive tile reuse** (`mean_thresh=1.5, block_thresh=6.0`), **compact metadata JSON**, and **auto physical-core thread count** (`2` threads on `i3-1115G4`).

Optional reproducibility commands:
```bash
# Disable adaptive cache for full 7-view encoding
python main.py index --videos path/to/videos --out index_full --no-adaptive-cache

# Reproduce Stage 1 CLIP ViT-B/32 config
python main.py index --videos path/to/videos --out index_s1 \
  --model openai/clip-vit-base-patch32 --tiling none --dtype float32 --center-crop --global-weight 1.0

# Optional ONNX Runtime export & FP32 / INT8 benchmark (text tower)
python scripts/export_siglip_onnx.py --tower text
python scripts/benchmark_onnx.py --index index_siglip_tiled --queries path/to/queries.json --out outputs/onnx_text_bench.json
```

`main.py search` reads `model_id` and `default_global_weight` from `index/metadata.json`, supporting schema `v1`, `v2`, and deduplicated `v3` indexes transparently.

---

## CPU Profiling & Optimization Results (Same `i3-1115G4` Machine)

### 1. Where the Time Actually Went (`outputs/profile_baseline.json`)
- **Hardware:** `11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz` (`2` physical / `4` logical cores, `8.27 GB` total RAM, `0.89–0.96 GB` free during runs).
- **Indexing bottleneck:** `encode_time_s = 516.3 s` / `537.9 s` (**96%** of total indexing; MP4 decode was only `19.7 s` = 3.6%).
- **Warm query bottleneck:** text encoding (`125–146 ms` = **97%**); tokenization is only **`2.75 ms`**, similarity + multi-view fusion over `1,680` views is **`10.6–14.9 ms`** (`~1 ms/query`).
- **PyTorch thread sweep:** `threads=1` (`168.6 ms` text, `419.9 ms/img` b8), `threads=2` (`146.2 ms` text, **`277.9 ms/img`** b8 best throughput), `threads=4` (`127.8 ms` text, `291.4 ms/img` b8).

### 2. Adaptive Tile Reuse + Deduplicated Schema v3 + Compact JSON (`outputs/opt_metrics.json`)
Static cameras repeat large unchanged regions across frames. Frame 0 always encodes all 7 views (preserving static objects like the backpack, fire hydrant, and drink dispensers 100%). Subsequent frames compare each view against the **last-encoded** `48×48` grayscale reference thumbnail using both `mean_abs_diff < 1.5` and **max `8×8` block diff `< 6.0`** (so tiny moving objects still trigger re-encoding) and store unchanged vectors once via `emb_row` pointers (`schema_version=3`).

| Pipeline | Encoded Views | Reused | Index Size | Index Time | RSS (end) | Fidelity vs Full Stage 2c |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 2c (Full `tiles_3x2`)** | `1,680` | `0%` | `3,139,767 B` (`3.14 MB`) | `537.93 s` | ~`1,196 MB` | Reference (`10/13` full + `1` partial) |
| **Optimized (`AdaptiveTileCache` + compact JSON)** | **`945`** | **`43.8%`** (`735`) | **`1,731,404 B` (`1.73 MB`)** | **`322.32 s`** | **`903.6 MB`** | **`13/13` same video, `12/13` exact** (`Q09: 45s→44s`), `reused_cos_mean = 0.9933` |

*(Index breakdown: `embeddings.npy` FP16 = `1,451,648 B`, compact `metadata.json` = `279,756 B` vs `598,042 B` pretty-printed. Cache check overhead = `3.03 s` (<1%). Note: FP16 embedding storage is separate from INT8 model weight quantization below.)*

### 3. ONNX Runtime FP32 vs Dynamic INT8 Benchmark (`outputs/onnx_text_*.json`, `outputs/onnx_vision_bench.json`)

| Tower & Runtime | Threads | Size | Warm E2E Single Median (p95) | Min Cos vs PyTorch | Batch-vs-Single Drift | Same Vid / Exact Top-1 | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Text PyTorch FP32 | `2` | ~441 MB | `123.5 ms` (`140.0 ms`) | `1.000000` | `1.79e-07` | `13/13` / `13/13` | Portable default |
| **Text ONNX FP32** | **`2`** | `441.3 MB` | **`96.76 ms`** (`117.54 ms`) | **`1.000000`** | **`0.0`** | **`13/13` / `13/13`** | **Best zero-drift ONNX** |
| Text ONNX INT8 (per-tensor) | `2` | `111.1 MB` | `55.58 ms` (`68.18 ms`) | `0.913773` | `0.0488` | `13/13` / `6/13` (`Q05` regressed!) | **Rejected (accuracy drift)** |
| Text ONNX INT8 (per-tensor) | `4` | `111.1 MB` | `118.07 ms` (`222.23 ms`) | `0.913773` | `0.0488` | `13/13` / `6/13` | **Rejected (2.1× hyperthread slowdown!)** |
| Text ONNX INT8 (per-channel, `MatMul`) | `2` | `185.4 MB` | **`55.95 ms`** (`64.88 ms`) | `0.920934` | `0.0739`* | **`13/13` / `10/13`** (`Q05` kept!) | Optional fast mode (`batch=1` only)* |
| Vision ONNX FP32 (`b=8`) | `4` (`2`) | `371.8 MB` | `290.5 ms/img` (`323.2 ms/img`) | `1.000000` | — | — | Parity w/ PyTorch `277.9 ms/img` (not adopted) |

*\*Dynamic activation quantization computes scale over the full batch tensor, creating batch-vs-single variance unless run at `batch=1`. Keeping the default CLI on PyTorch avoids requiring evaluators to export 441 MB `.onnx` files while `scripts/export_siglip_onnx.py` + `scripts/benchmark_onnx.py` reproduce every measurement.*

### 4. Honest Status Against Aspirational Targets (Same `i3-1115G4`, Same `SigLIP-B/16-224`)
- **Index size `< 2.0 MB`:** ✅ **`1.73 MB`** (down **`44.9%`** from `3.14 MB`).
- **Preserve `>= 10/13` accuracy:** ✅ **`10/13` full + `1` partial (`Q12`)**, `13/13` same video, `12/13` exact timestamps.
- **Indexing time `< 150 s`:** ❌ **`322.32 s`** (down **`40.1%`** / `1.67×` faster from `537.93 s`). `SigLIP-B/16-224` (`196` patches/view) on 2 physical cores cannot reach `< 150 s` without changing to a weaker model, aggressive frame skipping, or vision INT8 quantization.
- **Warm query latency `< 30 ms`:** ❌ **`96.76 ms` (zero-drift ONNX FP32)** / **`55.95 ms` (per-channel INT8)** — `SigLIP`'s `768`-d text tower is ~2.5–3× heavier than `CLIP ViT-B/32` on 2 physical cores.
- **Remaining misses (`Q11`, `Q12` partial, `Q13`, plus `Q05` chronology):** Deferred cleanly to Stage 4 (temporal transitions & motion/pose verification) to keep RAM usage safe on `~0.9 GB` free memory and avoid bloating this checkpoint with heavy detector/pose models.

---

## Stage 2 Ablation & Visual Evidence Summary (`V1–V4`, `Q01–Q13`)

| Config | Model (HF SHA) | Views | Index Size | Index Time | Visually Right |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Stage 1 Frozen** | `CLIP ViT-B/32` (`3d74acf9`) `CC` | `240` (`f32`) | `519 KB` | `57.09 s` | `7/13` genuine (`8/13` incl. `Q07`*) |
| **Stage 2a** | `CLIP ViT-B/32` NoCrop + `3×2` | `1,680` (`f16`) | `2.28 MB` | `184.23 s` | Fixed `Q08`, **regressed `Q01`/`Q04`** |
| **Stage 2b** | `SigLIP-B/16-224` (`7fd15f06`) global | `240` (`f16`) | `450 KB` | `86.75 s` | Fixed `Q08`, **regressed `Q06`** |
| **Stage 2c** | `SigLIP-B/16-224` + `3×2` (`w=0.5`) | `1,680` (`f16`) | `3.14 MB` | `537.93 s` | **`10/13` full + `1` partial (`Q12`)** |
| **Stage 2 Opt (Current)** | `SigLIP-B/16-224` + `3×2` + cache | **`945` / `1,680` (`f16`)** | **`1.73 MB`** | **`322.32 s`** | **`10/13` full + `1` partial (`Q12`)** |

![Stage 2 Focus Comparison](outputs/stage2_focus_comparison.png)

Full 13-query comparison: [outputs/stage2_comparison_sheet.png](outputs/stage2_comparison_sheet.png) · Optimized answers: [outputs/opt_answers.json](outputs/opt_answers.json) · Stage 2c answers: [outputs/stage2_answers.json](outputs/stage2_answers.json) · Frozen baseline: [outputs/stage2_baseline_answers.json](outputs/stage2_baseline_answers.json).

## Verification

```bash
python -m unittest discover -s tests -v
```

`10/10` unit tests pass (`tests/test_retrieval_core.py`, `tests/test_stage2.py`, `tests/test_optimization.py`), covering query validation, `transformers` 4.x/5.x output unwrapping, `CenterCrop` 43.75% width drop vs 100% tile coverage, multi-view fusion rescuing `Q08`, `float16` precision, `AdaptiveTileCache` static preservation + small-motion triggering, and schema-v3 `emb_row` round-trip + invalid-pointer rejection.

See [CHANGELOG.md](CHANGELOG.md) and [AGENT_LOG.md](AGENT_LOG.md).

