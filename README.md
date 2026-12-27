# Semantic Video Retrieval

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10%2Bcpu-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.3.0-FFD21E?logo=huggingface&logoColor=black)
![Tests](https://img.shields.io/badge/Unit%20Tests-20%2F20%20passing-16a34a)
![Hardware](https://img.shields.io/badge/Hardware-CPU--only%20(i3--1115G4)-475569)
![License / Data](https://img.shields.io/badge/Clips-External%20(MEVA%20CC%20BY%204.0)-0ea5e9)

A reproducible, CPU-friendly, natural-language video retrieval engine built across a five-part engineering progression (**Stage 0 → Stage 4**). It separates offline **indexing** from online **search**, preserves wide-angle small objects with overlapping multi-scale tiling, rejects absent/near-match **negative queries** via calibrated VLM log-odds verification, resolves explicit **before/after temporal ordering** across frames, and accelerates repeated/unseen-query verification by **`5.81×`** end-to-end (`7.83×` verify median) using frame-keyed visual-token LRU caching.

> **Evaluation snapshot:** All original MP4 clips, dataset archives, private preview frames, ONNX exports, and model weights remain outside this repository.  
> **Submitted Stage 4 engineering checkpoint:** `549e77cde1862d77eced4c28d931bc579c835a98` (branch `stage4-final`).  
> **Concise ≤2-page technical report:** [REPORT.md](REPORT.md) · **Decision & verification log:** [AGENT_LOG.md](AGENT_LOG.md) · **History:** [CHANGELOG.md](CHANGELOG.md)

---

## Table of Contents

- [System Architecture](#system-architecture)
- [At-a-Glance Stage Progression](#at-a-glance-stage-progression)
- [Quick Start & CLI Contract](#quick-start--cli-contract)
- [Stage-by-Stage Engineering Walkthrough](#stage-by-stage-engineering-walkthrough)
  - [Stage 0 — Research Foundations](#stage-0--research-foundations)
  - [Stage 1 — CLIP Baseline & Prompt Ablation](#stage-1--clip-baseline--prompt-ablation)
  - [Stage 2 — Small Objects, Aspect Ratio & SigLIP Upgrade](#stage-2--small-objects-aspect-ratio--siglip-upgrade)
  - [Stage 2.1 — CPU Profiling, Adaptive Tile Cache & ONNX Benchmarks](#stage-21--cpu-profiling-adaptive-tile-cache--onnx-benchmarks)
  - [Stage 3 — Negative Queries & Calibrated VLM Verification](#stage-3--negative-queries--calibrated-vlm-verification)
  - [Stage 4 — Temporal Event-Order Reasoning & Vision-Token Caching](#stage-4--temporal-event-order-reasoning--vision-token-caching)
- [Research References & Citations](#research-references--citations)
- [Repository Structure](#repository-structure)
- [Testing & Verification](#testing--verification)
- [Known Limitations & Future Work](#known-limitations--future-work)
- [Attribution & Data Policy](#attribution--data-policy)

---

## System Architecture

Two-phase execution keeps peak memory under **~1.57 GB RSS** on an `8.27 GB` RAM CPU laptop: Phase 1 retrieves and temporally ranks candidates over persisted FP16 embeddings, frees the embedding encoder from RAM (`gc.collect()`), and only then loads Phase 2 (`SmolVLM-256M-Instruct`) to verify candidate `640×360` JPEG previews.

```mermaid
flowchart LR
    subgraph IDX["Offline Indexing (main.py index)"]
        V["MP4 Videos\n(V1-V4, 30 fps)"] --> S["Single-Pass Sampling\ngrab/retrieve @ 1.0 fps"]
        S --> P["Save 640x360 Q75\nJPEG Previews"]
        S --> T["Multi-Scale Tiling\nglobal + 3x2 overlapping"]
        T --> C["AdaptiveTileCache\n48x48 gray ref check"]
        C -->|"changed views only\n(945 / 1,680)"| E["SigLIP-B/16-224\nImage Encoder"]
        E --> D["Disk Index (schema v3)\nembeddings.npy (FP16)\nmetadata.json + previews/"]
        C -.->|"reuse emb_row\n(43.75% skipped)"| D
    end

    subgraph SRC["Online Search (main.py search)"]
        Q["Natural-Language\nQueries (JSON)"] --> TP["Temporal Parser\n(after / after_gone / before)"]
        TP --> TE["SigLIP Text Encoder\n(fresh per query)"]
        D --> SIM["Exact Cosine Matmul\n+ Multi-View Fusion\n(w=0.5 global + 0.5 max_tile)"]
        TE --> SIM
        SIM --> TS["Temporal Order Scorer\narchive z-score, min_gap=1s\nclipped sat [-2.5, 1.5]"]
        TS -->|"del SigLIP; gc.collect()"| VC["VisionFeatureCache\nFP16 [1,64,576] LRU\nkeyed by (video_id, frame_idx)"]
        P -.-> VC
        VC --> VLM["SmolVLM-256M-Instruct\nSingle-Pass Yes/No Log-Odds\n(neutral prompt, tau=-3.95)"]
        VLM --> OUT["answers.json\nFOUND (5 keys) /\nNOT_FOUND (2 keys)"]
    end
```

---

## At-a-Glance Stage Progression

| Stage | Commit SHA | Core Addition | Index Build / Size | Headline Measured Result |
| :--- | :--- | :--- | :--- | :--- |
| **0 — Research** | — | Read CLIP paper & supporting guides | — | Mapped dual-encoder, zero-shot prompting & bag-of-words limits to Stages 1–4. |
| **1 — Baseline** | `0779fa7` | `CLIP ViT-B/32`, `1.0 fps`, FP32 | `25.81 s` / `260 KB` (`V1–V2`, 120 frames) | `4/5` on `Q01–Q05`; `Q05` ablation exposed bag-of-words failure (`r: +0.646 → −0.490`). |
| **2 — Small Objects** | `8abbf7b` | `SigLIP-B/16-224` + `tiles_3x2` (`w=0.5`) + FP16 | `537.93 s` / `3.14 MB` (`V1–V4`, 240 frames) | Eliminated `43.75%` width crop loss; `Q01–Q13` improved from `7/13 → 10/13` full + `1` partial. |
| **2.1 — Opt Pass** | `8a9d5f7` | `AdaptiveTileCache(1.5, 6.0)` + schema `v3` dedup | **`322.32 s` / `1.73 MB`** (`945/1,680` encoded) | `−40.1%` build time, `−44.9%` vector+meta size; `13/13` same video; ONNX FP32/INT8 benchmarked. |
| **3 — Negatives** | `e70d84a` | `SmolVLM-256M` single-pass Yes/No log-odds (`τ*=-3.95`) | `+9.24 MB` previews (`10,967,050 B` total) | `CALIB (8)`: `6/6` TP, `2/2` TN (`BA 1.00`); `ALL 20`: `15/16` TP, `3/4` TN (`BA 0.844`); `SYN-6`: `4/6`. |
| **4 — Temporal + Speed** | `549e77c` | `src/temporal.py` + `VisionFeatureCache` (FP16 LRU) | `322.32 s` / `10,967,050 B` (`240` frames) | `Q23` fixed (`V4@15s → 44s`); `Q22` sharpened (`18s → 20s`); warm e2e **`5.81×` faster** (`2,263 → 389 ms`), `0/24` flips. |

---

## Quick Start & CLI Contract

### Environment & Installation
Tested on **Windows 11**, **Python 3.12.0**, `11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz` (2 physical / 4 logical cores, Tiger Lake AVX-512 VNNI), `8.27 GB` RAM, CPU-only (`torch 2.10.0+cpu`, `transformers 5.3.0`).

```bash
git clone https://github.com/anuragsinghmusics-wq/semantic-video-retrieval.git
cd semantic-video-retrieval
pip install -r requirements.txt
```

The first run caches `google/siglip-base-patch16-224` (`rev 7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`) and `HuggingFaceTB/SmolVLM-256M-Instruct` (`rev d039ab0d4b9311b617e8ffec1d06c8464364aeb3`) from Hugging Face. Subsequent runs work fully offline:

```bash
# Windows PowerShell
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
# Linux / macOS
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

### Required Interface (Unchanged Across All Checkpoints)

```bash
# 1. Build a persisted index + compact 640x360 Q75 JPEG previews once
python main.py index --videos path/to/videos --out index

# 2. Search in a separate process against any unseen queries.json
python main.py search --index index --queries path/to/queries.json --out answers.json
```

Legacy indexes (`schema_version` `1`, `2`, or `3` without `previews/`) remain compatible: `--verifier auto` logs a notice and falls back cleanly to `--verifier none`.

### Output Schema
- **Match (`FOUND`, exactly 5 keys):**
  ```json
  {"id": "Q23", "status": "FOUND", "video_id": "V4", "time_s": 44.0, "score": 0.060911}
  ```
- **Rejected / Absent (`NOT_FOUND`, exactly 2 keys):**
  ```json
  {"id": "Q14", "status": "NOT_FOUND"}
  ```

*(Scores in `answers.json` are raw multi-view fused cosine similarities in `[-1, 1]`, not calibrated probabilities. Full per-query `top_k`, `per_video_best`, `temporal`, and `verification` logs are written via `--diagnostics-out`.)*

### Key Optional Flags
| Command | Flag | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `index` | `--fps`, `--tiling`, `--dtype` | `1.0`, `tiles_3x2`, `float16` | Uniform sampling rate, multi-scale grid (`none` / `tiles_2x2` / `tiles_3x2`), vector storage precision |
| `index` | `--no-adaptive-cache`, `--cache-mean-thresh`, `--cache-block-thresh` | cache ON, `1.5`, `6.0` | Reference-thumbnail reuse thresholds (`48×48` grayscale, `8×8` block max diff) |
| `index` | `--no-previews`, `--preview-width` | previews ON, `640` | Compact JPEG previews stored inside `index/previews/` for pixel-level verification |
| `search` | `--no-temporal`, `--temporal-alpha`, `--temporal-min-gap` | ON, `0.20`, `1.0` | Enable/tune generalizable before/after clause scoring |
| `search` | `--verifier`, `--vlm-threshold` | `auto`, `-3.95` | `auto` / `vlm` / `none` and `CALIB`-selected Yes/No log-odds threshold |
| `search` | `--no-vlm-vision-cache`, `--vlm-cache-max-items` | cache ON, `256` | Toggle/bound frame-keyed FP16 projected visual-token LRU cache |
| `search` | `--threads`, `--diagnostics-out`, `--metrics-out` | physical cores (`2`) | CPU thread cap (prevents oversubscription) and structured output artifacts |

---

## Stage-by-Stage Engineering Walkthrough

### Stage 0 — Research Foundations
Before writing code, we reviewed the primary **CLIP** paper — Radford et al. (ICML 2021), *Learning Transferable Visual Models From Natural Language Supervision* (`radford21a.pdf`) — alongside four supporting guides (OpenAI, GeeksforGeeks, OpenCV, and Hugging Face). Key concepts directly shaped the engineering roadmap:

| CLIP Paper Concept | How It Shaped This System |
| :--- | :--- |
| **Dual-encoder shared embedding space & cosine similarity** | Enabled offline **index once → search separately** (`embeddings.npy` persisted on disk) using L2-normalized dot products. |
| **Symmetric InfoNCE / contrastive training** | Explains why cosine similarities lie in a narrow band (e.g. `0.22–0.33` in CLIP; `−0.05–0.16` in SigLIP) and why **raw score thresholds cannot separate hard negatives** (Stage 3). |
| **Zero-shot natural-language transfer** | Enabled arbitrary unseen queries without task-specific training data or hardcoded class lists. |
| **Spatial & compositional / bag-of-words weaknesses** | Predicted `CLIPProcessor` center-crop losses on wide CCTV scenes (Stage 2) and inability to enforce `"after the bus and bicycle are gone"` chronology (Stages 1 & 4). |
| **Text-image resolution & fine-grained limits** | Motivated overlapping `3×2` tiling, upgrading to patch-16 `SigLIP-B/16-224` (Stage 2), and adding a generative VLM verifier for negative rejection (Stage 3). |

---

### Stage 1 — CLIP Baseline & Prompt Ablation
**Commit:** `0779fa7374a4ec44ea21bef406129b807daca782` · **Artifacts:** [outputs/answers.json](outputs/answers.json) · [outputs/metrics.json](outputs/metrics.json) · [outputs/q05_ablation.json](outputs/q05_ablation.json)

- **Model & Pipeline:** `openai/clip-vit-base-patch32` (`rev 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, `512`-d, `float32`), single-pass sequential `cv2.VideoCapture` `grab()`/`retrieve()` at `1.0 fps` using monotonic `CAP_PROP_POS_MSEC` timestamps (`max_pos_msec_drift_s = 0.0000 s`).
- **Transformers 4.x/5.x compatibility bug caught:** `inspect.getsource(CLIPModel.get_image_features)` revealed `transformers 5.3.0` returns `BaseModelOutputWithPooling` (projected embedding in `.pooler_output`), not a raw tensor. Added `unwrap_feature_tensor()` in [src/encoder.py](src/encoder.py) with unit test coverage.
- **Performance (`V1–V2`, 120 frames, 3,600 decoded, CPU):** Build time `25.81 s` (`260,194 B`), index load `0.0191 s`, warm single-query median `47.32 ms`, batch-5 median `66.02 ms`, matmul-only `0.0391 ms`.
- **Visual Check (`Q01–Q05`):** **`4/5` correct** (`Q01 @ V1 47.0s`, `Q02 @ V2 20.0s`, `Q03 @ V2 34.0s`, `Q04 @ V1 11.0s`). **`Q05`** (*"pedestrian walking left after the bus and bicycle are gone"*) failed to **`V2 @ 19.0s`** (the bus!).
- **Diagnostic `Q05` Ablation (`outputs/q05_ablation.json`):**

| Prompt Variant | Top-1 Timestamp | Cosine Score | Corr. with `bus_only` |
| :--- | :---: | :---: | :---: |
| Original `Q05` (with `"after the bus and bicycle are gone"`) | `V2 @ 19.0s` ❌ | `0.2220` | **`+0.6461`** |
| Without temporal/negation clause | `V2 @ 52.0s` ✅ | `0.2027` | **`−0.4896`** |
| Simple pedestrian description | `V2 @ 52.0s` ✅ | `0.3061` | `−0.5495` |
| `bus_only` | `V2 @ 18.0s` | `0.3212` | `+1.0000` |
| `bike_only` | `V2 @ 34.0s` | `0.3094` | `−0.3821` |

This proved CLIP embeds negated/past-tense nouns (*"bus"*, *"bicycle"*) as positive visual concepts — motivating Stage 4's explicit temporal decomposition.

<details>
<summary>View Stage 1 Contact Sheet (<code>outputs/contact_sheet.png</code>)</summary>

![Stage 1 Contact Sheet](outputs/contact_sheet.png)
</details>

---

### Stage 2 — Small Objects, Aspect Ratio & SigLIP Upgrade
**Commit:** `8abbf7b181cf3ce45a5457c21e17f3c741de12ad` · **Artifacts:** [outputs/stage2_baseline_metrics.json](outputs/stage2_baseline_metrics.json) · [outputs/stage2_metrics.json](outputs/stage2_metrics.json) · [outputs/stage2_siglip_tiled_metrics.json](outputs/stage2_siglip_tiled_metrics.json)

First, we ran the **frozen Stage 1 baseline** on all 4 videos (`V1–V4`, 240 frames, `Q01–Q13`): build `57.09 s` (`519,295 B`), warm query `66.31 ms`, **`7/13` genuinely correct** (appearing `8/13` only because `Q07`'s fire hydrant was cropped out!).

- **Root Cause Found:** `CLIPProcessor`'s default `CenterCrop` on `1920×1080` frames drops **`43.75%` of the image width** (`x < 420` and `x ≥ 1500`), completely deleting `V2`'s left-edge red hydrant (`Q07`) and slicing `V3`'s bleachers/drinks table (`Q08`, `Q12`) and `V1`'s left wall sign (`Q15`).
- **Controlled Upgrades (`src/tiling.py` + `src/encoder.py` + `src/index_store.py`):**
  1. **Multi-scale overlapping tiling (`tiles_3x2`):** 1 full-frame global view (center-crop disabled) + 6 overlapping square tiles covering 100% of any aspect ratio; fused score `0.5 × cos(q, global) + 0.5 × max_tile cos(q, tile)`. *(Pure `max_tile` with `w=0.0` regressed `Q08` to `V4`, so `w=0.5` was retained.)*
  2. **Backbone upgrade:** `google/siglip-base-patch16-224` (`rev 7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`, `768`-d, sigmoid loss, **`padding="max_length"` at `64` tokens** verified via model config).
  3. **FP16 embedding storage:** Halved embedding file size with negligible cosine error (`test_fp16_storage_halves_size_with_tiny_cosine_error`).
- **Measured Comparison on `V1–V4` / `Q01–Q13`:**

| Configuration | Views | Index Time | Index Size | Warm Query Med | Visual Result (`Q01–Q13`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Stage 1 `CLIP B/32` (center-cropped) | `240` | `57.09 s` | `519 KB` | `66.31 ms` | `7/13` genuine (`Q07` cropped!) |
| `CLIP B/32` + `tiles_3x2` + FP16 | `1,680` | `184.23 s` | `2.28 MB` | — | Intermediate ablation |
| `SigLIP-B/16-224` + `tiles_3x2` + FP16 | `1,680` | `537.93 s` | `3.14 MB` | `119.05 ms` | **`10/13` full + `1` partial (`Q12`)**, 0 regressions |

<details>
<summary>View Stage 2 Side-by-Side Comparison Sheet (<code>outputs/stage2_comparison_sheet.png</code>)</summary>

![Stage 2 Comparison Sheet](outputs/stage2_comparison_sheet.png)
</details>

---

### Stage 2.1 — CPU Profiling, Adaptive Tile Cache & ONNX Benchmarks
**Commit:** `8a9d5f77c842c0bc2a3b0f20e20649ca400af29f` · **Artifacts:** [outputs/opt_metrics.json](outputs/opt_metrics.json) · [outputs/onnx_text_bench.json](outputs/onnx_text_bench.json) · [outputs/onnx_text_pc_bench.json](outputs/onnx_text_pc_bench.json) · [outputs/onnx_vision_bench.json](outputs/onnx_vision_bench.json)

Profiling `i3-1115G4` (2 physical / 4 logical cores) showed CPU oversubscription at default threads and massive redundant encoding on static CCTV tiles.

- **Adopted — `AdaptiveTileCache` (`src/adaptive_cache.py`) + Schema `v3` Row Deduplication:**
  - Compares each `48×48` grayscale tile against its **last encoded** reference thumbnail (preventing gradual drift) using both global mean diff (`< 1.5`) and `8×8` block max diff (`< 6.0`, preserving small moving objects).
  - Result: **`945 / 1,680` unique views encoded (`43.75%` reused)**, build time **`537.93 s → 322.32 s` (`−40.1%`)**, vectors+metadata **`3.14 MB → 1.73 MB` (`1,731,404 B`, `−44.9%`)**, **`13/13` same video** (`12/13` exact timestamp; `Q09: 45s → 44s`), end RSS `903.6 MB`.
  - Default PyTorch threads pinned to physical cores (`2`).
- **Benchmarked — ONNX Runtime Text & Vision (`scripts/export_siglip_onnx.py`, `scripts/benchmark_onnx.py`):**

| Text Encoder Runtime (`t=2`, `Q01–Q13`) | Size | Single Med / p95 | Min Cos vs PT | Exact Top-1 | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| PyTorch FP32 (baseline, `t=2`) | — | `123.52 ms` / `140.03 ms` | `1.0000` | `13/13` | Retained default (zero extra runtime dep) |
| ONNX Runtime FP32 (`t=2`) | `441.3 MB` | `96.76 ms` / `117.54 ms` | **`1.0000`** | **`13/13`** | Verified exact parity (`batch_vs_single = 0.0`) |
| ONNX Per-Channel INT8 (`t=2`) | `185.4 MB` | `55.95 ms` / `64.88 ms` | `0.9209` | `10/13` | Documented caveat (`batch_vs_single = 0.0739`) |
| ONNX Per-Tensor INT8 (`t=2` / `t=4`) | `111.1 MB` | `55.58 ms` / **`118.07 ms`** | `0.9138` | **`6/13`** | **Rejected** (`Q05: 50s→35s`, `2.1×` slower at `t=4`) |

`vision_fp32.onnx` (`290.53 ms/img` at `t=4`, `323.19 ms/img` at `t=2`) offered no material gain over PyTorch oneDNN, so PyTorch remained the indexing default.

---

### Stage 3 — Negative Queries & Calibrated VLM Verification
**Commit:** `e70d84a22ac4208b30175e52554ac3f24d11511f` · **Artifacts:** [outputs/stage3_evaluation.json](outputs/stage3_evaluation.json) · [outputs/stage3_metrics.json](outputs/stage3_metrics.json) · [outputs/stage3_vlm_syn_check.json](outputs/stage3_vlm_syn_check.json)

Running the frozen Stage 2.1 retriever on `Q01–Q20` (`16` visually verified `FOUND`, `4` hard negatives `Q14, Q16, Q18, Q20`) revealed that **every hard negative outscored genuine small-object positives**:
- Hard negatives: `Q14 = 0.1049` (cyclist in gym), `Q16 = 0.1002` (yellow school bus vs white coach bus), `Q18 = 0.0837` (yellow helmet in hallway), `Q20 = 0.0566` (red bike in waiting room).
- Genuine positives: `Q06 = 0.0103` (camo backpack), `Q19 = 0.0547` (exchange across snack table), `Q07 = 0.0767` (fire hydrant), `Q08 = 0.0794` (silver dispensers), `Q17 = 0.0819` (handbag on bench).

- **Two-Phase Solution (`src/verifier.py`):** Frees SigLIP (`del encoder.model, encoder; gc.collect()`), loads `HuggingFaceTB/SmolVLM-256M-Instruct` (`do_image_splitting=False`, `float32`), and runs a **single forward pass** (no autoregressive decoding!) to compute:
  $$\text{log-odds} = \operatorname{logsumexp}(\text{logit}[\text{"Yes"},\text{"yes"}]) - \operatorname{logsumexp}(\text{logit}[\text{"No"},\text{"no"}])$$
  on the neutral query-preserving prompt: `"Is there {query_without_leading_verb} in this image? Answer Yes or No."`
- **Pre-Registered Calibration Split (zero held-out peeking):**
  - `CALIB (8)`: `Q01, Q02, Q04, Q06, Q08, Q09` (`POS`) + `Q14, Q16` (`NEG`) → optimal band `[-4.30, -3.60]` → midpoint **`τ* = -3.95`**.
  - `HELD-OUT (12)`: `Q03, Q05, Q07, Q10, Q11, Q12, Q13, Q15, Q17, Q19` (`POS`) + `Q18, Q20` (`NEG`).

| Verifier | `CALIB (8)` | `HELD-OUT (12)` | `ALL PORTAL (20)` | `SYN-6` Unseen Neg |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (no rejection) | TP `6/6`, TN `0/2` (`BA 0.500`) | TP `10/10`, TN `0/2` (`BA 0.500`) | TP `16/16`, TN `0/4` (`BA 0.500`) | TN `0/6` |
| Raw SigLIP threshold (`τ = 0.12`) | TP `3/6`, TN `2/2` (`BA 0.750`) | TP `3/10`, TN `2/2` (`BA 0.650`) | TP `6/16`, TN `4/4` (`BA 0.688`) | — |
| 3-rule decomposed SigLIP *(ablation)* | TP `4/6`, TN `2/2` (`BA 0.833`) | TP `8/10`, TN `2/2` (`BA 0.900`) | TP `12/16`, TN `4/4` | TN `2/6` |
| **`SmolVLM-256M` (`τ* = -3.95`)** | **TP `6/6`, TN `2/2` (`BA 1.000`)** | **TP `9/10` (`7/7` aligned*), TN `1/2` (`BA 0.700`)** | **TP `15/16`, TN `3/4`, `F1 0.938`, `BA 0.844`** | **TN `4/6` (`66.7%`)** |

*\*On the 3 held-out Stage-2-misaligned frames (`Q11`, `Q12`, `Q13`), `SmolVLM` correctly rejected seated `Q13 @ V4 0.0s` (`−5.0907`). Absent `Q18` (`−3.1703`, tiny yellow helmet) slipped past `τ* = −3.95` and was **intentionally not re-tuned**. An earlier strict prompt biased `SmolVLM` toward `"No"` (`outputs/stage3_vlm_probe.json`) and was rejected.*

<details>
<summary>View Stage 3 Verification Sheet (<code>outputs/stage3_contact_sheet.png</code>)</summary>

![Stage 3 Contact Sheet](outputs/stage3_contact_sheet.png)
</details>

---

### Stage 4 — Temporal Event-Order Reasoning & Vision-Token Caching
**Commit:** `549e77cde1862d77eced4c28d931bc579c835a98` (`stage4-final`) · **Report:** [REPORT.md](REPORT.md) · **Artifacts:** [outputs/stage4_answers.json](outputs/stage4_answers.json) · [outputs/stage4_benchmark.json](outputs/stage4_benchmark.json)

#### 1. Generalizable Event-Order Scoring (`src/temporal.py`)
`parse_temporal_query()` decomposes English ordering syntax (`After/Before <anchor>, <event>`, `<event> after <anchors> are gone`, `<event> after <anchor>` with deictic `"there"` → destination NP resolution, and `<event> before <anchor>`) while passing all non-temporal queries (`20/24`) through untouched. Zero query IDs, video IDs, timestamps, or dataset keywords exist in code.

Using only pre-indexed SigLIP embeddings (no extra video decode), `compute_temporal_satisfaction()` z-scores each anchor **archive-wide** (avoiding artificial peaks in videos lacking the anchor), enforces strict per-video time masks (`t_j ≤ t_i − 1.0 s` for `after`/`after_gone`; `t_j ≥ t_i + 1.0 s` for `before`), combines multiple anchors via logical `min`, and adds `α · clip(sat, −2.5, 1.5) · std(S_ev)` (`α = 0.20`). Clipping `sat` prevents cross-video hijacking (caught at `α = 0.50`, where `V4`'s constant blue shirt overrode `V3` on `Q24`).

| Query | Relation & Parsed Anchor(s) | Frozen Stage 3 (`e70d84a`) | Stage 4 Final (`α = 0.20`) | Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **Q05** | `after_gone`: `['the bus', 'bicycle']` | `V2 @ 50.0s` (unchecked) | `V2 @ 50.0s` (`anchor@19s`, `VLM=−0.05`) | Chronology explicitly verified (`bus@19s`, `bike@31s`) |
| **Q21** | `none` (spatial left of red SUV) | `V2 @ 51.0s` | `V2 @ 51.0s` (`VLM=+2.99`) | Correct pedestrian left of red SUV |
| **Q22** | `before`: `['the cyclist']` | `V2 @ 18.0s` (front edge) | **`V2 @ 20.0s`** (`anchor@34s`, `VLM=−1.05`) | Bus dead-center blocking orange lift before cyclist |
| **Q23** | `after`: `['bending down over a black bag']` | **`V4 @ 15.0s` ❌** (pre-bend) | **`V4 @ 44.0s`** (`anchor@35s`, `VLM=−1.93`) | **Fixed:** upright w/ bag on shoulder after `27–35s` bend |
| **Q24** | `after`: `['someone in light blue at the drinks table']` | `V3 @ 46.0s` | `V3 @ 46.0s` (`anchor@42s`, `VLM=+1.32`) | Valid order (`42s < 46s`); `52–53s` mid-floor is `top_k` #2–#3 |

All 24 public queries (`Q01–Q24`) output **`20 FOUND`, `4 NOT_FOUND`** (`Q13, Q14, Q16, Q20`), with zero regressions on `Q01–Q20`.

#### 2. Repeated-Search Bottleneck Optimization (`src/verifier.py`)
Profiling a `1,904.7 ms` `SmolVLM-256M` forward pass showed **`vision_model` consumed `1,649.3 ms` (`86.6%`)** vs. `connector` `7.2 ms`, `text_model` `204.8 ms`, and `lm_head` `37.6 ms`.

- **Adopted — `VisionFeatureCache`:** Caches projected visual tokens `[1, 64, 576]` in **FP16 (`73,728 B`/frame, LRU cap `256`)**, keyed **strictly by `(video_id, frame_idx)`** — **never by query text or answer**. Every query's SigLIP text embedding, cosine matmul, temporal scoring, and SmolVLM language-model pass execute **completely fresh**, so brand-new unseen queries hitting cached frames receive the full speedup. Also caught `transformers 5.3.0`'s `BaseModelOutput` wrapper from `Idefics3Model.get_image_features()` and unwrapped it cleanly via `_unwrap_vision_hidden_states()`.
- **Rejected — Dynamic INT8 (`quantize_dynamic`):** `text_only` was slower (`2,076.1 ms` vs `1,948.4 ms`) and flipped `Q14, Q16, Q20`; `vision_only` gave `1.15×` and flipped `Q14`; `both` gave `1.49×` and flipped `Q14, Q16, Q20` (`max_abs_diff = 8.617`).

**Controlled Benchmark (`outputs/stage4_benchmark.json`, `i3-1115G4`, `threads=2`, `240` frames / `10,967,050 B` index, `322.32 s` build, `1` warm-up + `3` timed passes, `n=72` individual queries/arm):**

| Metric | Baseline (cache OFF) | Final (vision cache ON) | Speedup / Change |
| :--- | :---: | :---: | :---: |
| Cold subprocess wall (`process_s`) | `63.49 s` (`51.86 s`) | **`57.17 s` (`45.79 s`)** | **`−6.07 s`** (`4` intra-batch hits) |
| Warm retrieval (shared, fresh SigLIP text) | med `112.48 ms` / p95 `201.92 ms` | med `112.48 ms` / p95 `201.92 ms` | Identical (`3.06–3.13 s`/pass) |
| Warm verify (`SmolVLM-256M`) | med `2,134.79 ms` / p95 `2,285.57 ms` | **med `272.64 ms` / p95 `347.70 ms`** | **`7.83×` median** (`6.5–7.2 s`/pass) |
| **Warm end-to-end per query** | med `2,262.68 ms` / p95 `2,444.64 ms` | **med `389.41 ms` / p95 `518.66 ms`** | **`5.81×` med / `4.71×` p95** |
| Parity vs. uncached FP32 | — | `max_abs = 0.00141`, `mean = 0.000607` | **`0 / 24` decision flips** |
| Cache memory disclosed | `0 B` | `1,474,560 B` (`20` unique frames) | `72/72` warm vision hits; `0` query caching |

![Stage 4 Visual Check: Q21–Q24 + Before/After & Failure Cases](outputs/stage4_contact_sheet.png)

*(A follow-up non-destructive ablation also tested general-purpose optical-flow/state-transition reranking and independent color sub-queries on `PORTAL-24`, `FRESH-20`, and `SYN-6`. All candidates were rejected — motion cues failed to move `Q11` rank #20 / `Q12` / `Q13`, SmolVLM color sub-queries dropped `Q07/Q08/Q09` recall, and SigLIP color deficit `> 0.05` showed zero gain on `FRESH-20` and `SYN-6` despite appearing to catch `Q18` by `0.003` — so `549e77c` was retained.)*

---

## Research References & Citations

### Primary Research Paper (Stage 0)
1. **Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021).** *Learning Transferable Visual Models From Natural Language Supervision.* Proceedings of the 38th International Conference on Machine Learning (ICML), PMLR 139.
   - Paper PDF: https://proceedings.mlr.press/v139/radford21a/radford21a.pdf
   - Official Code: https://github.com/OpenAI/CLIP

### Supporting Stage 0 Reading Material
- OpenAI — *CLIP: Connecting text and images*: https://openai.com/index/clip/
- GeeksforGeeks — *CLIP (Contrastive Language-Image Pretraining)*: https://www.geeksforgeeks.org/deep-learning/clip-contrastive-language-image-pretraining/
- OpenCV — *Introduction to CLIP*: https://opencv.org/blog/clip/
- Hugging Face Computer Vision Course — *CLIP and Relatives*: https://huggingface.co/learn/computer-vision-course/en/unit4/multimodal-models/clip-and-relatives/clip

### Additional Models Used in Later Stages
2. **Zhai et al. (2023).** *Sigmoid Loss for Language Image Pre-Training (SigLIP).* IEEE/CVF International Conference on Computer Vision (ICCV), 2023.
   - arXiv: https://arxiv.org/abs/2303.15343
   - CVF Open Access: https://openaccess.thecvf.com/content/ICCV2023/html/Zhai_Sigmoid_Loss_for_Language_Image_Pre-Training_ICCV_2023_paper.html
   - Weights used: `google/siglip-base-patch16-224` (`rev 7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`)
3. **Marafioti et al. / Hugging Face (2025).** *SmolVLM: Redefining small and efficient multimodal models.*
   - arXiv: https://arxiv.org/abs/2504.05299
   - Weights used: `HuggingFaceTB/SmolVLM-256M-Instruct` (`rev d039ab0d4b9311b617e8ffec1d06c8464364aeb3`)

### BibTeX
```bibtex
@inproceedings{radford2021learning,
  title     = {Learning Transferable Visual Models From Natural Language Supervision},
  author    = {Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and Krueger, Gretchen and Sutskever, Ilya},
  booktitle = {Proceedings of the 38th International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {139},
  year      = {2021},
  url       = {https://proceedings.mlr.press/v139/radford21a/radford21a.pdf}
}

@inproceedings{zhai2023sigmoid,
  title     = {Sigmoid Loss for Language Image Pre-Training},
  author    = {Zhai, Xiaohua and others},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2023},
  url       = {https://arxiv.org/abs/2303.15343}
}

@article{marafioti2025smolvlm,
  title   = {SmolVLM: Redefining small and efficient multimodal models},
  author  = {Marafioti, Andr{\'e}s and others},
  journal = {arXiv preprint arXiv:2504.05299},
  year    = {2025},
  url     = {https://arxiv.org/abs/2504.05299}
}
```

---

## Repository Structure

```text
semantic-video-retrieval/
├── main.py                        # CLI entry point (index & search; unchanged contract)
├── requirements.txt               # Python dependencies
├── REPORT.md                      # Concise <=2-page Checkpoint 4 technical report
├── AGENT_LOG.md                   # AI verification log (accepted, changed, rejected decisions)
├── CHANGELOG.md                   # Stage-by-stage checkpoint changelog
├── src/
│   ├── video_io.py                # Single-pass grab/retrieve sampler with monotonic timestamps
│   ├── tiling.py                  # Aspect-preserving global + overlapping 3x2/2x3 tiling
│   ├── adaptive_cache.py          # 48x48 reference-thumbnail tile reuse cache
│   ├── encoder.py                 # CLIP / SigLIP wrapper (transformers 4.x/5.x compatible)
│   ├── index_store.py             # Disk persistence (schema v1/v2/v3, FP16/FP32)
│   ├── retrieval.py               # Query validation, L2-norm cosine ranking, multi-view fusion
│   ├── temporal.py                # English clause parser & archive-z-scored temporal scoring
│   └── verifier.py                # SmolVLM-256M Yes/No log-odds + FP16 VisionFeatureCache
├── scripts/
│   ├── benchmark_stage4.py        # Controlled cold + 3-pass warm repeated-search benchmark
│   ├── make_stage4_sheet.py       # Stage 4 visual comparison & failure-case contact sheet
│   ├── evaluate_stage3.py         # Pre-registered CALIB vs HELD-OUT evaluation script
│   ├── make_stage3_sheet.py       # Stage 3 decision contact sheet generator
│   ├── export_siglip_onnx.py      # Optional ONNX FP32/INT8 exporter (Stage 2.1)
│   ├── benchmark_onnx.py          # Optional ONNX Runtime benchmark (Stage 2.1)
│   ├── run_stage2_ablation.py     # Tiling / global-weight ablation runner
│   ├── make_comparison_sheet.py   # Stage 2 before/after sheet generator
│   ├── make_contact_sheet.py      # Stage 1 contact sheet generator
│   └── analyze_results.py         # Stage 1 diagnostics & Q05 prompt ablation
├── tests/
│   ├── test_retrieval_core.py     # Schema validation, normalization, timestamp & wrapper tests
│   ├── test_stage2.py             # Tiling coverage, FP16 error bound, multi-view fusion tests
│   ├── test_optimization.py       # AdaptiveTileCache & schema v3 pointer validation tests
│   ├── test_stage3.py             # Neutral prompt, log-odds, preview aspect & schema tests
│   └── test_stage4.py             # Temporal clauses, ordering, isolation, token expansion & LRU
└── outputs/                       # Reproducible JSON metrics, diagnostics, answers & PNG sheets
```

---

## Testing & Verification

```bash
python -m unittest discover -s tests -v
```

Latest verified run: **`20/20` tests passing in `0.200 s`**, covering:
- `transformers 4.x/5.x` output unwrapping (`unwrap_feature_tensor`) and duplicate query rejection.
- `100%` aspect-preserving tile coverage, FP16 cosine fidelity, and multi-view small-object rescue.
- `AdaptiveTileCache` drift-free static reuse, small-motion triggers, and `schema_version=3` pointer bounds.
- Strict Checkpoint 3/4 JSON schemas (`FOUND` = 5 keys, `NOT_FOUND` = 2 keys), neutral prompt preservation, and Windows-safe preview image aspect ratio.
- Synthetic `after`, `after_gone`, `before`, cross-video anchor isolation, deictic `"there"` resolution, SmolVLM single-image token expansion, and `VisionFeatureCache` LRU eviction.

---

## Known Limitations & Future Work

- **Subtle pose & state transitions (`Q11`, `Q12`, `Q13`):** Static `1.0 fps` CLIP/SigLIP embeddings collapse *"seated"* vs. *"getting up"* (`Q13 @ V4 0.0s`, rejected by SmolVLM at `−5.09`), and global tile optical flow is dominated by unrelated pedestrians (`Q11` GT ranked `#20` across videos; `Q12` walking beats reaching). Lightweight person detection + pose/keypoint trajectories would address these cleanly without dataset-specific patches.
- **Tiny attribute verification (`Q18`):** An absent yellow motorcycle helmet (`V4 @ 58.0s`) slipped past `τ* = −3.95` at `−3.17` in `640×360` previews; intentionally left un-tuned to preserve calibration integrity.
- **Temporal anchor reliability on subtle actions (`Q23`):** `Q23` was fixed (`15s → 44s`), though SigLIP's `"bending down"` curve std is small (`0.0083`) and `SmolVLM-256M` struggled even on native `1920×1072` crops (`30s = −1.31` vs `15s = −1.49`).
- **Cold-frame VLM latency:** First encounter with an uncached preview frame still takes `~1.95 s` on 2-core CPU; only subsequent checks on that frame benefit from the `~273 ms` cached-vision path.
- **Early event boundaries (`Q24`):** `Q24` returned valid post-arrival frame `V3 @ 46.0s` (`anchor@42s`), slightly early compared to mid-floor frames `52–53s` (`top_k` #2–#3).

---

## Attribution & Data Policy

- **Dataset:** Video clips used during development originate from **MEVA** (Kitware Inc. & IARPA, **CC BY 4.0**), with original `CREDIT.txt` retained alongside local clips outside Git.
- **No leaked assets:** Original MP4s, dataset ZIPs, PDFs, private previews, `index*/` directories, `.onnx_cache/`, and model weights are excluded via `.gitignore`.
- **No hardcoding:** All scoring, temporal parsing, verification, and caching paths operate generally on unseen videos and unseen queries without editing source code.
