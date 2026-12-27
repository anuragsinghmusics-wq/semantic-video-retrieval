# Semantic Video Retrieval — Checkpoint 4 Final Report

**System:** Two-phase **Retrieve (SigLIP-B/16-224, `3×2` tiled, adaptive cache) → Temporal Order Scorer → Verify (SmolVLM-256M Yes/No log-odds, vision-token LRU cache)**  
**Environment:** Windows 11, Python 3.12.0, `11th Gen Intel Core i3-1115G4 @ 3.00GHz` (2 physical / 4 logical cores, AVX-512 VNNI), `8.27 GB` RAM, CPU-only (`torch 2.10.0+cpu`, `transformers 5.3.0`, `num_threads=2`).  
**Commands (unchanged):** `python main.py index --videos <dir> --out <index>` and `python main.py search --index <index> --queries <json> --out <answers.json>`. No MP4s, weights, or dataset files are committed; zero query-, video-, or timestamp-specific logic exists in source code.

## 1. Architecture & Progression
| Stage | Key Change | Index Build / Size | Retrieval / Accuracy Evidence |
| :--- | :--- | :--- | :--- |
| **1 Baseline** (`0779fa7`) | `CLIP ViT-B/32`, `1.0 fps`, FP32 | `25.81 s` / `260 KB` (`V1–V2`, 120 frames) | `4/5` on `Q01–Q05`; `Q05` bag-of-words failed to bus (`V2@19s`). |
| **2c** (`8abbf7b`) | `SigLIP-B/16-224` + `tiles_3x2` (`w=0.5`) + FP16 | `537.93 s` / `3.14 MB` (`V1–V4`, 240 frames) | Fixed `CLIPProcessor` 43.75% width crop; `7/13 → 10/13` full + `1` partial. |
| **2.1** (`8a9d5f7`) | `AdaptiveTileCache(1.5, 6.0)` + schema `v3` dedup | **`322.32 s` / `1.73 MB`** (`945/1,680` encoded) | `-40.1%` build time, `-44.9%` index size; `13/13` same video. |
| **3** (`e70d84a`) | `SmolVLM-256M` single-pass Yes/No log-odds (`τ=-3.95`) | `+9.24 MB` `640×360` Q75 previews (`10.97 MB` total) | `CALIB 8`: `6/6` TP, `2/2` TN; `ALL 20`: `15/16` TP, `3/4` TN (`BA 0.844`); `SYN-6`: `4/6`. |
| **4 Final** | **`src/temporal.py` + VLM visual-token LRU cache** | **`322.32 s` / `10,967,050 B`** (`240` frames) | **`Q21–Q24`: `4/4` chronologically valid** (`Q23` fixed `15s → 44s`); **`5.81×` faster warm search.** |

## 2. Generalizable Temporal Reasoning (`src/temporal.py`)
Single-frame embeddings cannot distinguish *when* an anchor event occurred relative to a target event. `parse_temporal_query()` decomposes explicit English ordering markers (`After/Before <anchor>, <event>`, `<event> after <anchors> are gone`, `<event> after <anchor>` with deictic `"there"` → destination NP resolution, and `<event> before <anchor>`) while passing all non-temporal queries through unchanged (`4/24` parsed on `all_public.json`: `Q05, Q22, Q23, Q24`).

Using only pre-indexed SigLIP embeddings (zero extra video decode), `compute_temporal_satisfaction()` z-scores each anchor curve **archive-wide** (preventing noise peaks in videos lacking the anchor), enforces strict per-video ordering (`t_j ≤ t_i − 1.0 s` for `after`/`after_gone`; `t_j ≥ t_i + 1.0 s` for `before`), combines multiple anchors via logical `min`, and fuses `S_ev + α · clip(sat, -2.5, 1.5) · std(S_ev)` (`α = 0.20`). Clipping `sat` prevents cross-video anchor hijacking (observed at `α = 0.50` on `Q24`, where `V4`'s constant blue shirt overrode `V3`).

| Query | Relation & Parsed Anchor(s) | Frozen Stage 3 (`e70d84a`) | Stage 4 Final (`α = 0.20`) | Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **Q05** | `after_gone`: `['the bus', 'bicycle']` | `V2 @ 50.0s` (no order check) | `V2 @ 50.0s` (`anchor@19s`, `VLM=-0.05`) | Retained; chronology explicitly verified (`bus@19s`, `bike@31s`). |
| **Q21** | `none` (spatial left of red SUV) | `V2 @ 51.0s` | `V2 @ 51.0s` (`VLM=+2.99`) | Correct pedestrian left of red SUV on driveway. |
| **Q22** | `before`: `['the cyclist']` | `V2 @ 18.0s` (front edge) | **`V2 @ 20.0s`** (`anchor@34s`, `VLM=-1.05`) | Bus dead-center blocking orange lift, strictly before cyclist. |
| **Q23** | `after`: `['bending down over a black bag']` | **`V4 @ 15.0s` ❌** (pre-bend) | **`V4 @ 44.0s`** (`anchor@35s`, `VLM=-1.93`) | **Fixed:** customer upright w/ bag on shoulder after `27–35s` bend. |
| **Q24** | `after`: `['someone in light blue at the drinks table']` | `V3 @ 46.0s` | `V3 @ 46.0s` (`anchor@42s`, `VLM=+1.32`) | Valid order (`42s < 46s`); note `52–53s` is mid-floor (`top_k` #2–#3). |

`Q01–Q20` had zero regressions; final `answers.json` outputs **`20 FOUND`, `4 NOT_FOUND`** (`Q13, Q14, Q16, Q20`), verified strictly against schema (`5` keys / `2` keys).

## 3. Bottleneck Profile & Measured Repeated-Search Optimization
Profiling `SmolVLM-256M-Instruct` (`rev d039ab0d...`, `float32`, `do_image_splitting=False`) exposed one dominant bottleneck inside a `1,904.7 ms` forward pass: **`vision_model` = `1,649.3 ms` (`86.6%`)**, `connector` = `7.2 ms` (`0.4%`), `text_model` = `204.8 ms` (`10.8%`), `lm_head` = `37.6 ms` (`2.0%`).

**Chosen improvement:** Frame-keyed **FP16 visual-token LRU cache** (`src/verifier.py`, `VisionFeatureCache`, `max_items=256`). First encounter extracts and caches `image_hidden_states` `[1, 64, 576]` (`73,728 B`/frame in FP16) keyed **strictly by `(video_id, frame_idx)`** — **never by query text or answer**. Subsequent checks (intra-batch duplicate frames like `V1@11s` and `V4@44s`, or any repeated/unseen query hitting a cached frame) bypass the vision encoder and run the language model **completely fresh**.

**Benchmark protocol (`outputs/stage4_benchmark.json`):** Identical machine, `threads=2`, `index_stage3/` (`240` frames, `945` unique / `1,680` views, `10,967,050 B`, `322.32 s` build), `640×360` Q75 previews, `Q01–Q24` (`24` queries). Separate cold subprocesses; for warm metrics, **1 warm-up pass + 3 timed passes** timing every individual query (`n = 72`/arm) including SigLIP text encoding, exact cosine matmul, temporal scoring, and SmolVLM verification.

| Metric (`Q01–Q24`, CPU `threads=2`) | Baseline (cache OFF) | Final (vision cache ON) | Change / Speedup |
| :--- | :---: | :---: | :---: |
| Cold subprocess wall time (load + 24 queries) | `63.49 s` (`51.86 s` proc) | **`57.17 s` (`45.79 s` proc)** | **`−6.07 s`** (`4` intra-batch hits) |
| Warm retrieval (shared, fresh SigLIP text) | med `112.48 ms` / p95 `201.92 ms` | med `112.48 ms` / p95 `201.92 ms` | Identical (`3.06–3.13 s`/pass) |
| Warm verify (SmolVLM-256M) | med `2,134.79 ms` / p95 `2,285.57 ms` | **med `272.64 ms` / p95 `347.70 ms`** | **`7.83×` median** (`6.5–7.2 s`/pass) |
| **Warm end-to-end per query** | med `2,262.68 ms` / p95 `2,444.64 ms` | **med `389.41 ms` / p95 `518.66 ms`** | **`5.81×` med / `4.71×` p95** |
| Peak RSS (subprocess / warm verify end) | `1,573.4 MB` / `1,136.0 MB` | `1,572.9 MB` / `1,508.1 MB` | `+1.47 MB` cache (`20` frames) |

**Caching disclosure & quality trade-off:** `warmup` logged `4` hits / `20` misses (`1,474,560 B`); the `3` timed warm passes logged `72/72` vision-token hits and `0` query-text/answer caches. FP16 round-trip numerical drift vs. uncached FP32 was **`max_abs_logodds_diff = 0.00141`, `mean = 0.000607`, `0 / 24` decision flips**. Unseen frames still incur `~1.95 s` once to populate their visual tokens.

## 4. Timestamped Failure Analyses
1. **Q23 — Temporal-Order Reversal (`V4 @ 15.0s`, fixed → `V4 @ 44.0s`):** Full-query `SigLIP` mixed *"bending down over a black bag"* and *"upright again with the bag on their shoulder"* into one vector, ranking **`V4 @ 15.0s`** (`0.0751`) #1 — **12 s before the customer bends down (`27–35s`)**. `SmolVLM` also accepted `15.0s` (`−2.70 ≥ −3.95`) because a single upright frame near the table satisfies static appearance. Separating `event` and `anchor` curves (`t_anchor ≤ t − 1.0 s`) eliminated `15.0s` from top-3 and returned **`V4 @ 44.0s`** (`anchor@35s`). *Residual risk:* SigLIP's `"bending down"` curve std is low (`0.0083`), and even native `1920×1072` crops scored poorly in `SmolVLM-256M` (`30s=−1.31` vs `15s=−1.49`); a dedicated lightweight pose estimator would strengthen unseen action-order cases.
2. **Q13 — State Transition Collapse (`V4 @ 0.0s`, rejected at `VLM = −5.09`, remaining FN):** For *"blue shirt getting up from the chair"*, `SigLIP` returned **`V4 @ 0.0s`** (person seated, **~10 s before rising at `10–11s`**); `"sitting"` vs `"standing"` differed by only `0.002–0.01`. `SmolVLM` correctly rejected the seated frame (`−5.09 < −3.95`), yielding our sole Stage-3 positive FN (`15/16`). *Next step:* frame-pair vertical centroid / keypoint motion features. *(Secondary documented miss: `Q18 @ V4 58.0s`, absent yellow helmet slipped at `−3.17` due to small head region in `640×360` previews; intentionally un-tuned.)*

## 5. AI-Assisted Suggestion Rejected (Evidence-Based)
- **Rejected: Dynamic INT8 quantization (`torch.ao.quantization.quantize_dynamic`) on `SmolVLM-256M`.** Tested on `12` mixed queries (`Q01–Q03, Q06, Q07, Q14–Q16, Q18, Q20–Q22` vs FP32 `1,948.4 ms`): `text_only` was **slower** (`2,076.1 ms`) and flipped `Q14, Q16, Q20`; `vision_only` gave `1.15×` (`1,696.3 ms`) and flipped `Q14`; `both` gave `1.49×` (`1,307.8 ms`) and flipped `Q14, Q16, Q20` (`max_abs_diff = 8.617`). Rejected in favor of exact vision-token caching (`5.81×` end-to-end, `0` flips).
- **Also adapted:** Under `transformers 5.3.0`, `Idefics3Model.get_image_features()` returned a `BaseModelOutput` wrapper (caught at runtime; fixed with `_unwrap_vision_hidden_states()` + `connector` projection). Earlier rejected ideas remain documented in `AGENT_LOG.md` (per-tensor INT8 SigLIP ONNX, strict VLM prompt, `SigLIP`-only verifier).

## 6. Verification & Visual Evidence
- **Unit tests:** `20/20` passing (`python -m unittest discover -s tests -v`, `0.200 s`), covering synthetic `after`/`after_gone`/`before`, cross-video anchor isolation, deictic `"there"` resolution, token expansion, and LRU eviction.
- **Visual sheet:** [outputs/stage4_contact_sheet.png](outputs/stage4_contact_sheet.png) · **Answers:** [outputs/stage4_answers.json](outputs/stage4_answers.json) · **Benchmark:** [outputs/stage4_benchmark.json](outputs/stage4_benchmark.json)
